//
//  ChatCompletionsCoder.swift
//  LLM
//
//  Writes neutral requests for Chat Completions. Replies are read in ChatReply.swift.
//

import Foundation

/// Chat Completions in one provider's ``ChatDialect``.
protocol ChatCompletionsCoder: WireCoder where Stream == ChatStream {
    static var dialect: ChatDialect { get }
}

extension ChatCompletionsCoder {
    static var path: String {
        "v1/chat/completions"
    }

    static func response(from data: Data, reply: HTTPReply) throws -> LLM.Response {
        try ChatReply.response(from: data, reply: reply)
    }

    /// OpenAI streams audio only as bare samples. OpenRouter gives audio only in a stream.
    static func canStream(_ request: LLM.Request) -> Bool {
        dialect == .openRouter || request.audio == nil || request.audio?.format == .pcm16
    }

    static func body(for request: LLM.Request, streaming: Bool) throws -> Data {
        if dialect == .openRouter, request.messages.flatMap(\.content).contains(where: holdsAudioResult) {
            throw LLM.APIError(
                kind: .unsupported,
                message: "OpenRouter drops audio from tool results. Put the recording in a user's turn instead.",
            )
        }
        let caching = cacheControl(request)
        var messages: [JSONValue] = []
        if let system = request.system, !system.isEmpty {
            messages.append(message("system", content: caching.map { control in
                .array([.object(["type": .string("text"), "text": .string(system), "cache_control": control])])
            } ?? .string(system)))
        }
        messages += request.messages.flatMap(self.messages)

        var body: [String: JSONValue] = ["model": .string(request.model.rawValue), "messages": .array(messages)]
        body["cache_control"] = caching
        if let effort = request.effort {
            if dialect == .openRouter {
                body["reasoning"] = .object(["effort": .string(effort.rawValue)])
            } else {
                body["reasoning_effort"] = .string(effort.rawValue)
            }
        }
        if !request.tools.isEmpty {
            body["tools"] = try .array(request.tools.map(tool))
        }
        body["tool_choice"] = request.toolChoice.map(choice)
        body["parallel_tool_calls"] = request.parallelToolCalls.map(JSONValue.bool)
        // OpenAI renamed this and refuses the old name on its current models.
        body[dialect == .openAI ? "max_completion_tokens" : "max_tokens"] = request.maxOutputTokens.map(JSONValue.integer)
        body["temperature"] = request.temperature.map(JSONValue.number)
        body["top_p"] = request.topP.map(JSONValue.number)
        if !request.stopSequences.isEmpty {
            body["stop"] = .array(request.stopSequences.map(JSONValue.string))
        }
        if let audio = request.audio {
            body["modalities"] = .array([.string("text"), .string("audio")])
            body["audio"] = .object(["voice": .string(audio.voice), "format": .string(audio.format.rawValue)])
        }
        if streaming {
            body["stream"] = .bool(true)
            body["stream_options"] = .object(["include_usage": .bool(true)])
        }
        body.merge(request.extraBody) { _, extra in extra }

        let encoder = JSONEncoder()
        encoder.outputFormatting = .sortedKeys // stable bytes, so the provider's prompt cache can match
        return try encoder.encode(JSONValue.object(body))
    }

    // MARK: - Settings

    /// OpenRouter passes this on to Claude, which otherwise caches nothing. Other models cache by themselves.
    private static func cacheControl(_ request: LLM.Request) -> JSONValue? {
        guard dialect == .openRouter, request.model.rawValue.hasPrefix("anthropic/") else { return nil }
        return request.caching.control
    }

    private static func tool(_ definition: LLM.OpenAICompatibleAPI.ToolDefinition) throws -> JSONValue {
        try .object([
            "type": .string("function"),
            "function": .object([
                "name": .string(definition.function.name),
                "description": .string(definition.function.description),
                "parameters": JSONValue(encoding: definition.function.parameters),
            ]),
        ])
    }

    private static func choice(_ choice: LLM.OpenAICompatibleAPI.ToolChoice) -> JSONValue {
        switch choice {
        case .auto: .string("auto")
        case .required: .string("required")
        case .none: .string("none")
        case let .tool(name): .object(["type": .string("function"), "function": .object(["name": .string(name)])])
        }
    }

    private static func holdsAudioResult(_ block: LLM.Block) -> Bool {
        guard case let .toolResult(result) = block else { return false }
        return result.content.contains { block in
            if case .audio = block {
                true
            } else {
                false
            }
        }
    }

    // MARK: - Messages

    /// Splits a turn into messages: each tool result is one of its own, and everything between them shares one.
    private static func messages(_ turn: LLM.Message) -> [JSONValue] {
        var messages: [JSONValue] = []
        var pending: [LLM.Block] = []

        func close() {
            if let message = message(pending, role: turn.role) {
                messages.append(message)
            }
            pending = []
        }

        for block in turn.content {
            if case let .toolResult(result) = block {
                close()
                // The API has no flag for a failed call, so `isError` isn't sent and the content has to speak for itself.
                messages.append(.object([
                    "role": .string("tool"), "tool_call_id": .string(result.id),
                    "content": content(result.content.compactMap(part), joiningTexts: true) ?? .string(""),
                ]))
            } else {
                pending.append(block)
            }
        }
        close()
        return messages
    }

    /// Returns `nil` if there is neither content nor a tool call, which providers refuse, even with reasoning.
    private static func message(_ blocks: [LLM.Block], role: LLM.Message.Role) -> JSONValue? {
        var parts: [JSONValue] = []
        var calls: [JSONValue] = []
        var members: [String: JSONValue] = [:]
        var hasAnswer = false

        for block in blocks {
            if case let .toolCall(call) = block {
                calls.append(self.call(call))
            } else if case let .reasoning(_, replay) = block {
                guard let replay, replay.wire == .chatCompletions, dialect.accepts(replay.json) else { continue }
                if replay.json["type"] != nil {
                    parts.append(replay.json)
                } else {
                    members.merge(replay.json.objectValue ?? [:], uniquingKeysWith: joined)
                }
            } else if let part = part(block) {
                parts.append(part)
                hasAnswer = true
            }
        }
        guard hasAnswer || !calls.isEmpty else { return nil }

        members["role"] = .string(role.rawValue)
        members["content"] = content(parts, joiningTexts: role == .assistant) ?? .null
        if !calls.isEmpty {
            members["tool_calls"] = .array(calls)
        }
        return .object(members)
    }

    private static func message(_ role: String, content: JSONValue) -> JSONValue {
        .object(["role": .string(role), "content": content])
    }

    /// Combines a field that two reasoning blocks both carry.
    private static func joined(_ first: JSONValue, _ second: JSONValue) -> JSONValue {
        switch (first, second) {
        case let (.array(first), .array(second)): .array(first + second)
        case let (.string(first), .string(second)): .string(first + "\n\n" + second)
        default: second
        }
    }

    /// Plain text goes as a string, which every server takes, and anything else as parts.
    private static func content(_ parts: [JSONValue], joiningTexts: Bool) -> JSONValue? {
        guard !parts.isEmpty else { return nil }
        let texts = parts.compactMap { $0["type"] == .string("text") ? $0["text"]?.stringValue : nil }
        if texts.count == parts.count, joiningTexts || texts.count == 1 {
            return .string(texts.joined())
        }
        return .array(parts)
    }

    private static func part(_ block: LLM.Block) -> JSONValue? {
        switch block {
        case let .text(text, _):
            return text.isEmpty ? nil : .object(["type": .string("text"), "text": .string(text)])
        case let .image(data, mediaType):
            return .object(["type": .string("image_url"), "image_url": .object(["url": dataURI(data, mediaType)])])
        case let .document(data, mediaType, title):
            let name = JSONValue.string(title ?? "document.pdf")
            if dialect == .mistral {
                return .object(["type": .string("document_url"), "document_url": dataURI(data, mediaType), "document_name": name])
            }
            return .object(["type": .string("file"), "file": .object(["filename": name, "file_data": dataURI(data, mediaType)])])
        case let .audio(data, format):
            return .object([
                "type": .string("input_audio"),
                "input_audio": .object(["data": .string(data.base64EncodedString()), "format": .string(format.rawValue)]),
            ])
        case let .opaque(opaque):
            return opaque.wire == .chatCompletions ? opaque.json : nil
        case .toolCall, .toolResult, .reasoning, .unrecognized:
            return nil
        }
    }

    private static func call(_ call: LLM.OpenAICompatibleAPI.ToolCall) -> JSONValue {
        let arguments = call.function.arguments
        return .object([
            "id": .string(call.id),
            "type": .string("function"),
            "function": .object([
                "name": .string(call.function.name),
                "arguments": .string(arguments.isEmpty ? "{}" : arguments),
            ]),
        ])
    }

    private static func dataURI(_ data: Data, _ mediaType: String) -> JSONValue {
        .string("data:\(mediaType);base64,\(data.base64EncodedString())")
    }
}
