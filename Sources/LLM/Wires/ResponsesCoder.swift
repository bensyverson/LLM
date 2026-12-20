//
//  ResponsesCoder.swift
//  LLM
//
//  Writes neutral requests for OpenAI's Responses API. Replies are read in ResponsesCoder+Reply.swift.
//

import Foundation

enum ResponsesCoder: WireCoder {
    typealias Stream = ResponsesStream

    static let path = "v1/responses"

    static func body(for request: LLM.Request, streaming: Bool) throws -> Data {
        guard request.stopSequences.isEmpty else {
            throw LLM.APIError(kind: .unsupported, message: "OpenAI's Responses API doesn't accept stop sequences.")
        }
        guard request.audio == nil else {
            throw LLM.APIError(kind: .unsupported, message: "OpenAI's Responses API can't answer in audio. Use Chat Completions.")
        }

        var body: [String: JSONValue] = [
            "model": .string(request.model.rawValue),
            "input": .array(request.messages.flatMap(items)),
            // Nothing is kept on the server, so reasoning has to come back encrypted to be replayed.
            "store": .bool(false),
            "include": .array([.string("reasoning.encrypted_content")]),
        ]
        if let system = request.system, !system.isEmpty {
            body["instructions"] = .string(system)
        }

        var reasoning: [String: JSONValue] = [:]
        reasoning["effort"] = request.effort.map { .string($0.rawValue) }
        if request.reasoningDisplay == .summarized {
            reasoning["summary"] = .string("auto")
        }
        if !reasoning.isEmpty {
            body["reasoning"] = .object(reasoning)
        }

        if !request.tools.isEmpty {
            body["tools"] = try .array(request.tools.map(tool))
        }
        body["tool_choice"] = request.toolChoice.map(choice)
        body["parallel_tool_calls"] = request.parallelToolCalls.map(JSONValue.bool)
        body["max_output_tokens"] = request.maxOutputTokens.map(JSONValue.integer)
        body["temperature"] = request.temperature.map(JSONValue.number)
        body["top_p"] = request.topP.map(JSONValue.number)
        if streaming {
            body["stream"] = .bool(true)
        }
        body.merge(request.extraBody) { _, extra in extra }

        let encoder = JSONEncoder()
        encoder.outputFormatting = .sortedKeys // stable bytes, so the provider's prompt cache can match
        return try encoder.encode(JSONValue.object(body))
    }

    // MARK: - Tools

    private static func tool(_ definition: LLM.OpenAICompatibleAPI.ToolDefinition) throws -> JSONValue {
        try .object([
            "type": .string("function"),
            "name": .string(definition.function.name),
            "description": .string(definition.function.description),
            "parameters": JSONValue(encoding: definition.function.parameters),
            // OpenAI rewrites loose schemas to strict ones unless told not to.
            "strict": .bool(false),
        ])
    }

    private static func choice(_ choice: LLM.OpenAICompatibleAPI.ToolChoice) -> JSONValue {
        switch choice {
        case .auto: .string("auto")
        case .required: .string("required")
        case .none: .string("none")
        case let .tool(name): .object(["type": .string("function"), "name": .string(name)])
        }
    }

    // MARK: - Messages

    /// Splits a message into input items. Text and media that sit together share one message item;
    /// tool calls, tool results and reasoning are items of their own.
    private static func items(_ message: LLM.Message) -> [JSONValue] {
        var items: [JSONValue] = []
        var parts: [JSONValue] = []
        var phase: LLM.Phase?

        func closeMessage() {
            guard !parts.isEmpty else { return }
            var item: [String: JSONValue] = ["role": .string(message.role.rawValue), "content": .array(parts)]
            item["phase"] = phase.map { .string($0.rawValue) }
            items.append(.object(item))
            parts = []
        }

        for block in message.content {
            switch block {
            case .text, .image, .document, .audio:
                var next: LLM.Phase?
                if case let .text(_, label) = block, message.role == .assistant {
                    next = label
                }
                if next != phase {
                    closeMessage()
                    phase = next
                }
                if let part = part(block, role: message.role) {
                    parts.append(part)
                }
            case let .toolCall(call):
                closeMessage()
                items.append(.object([
                    "type": .string("function_call"),
                    "call_id": .string(call.id),
                    "name": .string(call.function.name),
                    "arguments": .string(call.function.arguments),
                ]))
            case let .toolResult(result):
                closeMessage()
                items.append(.object([
                    "type": .string("function_call_output"),
                    "call_id": .string(result.id),
                    "output": output(result),
                ]))
            case let .reasoning(_, replay):
                if let replay, replay.wire == .responses {
                    closeMessage()
                    items.append(replay.json)
                }
            case let .opaque(opaque):
                if opaque.wire == .responses {
                    closeMessage()
                    items.append(opaque.json)
                }
            case .unrecognized:
                break
            }
        }
        closeMessage()
        return items
    }

    private static func part(_ block: LLM.Block, role: LLM.Message.Role) -> JSONValue? {
        switch block {
        case let .text(text, _):
            .object(["type": .string(role == .assistant ? "output_text" : "input_text"), "text": .string(text)])
        case let .image(data, mediaType):
            .object(["type": .string("input_image"), "image_url": .string(dataURI(data, mediaType))])
        case let .document(data, mediaType, title):
            .object([
                "type": .string("input_file"),
                "filename": .string(title ?? "document.pdf"),
                "file_data": .string(dataURI(data, mediaType)),
            ])
        case let .audio(data, format):
            .object([
                "type": .string("input_audio"),
                "audio_url": .string(dataURI(data, "audio/\(format == .mp3 ? "mpeg" : format.rawValue)")),
            ])
        default:
            nil
        }
    }

    /// Plain text goes as a string, anything with media as parts. The API has no flag for a failed
    /// call, so `isError` isn't sent and the content has to speak for itself.
    private static func output(_ result: LLM.ToolResult) -> JSONValue {
        let texts = result.content.compactMap { block in
            if case let .text(text, _) = block {
                text
            } else {
                nil
            }
        }
        if texts.count == result.content.count {
            return .string(texts.joined())
        }
        return .array(result.content.compactMap { part($0, role: .user) })
    }

    private static func dataURI(_ data: Data, _ mediaType: String) -> String {
        "data:\(mediaType);base64,\(data.base64EncodedString())"
    }
}
