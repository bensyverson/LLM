//
//  MessagesCoder.swift
//  LLM
//
//  Writes neutral requests for Anthropic's Messages API. Replies are read in MessagesCoder+Reply.swift.
//

import Foundation

enum MessagesCoder: WireCoder {
    typealias Stream = MessagesStream

    static let path = "v1/messages"
    static let headers = ["anthropic-version": "2023-06-01"]

    static func body(for request: LLM.Request, streaming: Bool) throws -> Data {
        guard request.audio == nil else { throw noAudio }
        var body: [String: JSONValue] = try [
            "model": .string(request.model.rawValue),
            // Required by the API, unlike everywhere else.
            "max_tokens": .integer(request.maxOutputTokens ?? request.facts?.maxOutputTokens ?? defaultOutputLimit(request.model)),
            "messages": .array(request.messages.compactMap(message)),
        ]

        // One breakpoint after the system prompt, which other conversations may share, and one
        // that Anthropic moves along as the conversation grows.
        let breakpoint = request.caching.control
        body["cache_control"] = breakpoint
        if let system = request.system, !system.isEmpty {
            var block: [String: JSONValue] = ["type": .string("text"), "text": .string(system)]
            block["cache_control"] = breakpoint
            body["system"] = .array([.object(block)])
        }

        body["thinking"] = thinking(request)
        if let effort = request.effort, effort != .off {
            body["output_config"] = .object(["effort": .string(effort.rawValue)])
        }
        if !request.tools.isEmpty {
            body["tools"] = try .array(request.tools.map(tool))
        }
        body["tool_choice"] = toolChoice(request)
        body["temperature"] = request.temperature.map(JSONValue.number)
        body["top_p"] = request.topP.map(JSONValue.number)
        if !request.stopSequences.isEmpty {
            body["stop_sequences"] = .array(request.stopSequences.map(JSONValue.string))
        }
        if streaming {
            body["stream"] = .bool(true)
        }
        body.merge(request.extraBody) { _, extra in extra }

        let encoder = JSONEncoder()
        encoder.outputFormatting = .sortedKeys // stable bytes, so the prompt cache can match
        return try restoringExactInput(in: encoder.encode(JSONValue.object(body)), from: request)
    }

    // MARK: - Settings

    /// Thinking counts towards the limit, so current Claude models get plenty of room.
    /// Older and unknown models may refuse that much.
    private static func defaultOutputLimit(_ model: LLM.OpenAICompatibleAPI.ModelName) -> Int {
        model.maxOutputTokens ?? (model.supportsAdaptiveThinking ? 64000 : 16384)
    }

    /// Current Claude models return empty thinking unless asked for a summary. Asking also turns
    /// thinking on, so models where it is off by default are only asked when the caller sets an effort.
    private static func thinking(_ request: LLM.Request) -> JSONValue? {
        if request.effort == LLM.Effort.off {
            return .object(["type": .string("disabled")])
        }
        let model = request.model
        guard model.supportsAdaptiveThinking, request.effort != nil || !model.thinksOnlyWhenAsked else { return nil }
        return .object(["type": .string("adaptive"), "display": .string(request.reasoningDisplay.rawValue)])
    }

    private static func tool(_ definition: LLM.OpenAICompatibleAPI.ToolDefinition) throws -> JSONValue {
        try .object([
            "name": .string(definition.function.name),
            "description": .string(definition.function.description),
            "input_schema": JSONValue(encoding: definition.function.parameters),
        ])
    }

    private static func toolChoice(_ request: LLM.Request) -> JSONValue? {
        let isSerial = request.parallelToolCalls == false && !request.tools.isEmpty
        guard let choice = request.toolChoice ?? (isSerial ? .auto : nil) else { return nil }
        var value: [String: JSONValue]
        switch choice {
        case .auto: value = ["type": .string("auto")]
        case .required: value = ["type": .string("any")]
        case .none: return .object(["type": .string("none")])
        case let .tool(name): value = ["type": .string("tool"), "name": .string(name)]
        }
        if isSerial {
            value["disable_parallel_tool_use"] = .bool(true)
        }
        return .object(value)
    }

    // MARK: - Messages

    /// Returns `nil` for a message with nothing to send, which the API would refuse.
    private static func message(_ message: LLM.Message) throws -> JSONValue? {
        let content = try message.content.compactMap(block)
        guard !content.isEmpty else { return nil }
        return .object(["role": .string(message.role.rawValue), "content": .array(content)])
    }

    private static func block(_ block: LLM.Block) throws -> JSONValue? {
        switch block {
        case let .text(text, _):
            return text.isEmpty ? nil : .object(["type": .string("text"), "text": .string(text)])
        case let .image(data, mediaType):
            return .object(["type": .string("image"), "source": source(data, mediaType)])
        case let .document(data, mediaType, title):
            var document: [String: JSONValue] = ["type": .string("document"), "source": documentSource(data, mediaType)]
            document["title"] = title.map(JSONValue.string)
            return .object(document)
        case .audio:
            throw noAudio
        case let .toolCall(call):
            return try .object([
                "type": .string("tool_use"),
                "id": .string(call.id),
                "name": .string(call.function.name),
                "input": input(of: call),
            ])
        case let .toolResult(result):
            var value: [String: JSONValue] = try [
                "type": .string("tool_result"),
                "tool_use_id": .string(result.id),
                "content": .array(result.content.compactMap(self.block)),
            ]
            if result.isError {
                value["is_error"] = .bool(true)
            }
            return .object(value)
        case let .reasoning(_, replay):
            return replay?.wire == .messages ? replay?.json : nil
        case let .opaque(opaque):
            return opaque.wire == .messages ? opaque.json : nil
        case .unrecognized:
            return nil
        }
    }

    private static var noAudio: LLM.APIError {
        LLM.APIError(kind: .unsupported, message: "Anthropic's Messages API doesn't offer audio.")
    }

    /// The API takes base64 only for PDFs, and plain text as it is.
    private static func documentSource(_ data: Data, _ mediaType: String) -> JSONValue {
        guard mediaType == "text/plain", let text = String(data: data, encoding: .utf8) else {
            return source(data, mediaType)
        }
        return .object(["type": .string("text"), "media_type": .string(mediaType), "data": .string(text)])
    }

    private static func source(_ data: Data, _ mediaType: String) -> JSONValue {
        .object([
            "type": .string("base64"),
            "media_type": .string(mediaType),
            "data": .string(data.base64EncodedString()),
        ])
    }

    private static func input(of call: LLM.OpenAICompatibleAPI.ToolCall) throws -> JSONValue {
        let arguments = call.function.arguments
        if arguments.isEmpty {
            return .object([:])
        }
        guard let input = try? JSONDecoder().decode(JSONValue.self, from: Data(arguments.utf8)), input.objectValue != nil else {
            throw LLM.APIError(
                kind: .invalidRequest,
                message: "The arguments of the call to \(call.function.name) aren't a JSON object. The reply may have been cut off.",
            )
        }
        return isPrecise(arguments) ? .string(placeholder(for: arguments)) : input
    }

    // MARK: - Exact numbers

    /// Whether a call's arguments may hold a number with more digits than ``JSONValue`` keeps.
    private static func isPrecise(_ arguments: String) -> Bool {
        arguments.contains(/[0-9][0-9.]{15}/)
    }

    /// Stands in for such arguments until the body is written. No text in a request can be mistaken for it,
    /// short of one that is exactly this.
    private static func placeholder(for arguments: String) -> String {
        "llm-exact-input:" + Data(arguments.utf8).base64EncodedString().replacing("/", with: "_")
    }

    /// Puts the arguments back as the model wrote them, so that Claude reads its own numbers.
    private static func restoringExactInput(in body: Data, from request: LLM.Request) -> Data {
        var body = body
        for case let .toolCall(call) in request.messages.flatMap(\.content) where isPrecise(call.function.arguments) {
            let arguments = call.function.arguments
            while let range = body.range(of: Data("\"\(placeholder(for: arguments))\"".utf8)) {
                body.replaceSubrange(range, with: Data(arguments.utf8))
            }
        }
        return body
    }
}
