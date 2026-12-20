//
//  ChatReply.swift
//  LLM
//

import Foundation

/// Reads Chat Completions replies, whichever provider sent them.
enum ChatReply {
    static func response(from data: Data, reply: HTTPReply) throws -> LLM.Response {
        guard let root = try? JSONDecoder().decode(JSONValue.self, from: data) else {
            throw malformed(reply, body: data)
        }
        return try response(from: root, reply: reply)
    }

    /// Reads a completion object, received whole or assembled from a stream.
    static func response(from root: JSONValue, reply: HTTPReply) throws -> LLM.Response {
        let choice = root["choices"]?.arrayValue?.first
        // OpenRouter can report a failure beside the choice it interrupted.
        for place in [root, choice].compactMap(\.self) {
            if let reported = LLM.OpenAICompatibleAPI.ProviderErrorBody(reportedBy: place) {
                throw LLM.APIError(reported: reported, reply: reply)
            }
        }
        // Mistral has a finish reason for this, and gives no error beside it.
        if choice?["finish_reason"] == .string("error") {
            throw LLM.APIError(kind: .server, message: "The provider failed partway through the reply.", requestID: reply.requestID)
        }
        guard let choice, let message = choice["message"] else {
            throw try malformed(reply, body: JSONEncoder().encode(root))
        }

        var response = try LLM.Response(
            message: LLM.Message(role: .assistant, content: blocks(message)),
            stopReason: .endTurn,
            usage: usage(root["usage"]),
            model: root["model"]?.stringValue ?? "",
            requestID: reply.requestID ?? root["id"]?.stringValue,
        )
        response.audio = try clip(message["audio"], reply: reply)
        response.stopReason = stopReason(choice["finish_reason"]?.stringValue, hasCalls: !response.toolCalls.isEmpty)
        if let refusal = message["refusal"]?.stringValue, !refusal.isEmpty {
            response.stopReason = .refusal
            response.warnings.append("The model refused: \(refusal)")
        }
        let unread = unreadMembers(of: message).keys.sorted()
        if !unread.isEmpty {
            response.warnings.append("The reply also had \(unread.joined(separator: ", ")), which this library doesn't read.")
        }
        return response
    }

    /// What a message or delta holds that this library has no place for, such as OpenRouter's `images`.
    static func unreadMembers(of message: JSONValue) -> [String: JSONValue] {
        (message.objectValue ?? [:]).filter { name, value in
            !knownMembers.contains(name) && !isBlank(value)
        }
    }

    /// Whether a value says nothing, like the `{"refusal": null}` or `false` that some gateways add to every message.
    private static func isBlank(_ value: JSONValue) -> Bool {
        switch value {
        case .null, .bool(false), .string(""): true
        case let .array(values): values.allSatisfy(isBlank)
        case let .object(members): members.values.allSatisfy(isBlank)
        default: false
        }
    }

    private static let knownMembers: Set = [
        "role", "content", "reasoning", "reasoning_content", "reasoning_details", "refusal", "audio", "tool_calls",
    ]

    /// The readable reasoning a message or delta carries beside its content.
    static func reasoning(in message: JSONValue) -> String {
        for field in ["reasoning", "reasoning_content"] {
            if let text = message[field]?.stringValue, !text.isEmpty {
                return text
            }
        }
        let details = message["reasoning_details"]?.arrayValue ?? []
        return details.compactMap { ($0["text"] ?? $0["summary"])?.stringValue }.joined()
    }

    /// The text of a Mistral thinking part.
    static func thinking(in part: JSONValue) -> String {
        (part["thinking"]?.arrayValue ?? []).compactMap { $0["text"]?.stringValue }.joined()
    }

    // MARK: - Content

    private static func clip(_ audio: JSONValue?, reply: HTTPReply) throws -> LLM.AudioClip? {
        guard let encoded = audio?["data"]?.stringValue, !encoded.isEmpty else { return nil }
        // The reply doesn't name its format, so whoever made the request fills it in.
        return try LLM.AudioClip(
            data: sound(encoded, reply: reply),
            format: LLM.AudioFormat(rawValue: "unknown"),
            transcript: audio?["transcript"]?.stringValue,
        )
    }

    static func sound(_ encoded: String, reply: HTTPReply) throws -> Data {
        guard let data = Data(base64Encoded: encoded) else {
            throw LLM.APIError(kind: .malformedResponse, message: "The reply's audio can't be decoded.", requestID: reply.requestID)
        }
        return data
    }

    private static func blocks(_ message: JSONValue) throws -> [LLM.Block] {
        var blocks: [LLM.Block] = []
        let reasoning = reasoning(in: message)
        let replay = replay(message)
        if !reasoning.isEmpty || replay != nil {
            blocks.append(.reasoning(text: reasoning, replay: replay))
        }

        if let text = message["content"]?.stringValue {
            blocks += text.isEmpty ? [] : [.text(text)]
        }
        for part in message["content"]?.arrayValue ?? [] {
            switch part["type"]?.stringValue {
            case "text":
                blocks.append(.text(part["text"]?.stringValue ?? ""))
            case "thinking":
                blocks.append(.reasoning(text: thinking(in: part), replay: LLM.Opaque(wire: .chatCompletions, json: part)))
            default:
                blocks.append(.opaque(LLM.Opaque(wire: .chatCompletions, json: part)))
            }
        }

        // Spoken words count as text, so that later turns and other providers can read them.
        if let words = message["audio"]?["transcript"]?.stringValue, !words.isEmpty {
            blocks.append(.text(words))
        }

        // Not something to show as an answer, but it belongs in the history. It goes back as content,
        // which OpenAI wants in every turn without a tool call, and not as the member it came in.
        if let refusal = message["refusal"]?.stringValue, !refusal.isEmpty {
            blocks.append(.opaque(LLM.Opaque(wire: .chatCompletions, json: .object([
                "type": .string("refusal"), "refusal": .string(refusal),
            ]))))
        }

        for call in message["tool_calls"]?.arrayValue ?? [] {
            try blocks.append(.toolCall(LLM.OpenAICompatibleAPI.ToolCall(
                id: call["id"]?.stringValue ?? "",
                function: LLM.OpenAICompatibleAPI.FunctionCall(
                    name: call["function"]?["name"]?.stringValue ?? "",
                    arguments: arguments(call["function"]?["arguments"]),
                ),
            )))
        }
        return blocks
    }

    /// The one field that has to go back with the next turn. OpenRouter's details hold what its
    /// `reasoning` text does, and the signatures besides.
    private static func replay(_ message: JSONValue) -> LLM.Opaque? {
        if let details = message["reasoning_details"], details.arrayValue?.isEmpty == false {
            return LLM.Opaque(wire: .chatCompletions, json: .object(["reasoning_details": details]))
        }
        for field in ["reasoning_content", "reasoning"] {
            if let text = message[field], text.stringValue?.isEmpty == false {
                return LLM.Opaque(wire: .chatCompletions, json: .object([field: text]))
            }
        }
        return nil
    }

    /// Arguments as JSON text, which is how all but a few servers already send them.
    static func arguments(_ value: JSONValue?) throws -> String {
        switch value {
        case nil, .null:
            return ""
        case let .string(text):
            return text
        case let value?:
            let encoder = JSONEncoder()
            encoder.outputFormatting = [.sortedKeys, .withoutEscapingSlashes]
            return try String(decoding: encoder.encode(value), as: UTF8.self)
        }
    }

    // MARK: - The rest

    private static func stopReason(_ reason: String?, hasCalls: Bool) -> LLM.StopReason {
        switch reason {
        // Some local servers say "stop" even when the model called a tool.
        case nil, "", "stop": hasCalls ? .toolUse : .endTurn
        case "tool_calls", "function_call": .toolUse
        case "length", "model_length": .maxTokens
        case "content_filter": .refusal
        case let other?: LLM.StopReason(rawValue: other)
        }
    }

    private static func usage(_ usage: JSONValue?) -> LLM.Usage {
        let cached = usage?["prompt_tokens_details"]?["cached_tokens"]?.intValue ?? 0
        let written = usage?["prompt_tokens_details"]?["cache_write_tokens"]?.intValue ?? 0
        let output = usage?["completion_tokens"]?.intValue ?? 0
        var input = usage?["prompt_tokens"]?.intValue ?? 0
        // Voxtral counts audio only in the total.
        if let audio = usage?["prompt_tokens_details"]?["audio_tokens"]?.intValue, usage?["total_tokens"]?.intValue == input + audio + output {
            input += audio
        }
        return LLM.Usage(
            inputTokens: max(0, input - cached - written),
            outputTokens: output,
            cacheReadTokens: cached,
            cacheWriteTokens: written,
            reasoningTokens: usage?["completion_tokens_details"]?["reasoning_tokens"]?.intValue ?? 0,
        )
    }

    private static func malformed(_ reply: HTTPReply, body: Data) -> LLM.APIError {
        LLM.APIError(
            kind: .malformedResponse,
            message: "The reply isn't a Chat Completions response.",
            requestID: reply.requestID,
            body: String(decoding: body, as: UTF8.self),
        )
    }
}
