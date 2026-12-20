//
//  MessagesCoder+Reply.swift
//  LLM
//

import Foundation

extension MessagesCoder {
    static func response(from data: Data, reply: HTTPReply) throws -> LLM.Response {
        guard let root = try? JSONDecoder().decode(JSONValue.self, from: data) else {
            throw malformed(reply, body: data)
        }
        return try response(from: root, reply: reply)
    }

    /// Reads a message object, received whole or assembled from a stream.
    static func response(from root: JSONValue, reply: HTTPReply) throws -> LLM.Response {
        if let reported = LLM.OpenAICompatibleAPI.ProviderErrorBody(reportedBy: root) {
            throw LLM.APIError(reported: reported, reply: reply)
        }
        guard let content = root["content"]?.arrayValue else {
            throw try malformed(reply, body: JSONEncoder().encode(root))
        }

        let usage = root["usage"]
        var response = try LLM.Response(
            message: LLM.Message(role: .assistant, content: content.map(block)),
            // The neutral names are Anthropic's, so every reason passes through.
            stopReason: LLM.StopReason(rawValue: root["stop_reason"]?.stringValue ?? "end_turn"),
            usage: LLM.Usage(
                inputTokens: usage?["input_tokens"]?.intValue ?? 0,
                outputTokens: usage?["output_tokens"]?.intValue ?? 0,
                cacheReadTokens: usage?["cache_read_input_tokens"]?.intValue ?? 0,
                cacheWriteTokens: usage?["cache_creation_input_tokens"]?.intValue ?? 0,
                reasoningTokens: usage?["output_tokens_details"]?["thinking_tokens"]?.intValue ?? 0,
            ),
            model: root["model"]?.stringValue ?? "",
            requestID: reply.requestID,
        )
        if response.stopReason == .refusal {
            let details = root["stop_details"]
            let reason = details?["explanation"]?.stringValue ?? details?["category"]?.stringValue
            response.warnings.append("The model refused: \(reason ?? "no reason given")")
        }
        return response
    }

    private static func block(_ block: JSONValue) throws -> LLM.Block {
        switch block["type"]?.stringValue {
        case "text":
            .text(block["text"]?.stringValue ?? "")
        case "thinking":
            // Without its signature the thought was cut off, and the API would refuse it from then on.
            .reasoning(
                text: block["thinking"]?.stringValue ?? "",
                replay: block["signature"]?.stringValue?.isEmpty == false ? LLM.Opaque(wire: .messages, json: block) : nil,
            )
        case "redacted_thinking":
            .reasoning(text: "", replay: LLM.Opaque(wire: .messages, json: block))
        case "tool_use":
            try .toolCall(LLM.OpenAICompatibleAPI.ToolCall(
                id: block["id"]?.stringValue ?? "",
                function: LLM.OpenAICompatibleAPI.FunctionCall(
                    name: block["name"]?.stringValue ?? "",
                    arguments: arguments(block["input"]),
                ),
            ))
        default:
            .opaque(LLM.Opaque(wire: .messages, json: block))
        }
    }

    /// Tool input as JSON text. A stream leaves a string, which is already text.
    private static func arguments(_ input: JSONValue?) throws -> String {
        if let fragment = input?.stringValue {
            return fragment
        }
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys, .withoutEscapingSlashes]
        return try String(decoding: encoder.encode(input ?? .object([:])), as: UTF8.self)
    }

    private static func malformed(_ reply: HTTPReply, body: Data) -> LLM.APIError {
        LLM.APIError(
            kind: .malformedResponse,
            message: "The reply isn't a Messages API response.",
            requestID: reply.requestID,
            body: String(decoding: body, as: UTF8.self),
        )
    }
}
