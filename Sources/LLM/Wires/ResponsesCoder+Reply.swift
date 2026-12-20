//
//  ResponsesCoder+Reply.swift
//  LLM
//

import Foundation

extension ResponsesCoder {
    static func response(from data: Data, reply: HTTPReply) throws -> LLM.Response {
        guard let root = try? JSONDecoder().decode(JSONValue.self, from: data) else {
            throw malformed(reply, body: data)
        }
        return try response(from: root, items: nil, reply: reply)
    }

    /// Reads a response object.
    ///
    /// - Parameter items: The output items, if they were collected from a stream.
    static func response(from root: JSONValue, items: [JSONValue]?, reply: HTTPReply) throws -> LLM.Response {
        if let reported = LLM.OpenAICompatibleAPI.ProviderErrorBody(reportedBy: root) {
            throw LLM.APIError(reported: reported, reply: reply)
        }
        let status = root["status"]?.stringValue
        if status == "failed" || status == "cancelled" {
            throw LLM.APIError(kind: .server, message: "The reply was \(status ?? "") without an explanation.", requestID: reply.requestID)
        }
        guard let output = items ?? root["output"]?.arrayValue else {
            throw try malformed(reply, body: JSONEncoder().encode(root))
        }

        var blocks: [LLM.Block] = []
        var refusals: [String] = []
        for item in output {
            switch item["type"]?.stringValue {
            case "message":
                let phase = item["phase"]?.stringValue.map(LLM.Phase.init)
                for part in item["content"]?.arrayValue ?? [] {
                    if let text = part["text"]?.stringValue {
                        blocks.append(.text(text, phase: phase))
                    } else {
                        // Not something to show as an answer, but it belongs in the history.
                        blocks.append(.opaque(LLM.Opaque(wire: .responses, json: .object([
                            "type": .string("message"), "role": .string("assistant"), "content": .array([part]),
                        ]))))
                        if let refusal = part["refusal"]?.stringValue {
                            refusals.append(refusal)
                        }
                    }
                }
            case "function_call":
                blocks.append(.toolCall(LLM.OpenAICompatibleAPI.ToolCall(
                    id: item["call_id"]?.stringValue ?? "",
                    function: LLM.OpenAICompatibleAPI.FunctionCall(
                        name: item["name"]?.stringValue ?? "",
                        arguments: item["arguments"]?.stringValue ?? "",
                    ),
                )))
            case "reasoning":
                blocks.append(.reasoning(text: readable(item), replay: LLM.Opaque(wire: .responses, json: item)))
            default:
                blocks.append(.opaque(LLM.Opaque(wire: .responses, json: item)))
            }
        }

        var response = LLM.Response(
            message: LLM.Message(role: .assistant, content: blocks),
            stopReason: .endTurn,
            usage: usage(root["usage"]),
            model: root["model"]?.stringValue ?? "",
            requestID: reply.requestID,
            warnings: refusals.map { "The model refused: \($0)" },
        )
        if let reason = root["incomplete_details"]?["reason"]?.stringValue {
            response.stopReason = switch reason {
            case "max_output_tokens": .maxTokens
            case "content_filter": .refusal
            default: LLM.StopReason(rawValue: reason)
            }
        } else if status == "incomplete" {
            response.stopReason = LLM.StopReason(rawValue: "incomplete")
        } else if !refusals.isEmpty {
            response.stopReason = .refusal
        } else if !response.toolCalls.isEmpty {
            response.stopReason = .toolUse
        }
        return response
    }

    /// A reasoning item's summary, or the reasoning itself from open models that show it.
    private static func readable(_ item: JSONValue) -> String {
        let summary = item["summary"]?.arrayValue ?? []
        let parts = summary.isEmpty ? item["content"]?.arrayValue ?? [] : summary
        return parts.compactMap { $0["text"]?.stringValue }.joined(separator: "\n\n")
    }

    /// Reads token counts, which the Decisions API and System One name the same way.
    static func usage(_ usage: JSONValue?) -> LLM.Usage {
        let cached = usage?["input_tokens_details"]?["cached_tokens"]?.intValue ?? 0
        let written = usage?["input_tokens_details"]?["cache_write_tokens"]?.intValue ?? 0
        let input = usage?["input_tokens"]?.intValue ?? 0
        return LLM.Usage(
            inputTokens: max(0, input - cached - written),
            outputTokens: usage?["output_tokens"]?.intValue ?? 0,
            cacheReadTokens: cached,
            cacheWriteTokens: written,
            reasoningTokens: usage?["output_tokens_details"]?["reasoning_tokens"]?.intValue ?? 0,
        )
    }

    private static func malformed(_ reply: HTTPReply, body: Data) -> LLM.APIError {
        LLM.APIError(
            kind: .malformedResponse,
            message: "The reply isn't a Responses API response.",
            requestID: reply.requestID,
            body: String(decoding: body, as: UTF8.self),
        )
    }
}
