//
//  MessagesStream.swift
//  LLM
//

import Foundation

/// Reassembles a streamed Messages reply into the message object the whole reply would have been.
struct MessagesStream: ReplyStream {
    private let reply: HTTPReply
    /// The message so far, without its content.
    private var message: [String: JSONValue] = [:]
    /// Content blocks by position.
    private var blocks: [Int: [String: JSONValue]] = [:]
    /// Tool input arrives as fragments of JSON text, by position.
    private var inputs: [Int: String] = [:]
    /// Position among the client's tool calls, by position in the content.
    private var toolIndexes: [Int: Int] = [:]
    private var thoughts = ThoughtSeparator()
    private var warnings: [String] = []

    private(set) var response: LLM.Response?

    init(reply: HTTPReply) {
        self.reply = reply
    }

    mutating func receive(_ payload: String) throws -> [LLM.Event] {
        guard let event = try? JSONDecoder().decode(JSONValue.self, from: Data(payload.utf8)) else {
            warn("event")
            return []
        }
        if let reported = LLM.OpenAICompatibleAPI.ProviderErrorBody(reportedBy: event) {
            throw LLM.APIError(reported: reported, reply: reply)
        }

        let position = event["index"]?.intValue ?? 0
        switch event["type"]?.stringValue {
        case "message_start":
            message = event["message"]?.objectValue ?? [:]
        case "content_block_start":
            let block = event["content_block"]?.objectValue ?? [:]
            blocks[position] = block
            if block["type"]?.stringValue == "tool_use" {
                let index = toolIndexes.count
                toolIndexes[position] = index
                return [.toolCall(LLM.ToolCallDelta(
                    index: index, id: block["id"]?.stringValue, name: block["name"]?.stringValue, argumentsFragment: "",
                ))]
            }
        case "content_block_delta":
            return extend(position, with: event["delta"])
        case "message_delta":
            message.merge(event["delta"]?.objectValue ?? [:]) { _, new in new }
            // These counts replace the provisional ones the stream opened with.
            let usage = message["usage"]?.objectValue ?? [:]
            let counts = (event["usage"]?.objectValue ?? [:]).filter { $0.value != .null }
            message["usage"] = .object(usage.merging(counts) { _, new in new })
        case "message_stop":
            try finish()
        default:
            break
        }
        return []
    }

    private mutating func extend(_ position: Int, with delta: JSONValue?) -> [LLM.Event] {
        switch delta?["type"]?.stringValue {
        case "text_delta":
            let text = append(delta?["text"], to: "text", at: position)
            return text.isEmpty ? [] : [.text(text)]
        case "thinking_delta":
            let text = append(delta?["thinking"], to: "thinking", at: position)
            return text.isEmpty ? [] : [.reasoning(thoughts.separate(text, thought: [position]))]
        case "signature_delta":
            append(delta?["signature"], to: "signature", at: position)
            return []
        case "input_json_delta":
            let fragment = delta?["partial_json"]?.stringValue ?? ""
            inputs[position, default: ""] += fragment
            guard let index = toolIndexes[position], !fragment.isEmpty else { return [] }
            return [.toolCall(LLM.ToolCallDelta(index: index, id: nil, name: nil, argumentsFragment: fragment))]
        case "citations_delta":
            let citations = blocks[position]?["citations"]?.arrayValue ?? []
            blocks[position]?["citations"] = .array(citations + [delta?["citation"]].compactMap(\.self))
            return []
        case let kind:
            warn(kind ?? "delta")
            return []
        }
    }

    @discardableResult
    private mutating func append(_ value: JSONValue?, to field: String, at position: Int) -> String {
        let addition = value?.stringValue ?? ""
        let existing = blocks[position]?[field]?.stringValue ?? ""
        blocks[position]?[field] = .string(existing + addition)
        return addition
    }

    private mutating func finish() throws {
        for (position, text) in inputs where !text.isEmpty {
            // A client tool gets the text as it arrived, because decoding rounds large numbers.
            // So does anyone looking at input that doesn't parse, which was cut off.
            let isClientTool = toolIndexes[position] != nil
            let input = isClientTool ? nil : try? JSONDecoder().decode(JSONValue.self, from: Data(text.utf8))
            blocks[position]?["input"] = input ?? .string(text)
        }
        message["content"] = .array(blocks.sorted { $0.key < $1.key }.map { .object($0.value) })
        var response = try MessagesCoder.response(from: .object(message), reply: reply)
        response.warnings += warnings
        self.response = response
    }

    private mutating func warn(_ problem: String) {
        let warning = "Part of the streamed response was skipped: unrecognized \(problem)."
        if !warnings.contains(warning) {
            warnings.append(warning)
        }
    }
}
