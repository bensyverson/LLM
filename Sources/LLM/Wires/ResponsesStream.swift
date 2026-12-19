//
//  ResponsesStream.swift
//  LLM
//

import Foundation

/// Turns the events of a streamed Responses reply into deltas, then into the same
/// ``LLM/Response`` the whole reply would have given.
struct ResponsesStream {
    private let reply: HTTPReply
    /// Finished output items by position. The first version of an item is provisional: its
    /// encrypted reasoning changes by the time it is done, so only the finished one is kept.
    private var items: [Int: JSONValue] = [:]
    /// Position among the tool calls, by position in the output.
    private var toolIndexes: [Int: Int] = [:]
    /// The phase of each message, by position in the output.
    private var phases: [Int: LLM.Phase] = [:]
    /// The summary the last reasoning delta belonged to.
    private var currentThought: [Int]?
    private var hasUnreadableEvent = false

    /// The complete reply, once the final event has arrived.
    private(set) var response: LLM.Response?

    init(reply: HTTPReply) {
        self.reply = reply
    }

    /// Takes one event's `data:` payload and returns the deltas it carries.
    ///
    /// - Throws: ``LLM/APIError`` if the event reports that the reply failed.
    mutating func receive(_ payload: String) throws -> [LLM.Event] {
        guard let event = try? JSONDecoder().decode(JSONValue.self, from: Data(payload.utf8)) else {
            hasUnreadableEvent = true
            return []
        }
        if let reported = LLM.OpenAICompatibleAPI.ProviderErrorBody(reportedBy: event) {
            throw LLM.APIError(reported: reported, reply: reply)
        }

        let position = event["output_index"]?.intValue ?? 0
        let delta = event["delta"]?.stringValue ?? ""
        switch event["type"]?.stringValue {
        case "response.output_text.delta" where !delta.isEmpty:
            return [.text(delta, phase: phases[position])]
        case "response.reasoning_summary_text.delta" where !delta.isEmpty:
            return [.reasoning(separated(delta, thought: [position, event["summary_index"]?.intValue ?? 0]))]
        case "response.reasoning_text.delta" where !delta.isEmpty:
            return [.reasoning(separated(delta, thought: [position, event["content_index"]?.intValue ?? 0]))]
        case "response.output_item.added":
            phases[position] = event["item"]?["phase"]?.stringValue.map(LLM.Phase.init)
            guard let item = event["item"], item["type"]?.stringValue == "function_call" else { return [] }
            let index = toolIndexes.count
            toolIndexes[position] = index
            return [.toolCall(LLM.ToolCallDelta(
                index: index,
                id: item["call_id"]?.stringValue,
                name: item["name"]?.stringValue,
                argumentsFragment: item["arguments"]?.stringValue ?? "",
            ))]
        case "response.function_call_arguments.delta":
            guard let index = toolIndexes[position], !delta.isEmpty else { return [] }
            return [.toolCall(LLM.ToolCallDelta(index: index, id: nil, name: nil, argumentsFragment: delta))]
        case "response.output_item.done":
            items[position] = event["item"]
            return []
        case "response.completed", "response.incomplete", "response.failed":
            let finished = items.sorted { $0.key < $1.key }.map(\.value)
            var response = try ResponsesCoder.response(
                from: event["response"] ?? .null, items: finished.isEmpty ? nil : finished, reply: reply,
            )
            if hasUnreadableEvent {
                response.warnings.append("Part of the streamed response was skipped: unrecognized event.")
            }
            self.response = response
            return []
        default:
            return []
        }
    }

    /// Puts a blank line before each new thought, matching ``LLM/Response/reasoning``.
    private mutating func separated(_ delta: String, thought: [Int]) -> String {
        defer { currentThought = thought }
        return currentThought == nil || currentThought == thought ? delta : "\n\n" + delta
    }
}
