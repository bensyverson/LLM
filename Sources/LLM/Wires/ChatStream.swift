//
//  ChatStream.swift
//  LLM
//

import Foundation

/// Reassembles streamed Chat Completions chunks into the completion the whole reply would have been.
struct ChatStream: ReplyStream {
    private struct Call {
        let index: Int?
        let id: String?
        var name: String?
        var arguments = ""
    }

    private let reply: HTTPReply
    /// Members that describe the whole completion, such as its model and usage.
    private var root: [String: JSONValue] = [:]
    private var finishReason: JSONValue?
    /// Which of several alternative answers to read: the one that starts first.
    private var choiceIndex: Int?
    /// Text that arrives as a string under its own name: reasoning and refusals.
    private var texts: [String: String] = [:]
    private var sound = Data()
    private var transcript = ""
    private var details: [JSONValue] = []
    private var parts: [JSONValue] = []
    private var calls: [Call] = []
    private var thoughts = ThoughtSeparator()
    private var warnings: [String] = []
    /// Members this library doesn't read. Only their names matter, for a warning.
    private var unread: [String: JSONValue] = [:]

    /// Whether the server said the stream is over, rather than just stopping.
    private var isDone = false

    private(set) var response: LLM.Response?

    init(reply: HTTPReply) {
        self.reply = reply
    }

    mutating func receive(_ payload: String) throws -> [LLM.Event] {
        var events: [LLM.Event] = []
        for line in LLM.OpenAICompatibleAPI.SSEEvent(event: nil, data: payload).chunks {
            if line == "[DONE]" {
                receiveDone()
                continue
            }
            guard let chunk = try? JSONDecoder().decode(JSONValue.self, from: Data(line.utf8)) else {
                let warning = "Part of the streamed response was skipped: unrecognized chunk."
                if !warnings.contains(warning) {
                    warnings.append(warning)
                }
                continue
            }
            events += try receive(chunk)
        }
        return events
    }

    mutating func receiveDone() {
        isDone = true
    }

    /// Usage can follow the last delta, so the reply is complete only once the stream has ended.
    mutating func close() throws {
        // With audio on, OpenAI never gives a reason, even for a tool call.
        let hasContent = !parts.isEmpty || !calls.isEmpty || !sound.isEmpty || !transcript.isEmpty
        guard let finishReason = finishReason ?? (isDone && hasContent ? .string("stop") : nil) else { return }
        var message = unread.merging(texts.mapValues(JSONValue.string)) { _, text in text }
        message["content"] = .array(parts)
        message["audio"] = .object(["data": .string(sound.base64EncodedString()), "transcript": .string(transcript)])
        message["reasoning_details"] = .array(details)
        message["tool_calls"] = .array(calls.map { call in
            .object([
                "id": .string(call.id ?? ""),
                "function": .object(["name": .string(call.name ?? ""), "arguments": .string(call.arguments)]),
            ])
        })
        root["choices"] = .array([.object(["message": .object(message), "finish_reason": finishReason])])
        var response = try ChatReply.response(from: .object(root), reply: reply)
        response.warnings += warnings
        if self.finishReason == nil, sound.isEmpty, transcript.isEmpty, calls.isEmpty {
            response.warnings.append("The stream ended without saying why, so the reply may be incomplete.")
        }
        self.response = response
    }

    // MARK: - Chunks

    private mutating func receive(_ chunk: JSONValue) throws -> [LLM.Event] {
        let choice = chunk["choices"]?.arrayValue?.first { choice in
            guard let choiceIndex, let index = choice["index"]?.intValue else { return true }
            return index == choiceIndex
        }
        choiceIndex = choiceIndex ?? choice?["index"]?.intValue
        for place in [chunk, choice].compactMap(\.self) {
            if let reported = LLM.OpenAICompatibleAPI.ProviderErrorBody(reportedBy: place) {
                throw LLM.APIError(reported: reported, reply: reply)
            }
        }
        for field in ["id", "model", "usage"] {
            if let value = chunk[field], value != .null {
                root[field] = value
            }
        }
        if let reason = choice?["finish_reason"], reason != .null, reason != .string("") {
            finishReason = reason
        }
        guard let delta = choice?["delta"] else { return [] }

        unread.merge(ChatReply.unreadMembers(of: delta)) { _, new in new }
        var events: [LLM.Event] = []
        for field in ["reasoning", "reasoning_content", "refusal"] {
            if let text = delta[field]?.stringValue, !text.isEmpty {
                texts[field, default: ""] += text
            }
        }
        for detail in delta["reasoning_details"]?.arrayValue ?? [] {
            add(detail)
        }
        let reasoning = ChatReply.reasoning(in: delta)
        if !reasoning.isEmpty {
            events.append(.reasoning(thoughts.separate(reasoning, thought: [])))
        }

        if let text = delta["content"]?.stringValue {
            events += add(part: .object(["type": .string("text"), "text": .string(text)]))
        }
        for part in delta["content"]?.arrayValue ?? [] {
            events += add(part: part)
        }
        if let words = delta["audio"]?["transcript"]?.stringValue, !words.isEmpty {
            transcript += words
            events.append(.text(words))
        }
        if let encoded = delta["audio"]?["data"]?.stringValue, !encoded.isEmpty {
            let piece = try ChatReply.sound(encoded, reply: reply)
            sound += piece
            events.append(.audio(piece))
        }
        for call in delta["tool_calls"]?.arrayValue ?? [] {
            try events.append(.toolCall(add(call: call)))
        }
        return events
    }

    /// Adds a piece of text or thinking to the part before it if they are of a kind.
    private mutating func add(part: JSONValue) -> [LLM.Event] {
        let kind = part["type"]
        let last = parts.last
        let continues = last?["type"] == kind

        switch kind {
        case .string("text"):
            let text = part["text"]?.stringValue ?? ""
            guard !text.isEmpty else { return [] }
            if continues {
                parts.removeLast()
            }
            let existing = continues ? last?["text"]?.stringValue ?? "" : ""
            parts.append(.object(["type": .string("text"), "text": .string(existing + text)]))
            return [.text(text)]
        case .string("thinking"):
            if continues, let last {
                parts[parts.count - 1] = Self.join(thinking: last, part)
            } else {
                parts.append(part)
            }
            let text = ChatReply.thinking(in: part)
            return text.isEmpty ? [] : [.reasoning(thoughts.separate(text, thought: [parts.count - 1]))]
        default:
            parts.append(part)
            return []
        }
    }

    private static func join(thinking first: JSONValue, _ second: JSONValue) -> JSONValue {
        var joined = first.objectValue ?? [:]
        // Anything beside the text, such as a signature, belongs to the thought as a whole.
        joined.merge(second.objectValue ?? [:]) { _, new in new }
        var pieces = first["thinking"]?.arrayValue ?? []
        for piece in second["thinking"]?.arrayValue ?? [] {
            if let text = piece["text"]?.stringValue, let last = pieces.last,
               last["type"] == piece["type"], let existing = last["text"]?.stringValue
            {
                var members = last.objectValue ?? [:]
                members["text"] = .string(existing + text)
                pieces[pieces.count - 1] = .object(members)
            } else {
                pieces.append(piece)
            }
        }
        joined["thinking"] = .array(pieces)
        return .object(joined)
    }

    /// Readable details arrive in pieces that belong together; encrypted ones arrive whole.
    private mutating func add(_ detail: JSONValue) {
        // A signature closes a thought, so text or another signature after it starts the next, unless every piece
        // repeats the signature.
        let isNewThought = details.last?["signature"]?.stringValue?.isEmpty == false
            && detail["signature"] != details.last?["signature"]
            && ["text", "signature"].contains { detail[$0]?.stringValue?.isEmpty == false }
        guard let last = details.last, !isNewThought, last["type"] == detail["type"], last["index"] == detail["index"],
              detail["type"] == .string("reasoning.text") || detail["type"] == .string("reasoning.summary")
        else {
            details.append(detail)
            return
        }
        var joined = last.objectValue ?? [:]
        for (field, value) in detail.objectValue ?? [:] where value != .null {
            if field == "text" || field == "summary" {
                joined[field] = .string((last[field]?.stringValue ?? "") + (value.stringValue ?? ""))
            } else {
                joined[field] = value
            }
        }
        details[details.count - 1] = .object(joined)
    }

    /// Finds the call a piece belongs to. Not every server numbers its calls, or numbers them
    /// correctly, so a new id starts a new call, unless it comes without a name on a number already in use.
    /// Without ids, a new name does, and so does a repeated one once the arguments before it are complete.
    private mutating func add(call piece: JSONValue) throws -> LLM.ToolCallDelta {
        func text(_ value: JSONValue?) -> String? {
            value?.stringValue.flatMap { $0.isEmpty ? nil : $0 }
        }
        let index = piece["index"]?.intValue, id = text(piece["id"]), name = text(piece["function"]?["name"])
        let arguments = try ChatReply.arguments(piece["function"]?["arguments"])

        var existing = calls.lastIndex { call in
            (index == nil || call.index == index) && (id == nil || call.id == id)
        }
        if existing == nil, let index, name == nil, !arguments.isEmpty {
            existing = calls.lastIndex { $0.index == index }
        }
        if id == nil, let name, let position = existing, let known = calls[position].name,
           name != known || (!arguments.isEmpty && Self.isComplete(calls[position].arguments))
        {
            existing = nil
        }
        guard let position = existing else {
            calls.append(Call(index: index, id: id, name: name, arguments: arguments))
            return LLM.ToolCallDelta(index: calls.count - 1, id: id, name: name, argumentsFragment: arguments)
        }
        let newName = calls[position].name == nil ? name : nil
        calls[position].name = calls[position].name ?? name
        calls[position].arguments += arguments
        return LLM.ToolCallDelta(index: position, id: nil, name: newName, argumentsFragment: arguments)
    }

    private static func isComplete(_ arguments: String) -> Bool {
        (try? JSONDecoder().decode(JSONValue.self, from: Data(arguments.utf8)))?.objectValue != nil
    }
}
