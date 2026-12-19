//
//  OpenAIStreamChunk+Decoding.swift
//  LLM
//
//  Decodes each field of a streamed chunk on its own, so one unfamiliar field
//  is reported as an issue instead of discarding the whole chunk.
//

extension LLM.OpenAICompatibleAPI.OpenAIStreamChunk {
    enum DecodingKeys: String, CodingKey {
        case id, object, model, choices, usage
    }

    init(from decoder: Decoder) throws {
        let container = try decoder.container(keyedBy: DecodingKeys.self)
        var issues: [String] = []
        id = container.decodeLeniently(String.self, forKey: .id, issues: &issues)
        object = container.decodeLeniently(String.self, forKey: .object, issues: &issues)
        model = container.decodeLeniently(String.self, forKey: .model, issues: &issues)
        choices = container.decodeLeniently([Choice].self, forKey: .choices, issues: &issues)
        usage = container.decodeLeniently(UsageChunk.self, forKey: .usage, issues: &issues)
        error = try LLM.OpenAICompatibleAPI.ProviderErrorBody(reportedBy: JSONValue(from: decoder))
        self.issues = issues + (choices ?? []).flatMap(\.delta.issues)
    }
}

extension LLM.OpenAICompatibleAPI.OpenAIStreamChunk.Choice {
    enum DecodingKeys: String, CodingKey {
        case index, delta, finish_reason
    }

    init(from decoder: Decoder) throws {
        let container = try decoder.container(keyedBy: DecodingKeys.self)
        index = try container.decodeIfPresent(Int.self, forKey: .index) ?? 0
        delta = try container.decode(LLM.OpenAICompatibleAPI.OpenAIStreamChunk.Delta.self, forKey: .delta)
        finish_reason = try container.decodeIfPresent(String.self, forKey: .finish_reason)
    }
}

extension LLM.OpenAICompatibleAPI.OpenAIStreamChunk.Delta {
    enum DecodingKeys: String, CodingKey {
        case role, content, reasoning_content, reasoning, tool_calls
    }

    init(from decoder: Decoder) throws {
        let container = try decoder.container(keyedBy: DecodingKeys.self)
        var issues: [String] = []
        role = container.decodeLeniently(String.self, forKey: .role, issues: &issues)
        reasoning_content = container.decodeLeniently(String.self, forKey: .reasoning_content, issues: &issues)
        reasoning = container.decodeLeniently(String.self, forKey: .reasoning, issues: &issues)
        tool_calls = container.decodeLeniently(
            [LLM.OpenAICompatibleAPI.OpenAIStreamChunk.ToolCallChunk].self, forKey: .tool_calls, issues: &issues,
        )

        // Content is a string from most providers and an array of parts from Mistral,
        // which can switch from one to the other partway through a reply.
        if let text = try? container.decodeIfPresent(String.self, forKey: .content) {
            parts = [.text(text)]
        } else {
            parts = container.decodeLeniently([LLM.OpenAICompatibleAPI.OpenAIStreamChunk.StreamedPart].self, forKey: .content, issues: &issues) ?? []
        }
        for case let .unrecognized(type) in parts {
            issues.append("content part `\(type)`")
        }
        self.issues = issues
    }
}

extension LLM.OpenAICompatibleAPI.OpenAIStreamChunk.StreamedPart: Decodable {
    enum DecodingKeys: String, CodingKey {
        case type, text, thinking
    }

    init(from decoder: Decoder) throws {
        let container = try decoder.container(keyedBy: DecodingKeys.self)
        let type = try container.decode(String.self, forKey: .type)
        switch type {
        case "text":
            self = try .text(container.decode(String.self, forKey: .text))
        case "thinking":
            self = try .thinking(container.decode(LLM.OpenAICompatibleAPI.ThinkingText.self, forKey: .thinking).text)
        default:
            self = .unrecognized(type)
        }
    }
}

extension KeyedDecodingContainer {
    /// Decodes a field if it has the expected shape; otherwise records the field's name and returns `nil`.
    func decodeLeniently<T: Decodable>(_ type: T.Type, forKey key: Key, issues: inout [String]) -> T? {
        do {
            return try decodeIfPresent(type, forKey: key)
        } catch {
            issues.append("field `\(key.stringValue)`")
            return nil
        }
    }
}
