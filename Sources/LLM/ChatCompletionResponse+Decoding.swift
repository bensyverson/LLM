//
//  ChatCompletionResponse+Decoding.swift
//  LLM
//
//  Tolerant decoding: anything unfamiliar that isn't part of the reply itself is
//  left out rather than failing the whole response.
//

import Foundation

public extension LLM.OpenAICompatibleAPI.ChatCompletionResponse {
    internal enum DecodingKeys: String, CodingKey {
        case id, object, system_fingerprint, usage, model, created, choices, content
    }

    init(from decoder: Decoder) throws {
        let container = try decoder.container(keyedBy: DecodingKeys.self)
        try self.init(
            id: try? container.decodeIfPresent(String.self, forKey: .id),
            object: try? container.decodeIfPresent(ObjectType.self, forKey: .object),
            system_fingerprint: try? container.decodeIfPresent(String.self, forKey: .system_fingerprint),
            usage: (try? container.decodeIfPresent(Usage.self, forKey: .usage)) ?? Usage(),
            model: container.decodeIfPresent(String.self, forKey: .model) ?? "",
            created: try? container.decodeIfPresent(Date.self, forKey: .created),
            choices: container.decodeIfPresent([Choice].self, forKey: .choices),
            content: container.decodeIfPresent([Content].self, forKey: .content),
        )
    }
}

public extension LLM.OpenAICompatibleAPI.ChatCompletionResponse.Content {
    internal enum DecodingKeys: String, CodingKey {
        case type, text, thinking, data, signature, id, name, input, tool_use_id, content
    }

    init(from decoder: Decoder) throws {
        let container = try decoder.container(keyedBy: DecodingKeys.self)
        guard let known = try ContentType(rawValue: container.decode(String.self, forKey: .type)), known != .unknown else {
            // An unfamiliar block may reuse these names for other shapes, so keep only what fits.
            type = .unknown
            text = try? container.decodeIfPresent(String.self, forKey: .text)
            id = try? container.decodeIfPresent(String.self, forKey: .id)
            name = try? container.decodeIfPresent(String.self, forKey: .name)
            input = try? container.decodeIfPresent([String: JSONValue].self, forKey: .input)
            tool_use_id = try? container.decodeIfPresent(String.self, forKey: .tool_use_id)
            content = try? container.decodeIfPresent(String.self, forKey: .content)
            return
        }
        type = known
        text = try container.decodeIfPresent(String.self, forKey: .text)
        thinking = try container.decodeIfPresent(String.self, forKey: .thinking)
        data = try container.decodeIfPresent(Data.self, forKey: .data)
        signature = try container.decodeIfPresent(String.self, forKey: .signature)
        id = try container.decodeIfPresent(String.self, forKey: .id)
        name = try container.decodeIfPresent(String.self, forKey: .name)
        input = try container.decodeIfPresent([String: JSONValue].self, forKey: .input)
        tool_use_id = try container.decodeIfPresent(String.self, forKey: .tool_use_id)
        content = try container.decodeIfPresent(String.self, forKey: .content)
    }
}
