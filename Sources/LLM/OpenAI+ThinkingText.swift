//
//  OpenAI+ThinkingText.swift
//  LLM
//

extension LLM.OpenAICompatibleAPI {
    /// The text of a `{"type": "thinking"}` content part, as Mistral sends it.
    ///
    /// The `thinking` member is an array of text parts. A plain string is accepted too.
    struct ThinkingText: Decodable {
        let text: String

        private struct Part: Decodable {
            let text: String?
        }

        init(from decoder: Decoder) throws {
            let container = try decoder.singleValueContainer()
            if let plain = try? container.decode(String.self) {
                text = plain
            } else {
                text = try container.decode([Part].self).compactMap(\.text).joined()
            }
        }
    }
}
