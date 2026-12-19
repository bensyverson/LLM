//
//  ChatCompletionResponse+Joined.swift
//  LLM
//

extension LLM.OpenAICompatibleAPI.ChatCompletionResponse {
    /// The reply's text from either response format, with all text blocks joined, or `nil` if there is none.
    var joinedText: String? {
        joined(.text, \.text) ?? choices?.first?.message.textContent
    }

    /// The reply's reasoning from either response format, with all thinking blocks joined, or `nil` if there is none.
    var joinedThinking: String? {
        joined(.thinking, \.thinking) ?? choices?.first?.message.reasoning_content
    }

    private func joined(_ type: Content.ContentType, _ field: KeyPath<Content, String?>) -> String? {
        let pieces = (content ?? []).filter { $0.type == type }.compactMap { $0[keyPath: field] }
        return pieces.isEmpty ? nil : pieces.joined()
    }
}
