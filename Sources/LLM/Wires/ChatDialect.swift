//
//  ChatDialect.swift
//  LLM
//
//  Chat Completions as each provider speaks it. They read replies alike and differ in what they accept.
//

import Foundation

/// Where providers disagree about the Chat Completions format.
enum ChatDialect {
    /// Local servers and anything else that follows OpenAI's original format.
    case standard
    case openAI
    case openRouter
    case mistral

    /// Whether replayed reasoning in this form means anything to the provider.
    ///
    /// They share an API format, so a conversation can move between them carrying
    /// reasoning the next one would refuse or ignore.
    func accepts(_ replay: JSONValue) -> Bool {
        let isContentPart = replay["type"] != nil
        return switch self {
        case .standard: !isContentPart
        case .openAI: false
        case .openRouter: !isContentPart && replay["reasoning_content"] == nil
        case .mistral: isContentPart
        }
    }
}

enum StandardChat: ChatCompletionsCoder {
    static let dialect = ChatDialect.standard
}

enum OpenAIChat: ChatCompletionsCoder {
    static let dialect = ChatDialect.openAI
}

enum OpenRouterChat: ChatCompletionsCoder {
    static let dialect = ChatDialect.openRouter
}

enum MistralChat: ChatCompletionsCoder {
    static let dialect = ChatDialect.mistral
}
