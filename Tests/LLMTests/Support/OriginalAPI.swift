//
//  OriginalAPI.swift
//  LLMTests
//
//  Reaches the original API's deprecated methods without a warning at every call.
//  `conversation.original.request(for:)` runs the same public method as `conversation.request(for:)`.
//  Swift Testing refuses tests marked deprecated, which is the usual way to keep them quiet.
//

import LLM

/// The original API's calls to a model.
protocol OriginalCalls: Sendable {
    func chat(configuration: LLM.ChatConfiguration) async throws -> LLM.OpenAICompatibleAPI.ChatCompletionResponse
    func chat(configuration: LLM.ChatConfiguration) async throws -> String
    func chat(conversation: LLM.Conversation) async throws -> LLM.ConversationResponse
    func startConversation(systemPrompt: String, userMessage: String) async throws -> LLM.ConversationResponse
    func startConversation(
        systemPrompt: String, userMessage: String, configuration: LLM.ConversationConfiguration,
    ) async throws -> LLM.ConversationResponse
    func streamChat(conversation: LLM.Conversation) async -> AsyncThrowingStream<LLM.StreamEvent, Error>
    func streamConversation(systemPrompt: String, userMessage: String) async -> AsyncThrowingStream<LLM.StreamEvent, Error>
}

/// Passes each call on to the public method, default arguments included.
///
/// `LLM` doesn't conform itself, because the protocol's methods would then stand in for its own
/// wherever a test calls them, and hide a public method that no longer compiles.
private struct OriginalCaller: OriginalCalls {
    let llm: LLM

    @available(*, deprecated, message: "Calls the original API.")
    func chat(configuration: LLM.ChatConfiguration) async throws -> LLM.OpenAICompatibleAPI.ChatCompletionResponse {
        try await llm.chat(configuration: configuration)
    }

    @available(*, deprecated, message: "Calls the original API.")
    func chat(configuration: LLM.ChatConfiguration) async throws -> String {
        try await llm.chat(configuration: configuration)
    }

    @available(*, deprecated, message: "Calls the original API.")
    func chat(conversation: LLM.Conversation) async throws -> LLM.ConversationResponse {
        try await llm.chat(conversation: conversation)
    }

    @available(*, deprecated, message: "Calls the original API.")
    func startConversation(systemPrompt: String, userMessage: String) async throws -> LLM.ConversationResponse {
        try await llm.startConversation(systemPrompt: systemPrompt, userMessage: userMessage)
    }

    @available(*, deprecated, message: "Calls the original API.")
    func startConversation(
        systemPrompt: String, userMessage: String, configuration: LLM.ConversationConfiguration,
    ) async throws -> LLM.ConversationResponse {
        try await llm.startConversation(systemPrompt: systemPrompt, userMessage: userMessage, configuration: configuration)
    }

    @available(*, deprecated, message: "Calls the original API.")
    func streamChat(conversation: LLM.Conversation) async -> AsyncThrowingStream<LLM.StreamEvent, Error> {
        await llm.streamChat(conversation: conversation)
    }

    @available(*, deprecated, message: "Calls the original API.")
    func streamConversation(systemPrompt: String, userMessage: String) async -> AsyncThrowingStream<LLM.StreamEvent, Error> {
        await llm.streamConversation(systemPrompt: systemPrompt, userMessage: userMessage)
    }
}

/// The original API's way to see the body it would send.
protocol OriginalBody {
    func request(for provider: LLM.Provider) -> LLM.OpenAICompatibleAPI.ChatCompletion
}

/// The original API's choice of a model by tier.
protocol OriginalTiers {
    func model(type: LLM.ModelType, inference: LLM.InferenceType) -> LLM.OpenAICompatibleAPI.ModelName
}

extension LLM {
    nonisolated var original: any OriginalCalls {
        OriginalCaller(llm: self)
    }
}

extension LLM.Conversation: OriginalBody {
    var original: any OriginalBody {
        self
    }
}

extension LLM.ChatConfiguration: OriginalBody {
    var original: any OriginalBody {
        self
    }
}

extension LLM.Provider: OriginalTiers {
    var original: any OriginalTiers {
        self
    }
}
