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
protocol OriginalCalls: Actor {
    func chat(configuration: LLM.ChatConfiguration) async throws -> LLM.OpenAICompatibleAPI.ChatCompletionResponse
    func chat(configuration: LLM.ChatConfiguration) async throws -> String
    func chat(conversation: LLM.Conversation) async throws -> LLM.ConversationResponse
    func startConversation(
        systemPrompt: String, userMessage: String, configuration: LLM.ConversationConfiguration,
    ) async throws -> LLM.ConversationResponse
    func streamChat(conversation: LLM.Conversation) -> AsyncThrowingStream<LLM.StreamEvent, Error>
    func streamConversation(
        systemPrompt: String, userMessage: String, configuration: LLM.ConversationConfiguration,
    ) -> AsyncThrowingStream<LLM.StreamEvent, Error>
}

extension OriginalCalls {
    func startConversation(systemPrompt: String, userMessage: String) async throws -> LLM.ConversationResponse {
        try await startConversation(systemPrompt: systemPrompt, userMessage: userMessage, configuration: .init())
    }

    func streamConversation(systemPrompt: String, userMessage: String) -> AsyncThrowingStream<LLM.StreamEvent, Error> {
        streamConversation(systemPrompt: systemPrompt, userMessage: userMessage, configuration: .init())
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

extension LLM: OriginalCalls {
    nonisolated var original: any OriginalCalls {
        self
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
