//
//  StoredJSONGoldenTests.swift
//  LLMTests
//
//  Apps persist Conversation and ConversationResponse. These pins prove that
//  JSON stored by an earlier version still loads and re-encodes unchanged.
//

import Foundation
@testable import LLM
import Testing

@Suite("Golden stored JSON")
struct StoredJSONGoldenTests {
    private typealias API = LLM.OpenAICompatibleAPI

    private static let toolCall = API.ToolCall(
        id: "call_1",
        function: API.FunctionCall(name: "get_weather", arguments: #"{"city":"Paris"}"#),
    )

    private static let fullConversation = LLM.Conversation(
        systemPrompt: "Be brief.",
        messages: [
            API.ChatMessage(content: [.text("What is this?"), .image(data: Data([1, 2, 3]), mediaType: "image/png")], role: .user),
            API.ChatMessage(content: "A picture.", role: .assistant, reasoning_content: "Looking."),
            API.ChatMessage(content: nil, role: .assistant, tool_calls: [toolCall]),
            API.ChatMessage(content: "18C", role: .tool, tool_call_id: "call_1"),
        ],
        configuration: LLM.ConversationConfiguration(
            modelType: .flagship,
            inference: .reasoning,
            model: .claude47Opus,
            temperature: 0.5,
            frequencyPenalty: 0.25,
            repeatPenalty: 0.125,
            topP: 0.75,
            maxTokens: 500,
            maxReasoningTokens: 2048,
            reasoningEffort: .high,
            stopTokens: ["END"],
            cacheTTL: .oneHour,
            tools: [API.ToolDefinition(function: API.FunctionDefinition(
                name: "get_weather",
                description: "Look up the weather",
                parameters: .object(properties: ["city": .string(description: "City")], required: ["city"]),
            ))],
            toolChoice: .auto,
            parallelToolCalls: true,
        ),
    )

    private static let minimalConversation = LLM.Conversation(systemPrompt: "")

    private static let openAIResponse = LLM.ConversationResponse(
        text: "Hi",
        thinking: "Hmm",
        toolCalls: [toolCall],
        conversation: fullConversation,
        rawResponse: API.ChatCompletionResponse(
            id: "chatcmpl-1",
            object: .chatCompletion,
            system_fingerprint: "fp_1",
            usage: API.ChatCompletionResponse.Usage(
                prompt_tokens: 10,
                completion_tokens: 5,
                total_tokens: 15,
                prompt_tokens_details: .init(cached_tokens: 4),
            ),
            model: "gpt-5.5",
            created: Date(timeIntervalSinceReferenceDate: 1000),
            choices: [.init(
                index: 0,
                message: API.ChatMessage(content: "Hi", role: .assistant, tool_calls: [toolCall], reasoning_content: "Hmm"),
                finish_reason: "stop",
            )],
        ),
        warnings: ["A warning"],
    )

    private static let anthropicResponse = LLM.ConversationResponse(
        text: "Hi",
        thinking: "Hmm",
        toolCalls: [],
        conversation: minimalConversation,
        rawResponse: API.ChatCompletionResponse(
            id: "msg_1",
            usage: API.ChatCompletionResponse.Usage(
                input_tokens: 10,
                output_tokens: 5,
                cache_creation_input_tokens: 3,
                cache_read_input_tokens: 2,
            ),
            model: "claude-opus-4-7",
            content: [
                .init(type: .thinking, thinking: "Hmm", signature: "sig"),
                .init(type: .redacted_thinking, data: Data([4, 5, 6])),
                .init(type: .text, text: "Hi"),
                .init(type: .tool_use, id: "toolu_1", name: "get_weather", input: ["city": .string("Paris")]),
                .init(type: .tool_result, tool_use_id: "toolu_1", content: "18C"),
            ],
        ),
    )

    /// Operator builds responses around an empty raw response, so that shape must stay loadable.
    private static let emptyRawResponse = LLM.ConversationResponse(
        text: "Hi",
        thinking: nil,
        toolCalls: [],
        conversation: minimalConversation,
        rawResponse: API.ChatCompletionResponse(),
    )

    private func encode(_ value: some Encodable) throws -> String {
        try String(decoding: GoldenFile.encoder.encode(value), as: UTF8.self)
    }

    @Test func `stored conversations encode the same way and still load`() throws {
        let file = GoldenFile(name: "stored_conversations.tsv")
        try file.verify([
            "full": encode(Self.fullConversation),
            "minimal": encode(Self.minimalConversation),
        ])
        for (key, stored) in try file.load() {
            let loaded: LLM.Conversation = try JSONDecoder().decode(LLM.Conversation.self, from: Data(stored.utf8))
            #expect(try encode(loaded) == stored, "\(key) changed on a round trip")
        }
    }

    @Test func `stored responses encode the same way and still load`() throws {
        let file = GoldenFile(name: "stored_responses.tsv")
        try file.verify([
            "anthropic": encode(Self.anthropicResponse),
            "emptyRaw": encode(Self.emptyRawResponse),
            "openAI": encode(Self.openAIResponse),
        ])
        for (key, stored) in try file.load() {
            let loaded: LLM.ConversationResponse = try JSONDecoder().decode(LLM.ConversationResponse.self, from: Data(stored.utf8))
            #expect(try encode(loaded) == stored, "\(key) changed on a round trip")
        }
    }
}
