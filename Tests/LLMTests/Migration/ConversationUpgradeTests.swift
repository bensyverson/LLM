//
//  ConversationUpgradeTests.swift
//  LLMTests
//
//  Turning a conversation from the original API into a neutral request.
//

import Foundation
@testable import LLM
import Testing

@Suite("Upgrading a conversation")
struct ConversationUpgradeTests {
    private let anthropic = LLM.Provider.anthropic(apiKey: "k")
    private let openAI = LLM.Provider.openAI(apiKey: "k")
    private let mistral = LLM.Provider.mistral(apiKey: "k")

    private func conversation(_ configuration: LLM.ConversationConfiguration = .init()) -> LLM.Conversation {
        LLM.Conversation(systemPrompt: "Be brief.", configuration: configuration).addingUserMessage("Hi")
    }

    @Test func `the history carries over`() {
        let call = LLM.OpenAICompatibleAPI.ToolCall(id: "1", function: .init(name: "f", arguments: "{}"))
        let old = conversation()
            .addingAssistantMessage("Hello")
            .addingUserMessage([.text("Look"), .image(data: Data([1]), mediaType: "image/png"), .pdf(data: Data([2]), title: "a.pdf")])
            .addingAssistantToolCallMessage([call])
            .addingToolResultMessage(toolCallId: "1", content: "42")
        let request = LLM.Request(conversation: old, provider: anthropic)
        #expect(request.system == "Be brief.")
        #expect(request.messages == [
            .user("Hi"),
            LLM.Message(role: .assistant, content: [.text("Hello")]),
            .user([
                .text("Look"), .image(data: Data([1]), mediaType: "image/png"),
                .document(data: Data([2]), mediaType: "application/pdf", title: "a.pdf"),
            ]),
            LLM.Message(role: .assistant, content: [.toolCall(call)]),
            .toolResults([LLM.ToolResult(id: "1", content: [.text("42")])]),
        ])
    }

    @Test func `a tier becomes the exact model it stood for`() {
        for provider in [anthropic, openAI, mistral] {
            let request = LLM.Request(conversation: conversation(.init(modelType: .flagship)), provider: provider)
            #expect(request.model == provider.original.model(type: .flagship, inference: .direct))
        }
        #expect(LLM.Request(conversation: conversation(.init(model: "m")), provider: anthropic).model == "m")
    }

    @Test func `settings carry over as the original API would have sent them`() {
        let tool = LLM.OpenAICompatibleAPI.ToolDefinition(
            function: .init(name: "f", description: "d", parameters: .object(properties: [:], required: [])),
        )
        let request = LLM.Request(conversation: conversation(.init(
            modelType: .fast, temperature: 0.5, frequencyPenalty: 0.1, maxTokens: 10, stopTokens: ["x"], enableCaching: false,
            tools: [tool], toolChoice: .required, parallelToolCalls: false,
        )), provider: mistral)
        #expect(request.temperature == 0.5)
        #expect(request.maxOutputTokens == 10)
        #expect(request.stopSequences == ["x"])
        #expect(request.caching == .off)
        #expect(request.tools == [tool])
        #expect(request.toolChoice == .required)
        #expect(request.parallelToolCalls == false)
        #expect(request.extraBody == ["frequency_penalty": .number(0.1)])

        let claude = LLM.Request(conversation: conversation(.init(
            model: "claude-opus-5-5", temperature: 0.5, stopTokens: ["x"], cacheTTL: .oneHour,
        )), provider: anthropic)
        #expect(claude.temperature == nil, "Opus 5.5 refuses it")
        #expect(claude.stopSequences == ["x"])
        #expect(claude.caching == .automatic(ttl: .oneHour))
    }

    /// OpenAI refuses this setting in a request without tools.
    @Test func `a setting about tools needs tools`() {
        let request = LLM.Request(conversation: conversation(.init(model: .gpt4o, parallelToolCalls: true)), provider: openAI)
        #expect(request.parallelToolCalls == nil)
    }

    @Test func `settings the new format refuses are left out`() {
        let request = LLM.Request(conversation: conversation(.init(
            model: "gpt-6.2-sol", temperature: 0.5, frequencyPenalty: 0.1, stopTokens: ["x"],
        )), provider: openAI)
        #expect(request.temperature == nil)
        #expect(request.stopSequences == [])
        #expect(request.extraBody == [:])
    }

    @Test func `reasoning carries over in the form the model takes`() throws {
        let modern = LLM.Request(conversation: conversation(.init(inference: .reasoning, model: "claude-opus-5-5")), provider: anthropic)
        #expect(modern.effort == .high)
        #expect(modern.extraBody == [:])

        let legacy = LLM.Request(
            conversation: conversation(.init(modelType: .fast, inference: .reasoning, maxReasoningTokens: 2048)), provider: anthropic,
        )
        #expect(legacy.effort == nil)
        let body = try JSONDecoder().decode(JSONValue.self, from: LLM.body(for: legacy, provider: anthropic))
        #expect(body["thinking"]?["budget_tokens"] == .integer(2048))

        #expect(LLM.Request(conversation: conversation(.init(modelType: .flagship, inference: .reasoning)), provider: openAI).effort == .high)
        #expect(LLM.Request(conversation: conversation(), provider: anthropic).effort == nil)
    }

    @Test func `a system message partway through isn't lost`() throws {
        var old = conversation()
        old.messages.append(LLM.OpenAICompatibleAPI.ChatMessage(content: "New rule", role: .system))
        for provider in [anthropic, openAI, mistral] {
            let body = try LLM.body(for: LLM.Request(conversation: old, provider: provider), provider: provider)
            #expect(String(decoding: body, as: UTF8.self).contains("New rule"))
        }
    }

    @Test func `an empty system prompt isn't sent`() {
        let old = LLM.Conversation(systemPrompt: "").addingUserMessage("Hi")
        #expect(LLM.Request(conversation: old, provider: anthropic).system == nil)
        #expect(LLM.Request(conversation: old, provider: mistral).system == nil)
    }
}
