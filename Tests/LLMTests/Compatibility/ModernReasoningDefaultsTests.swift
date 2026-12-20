//
//  ModernReasoningDefaultsTests.swift
//  LLMTests
//
//  Numbered GPT models after GPT-5 follow its reasoning defaults, on OpenAI only.
//

import Foundation
@testable import LLM
import Testing

@Suite("Reasoning defaults for modern OpenAI models")
struct ModernReasoningDefaultsTests {
    private typealias API = LLM.OpenAICompatibleAPI

    /// Both builders must agree, so every check runs against each.
    private func requests(
        _ model: String,
        _ provider: LLM.Provider = .openAI(apiKey: "test"),
        inference: LLM.InferenceType = .reasoning,
        maxTokens: Int? = nil,
        effort: API.ChatCompletion.ReasoningEffort? = nil,
    ) -> [API.ChatCompletion] {
        let name = API.ModelName(rawValue: model)
        let conversation = LLM.Conversation(
            systemPrompt: "S",
            messages: [API.ChatMessage(content: "U", role: .user)],
            configuration: LLM.ConversationConfiguration(
                inference: inference, model: name, maxTokens: maxTokens, reasoningEffort: effort,
            ),
        )
        let oneShot = LLM.ChatConfiguration(
            systemPrompt: "S", user: "U", modelType: .fast, inference: inference,
            model: name, maxTokens: maxTokens, reasoningEffort: effort,
        )
        return [conversation.original.request(for: provider), oneShot.original.request(for: provider)]
    }

    @Test(arguments: ["gpt-5.5", "gpt-6-luna", "gpt-6.2-sol", "gpt-9", "gpt-10-x", "ft:gpt-6-luna:acme::abc"])
    func `reasoning is uncapped with high effort by default`(model: String) {
        for request in requests(model) {
            #expect(request.max_completion_tokens == nil)
            #expect(request.max_tokens == nil)
            #expect(request.reasoning_effort == .high)
        }
    }

    @Test func `the caller's own limit and effort win`() {
        for request in requests("gpt-6-luna", maxTokens: 500, effort: .low) {
            #expect(request.max_completion_tokens == 1524)
            #expect(request.reasoning_effort == .low)
        }
    }

    @Test func `max effort is clamped as it is for GPT-5`() {
        for request in requests("gpt-6-luna", effort: .max) {
            #expect(request.reasoning_effort == .xhigh)
        }
    }

    @Test func `direct inference sends no effort`() {
        for request in requests("gpt-6-luna", inference: .direct) {
            #expect(request.reasoning_effort == nil)
        }
    }

    /// These don't take the same effort values, so they keep today's behaviour.
    @Test(arguments: ["gpt-4o", "gpt-4.1", "gpt-3.5-turbo", "o1-mini", "o3", "gpt-audio-1.5"])
    func `older and unnumbered OpenAI models are unchanged`(model: String) {
        for request in requests(model) {
            #expect(request.max_completion_tokens == 1024)
            #expect(request.reasoning_effort == nil)
        }
    }

    @Test func `other providers are unchanged`() {
        for request in requests("gpt-6-luna", .lmStudio) {
            #expect(request.max_tokens == 1024)
            #expect(request.reasoning_effort == nil)
        }
    }
}
