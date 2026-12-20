//
//  ModernModelRequestTests.swift
//  LLMTests
//
//  Models released after this API was designed must not be sent parameters they reject.
//

import Foundation
@testable import LLM
import Testing

@Suite("Requests for modern models")
struct ModernModelRequestTests {
    private typealias API = LLM.OpenAICompatibleAPI

    /// Both builders must agree, so every check runs against each.
    private func requests(_ model: String, _ provider: LLM.Provider, _ inference: LLM.InferenceType = .direct) -> [API.ChatCompletion] {
        let name = API.ModelName(rawValue: model)
        let conversation = LLM.Conversation(
            systemPrompt: "S",
            messages: [API.ChatMessage(content: "U", role: .user)],
            configuration: LLM.ConversationConfiguration(
                inference: inference, model: name, temperature: 0.5, topP: 0.9, stopTokens: ["END"],
            ),
        )
        let oneShot = LLM.ChatConfiguration(
            systemPrompt: "S", user: "U", modelType: .fast, inference: inference,
            model: name, temperature: 0.5, topP: 0.9, stopTokens: ["END"],
        )
        return [conversation.original.request(for: provider), oneShot.original.request(for: provider)]
    }

    @Test(arguments: ["gpt-6.2-sol", "gpt-6-luna", "gpt-5.5", "o3", "gpt-9"])
    func `modern OpenAI models get no sampling or stop parameters`(model: String) {
        for request in requests(model, .openAI(apiKey: "test")) {
            #expect(request.temperature == nil)
            #expect(request.top_p == nil)
            #expect(request.stop == nil)
        }
    }

    @Test(arguments: ["gpt-4o", "gpt-4.1-mini", "gpt-3.5-turbo", "chatgpt-4o-latest", "ft:gpt-4o-mini:acme::abc"])
    func `older OpenAI models keep sampling and stop parameters`(model: String) {
        for request in requests(model, .openAI(apiKey: "test")) {
            #expect(request.temperature == 0.5)
            #expect(request.top_p == 0.9)
            #expect(request.stop == ["END"])
        }
    }

    @Test(arguments: [
        LLM.Provider.mistral(apiKey: "test"), .lmStudio, .localhost(port: 1), .other(URL(filePath: "/"), apiKey: nil),
    ])
    func `other providers keep sampling and stop parameters`(provider: LLM.Provider) {
        for request in requests("gpt-6.2-sol", provider) {
            #expect(request.temperature == 0.5)
            #expect(request.stop == ["END"])
        }
    }

    @Test(arguments: [
        "claude-opus-5-5", "claude-sonnet-5-5", "claude-haiku-5-5", "claude-fable-5-2", "claude-opus-5", "claude-opus-4-8",
    ])
    func `modern Claude models think adaptively and get no sampling parameters`(model: String) {
        for request in requests(model, .anthropic(apiKey: "test"), .reasoning) {
            #expect(request.thinking?.type == .adaptive)
            #expect(request.thinking?.budget_tokens == nil)
            #expect(request.output_config?.effort == "high")
        }
        for request in requests(model, .anthropic(apiKey: "test"), .direct) {
            #expect(request.thinking == nil)
            #expect(request.temperature == nil)
            #expect(request.top_p == nil)
            #expect(request.stop_sequences == ["END"])
        }
    }

    /// Dated and proxied spellings of older models, which an exact match would miss.
    /// Names that aren't Claude at all, behind a custom base URL, keep today's behaviour.
    @Test(arguments: [
        "claude-sonnet-4-5-20250929", "claude-3-7-sonnet-20250219", "claude-opus-4-1", "claude-sonnet-4-20250514",
        "anthropic/claude-opus-4.5", "kimi-k3",
    ])
    func `older Claude and other models keep a thinking budget and sampling`(model: String) {
        for request in requests(model, .anthropic(apiKey: "test"), .reasoning) {
            #expect(request.thinking?.type == .enabled)
            #expect(request.thinking?.budget_tokens == 1024)
            #expect(request.output_config == nil)
        }
        for request in requests(model, .anthropic(apiKey: "test"), .direct) {
            #expect(request.temperature == 0.5)
        }
    }
}
