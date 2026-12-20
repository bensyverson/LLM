//
//  CallersProbes.swift
//  LLMTests
//
//  Review zw3Edj: programs written for the original API must keep working unchanged.
//

import Foundation
@testable import LLM
import Testing

@Suite("Review probes: existing callers")
struct CallersProbes {
    private typealias API = LLM.OpenAICompatibleAPI

    private static let tool = API.ToolDefinition(function: API.FunctionDefinition(
        name: "f", description: "d", parameters: .object(properties: ["c": .string()]),
    ))

    private func conversation(_ configuration: LLM.ConversationConfiguration) -> LLM.Conversation {
        LLM.Conversation(systemPrompt: "S", configuration: configuration).addingUserMessage("U")
    }

    private func body(_ request: LLM.Request, _ provider: LLM.Provider) throws -> JSONValue {
        try JSONDecoder().decode(JSONValue.self, from: LLM.body(for: request, provider: provider))
    }

    // MARK: - Model names

    /// OpenRouter, Vertex and LiteLLM spellings of Claude 4, none of which carry a `-0` or a `-2025` date.
    private static let undatedClaude4 = [
        "anthropic/claude-sonnet-4", "anthropic/claude-opus-4", "anthropic/claude-sonnet-4:beta",
        "claude-sonnet-4@20250514", "claude-opus-4@20250514", "claude-4-sonnet-20250514", "claude-4-opus-20250514",
    ]

    @Test(arguments: undatedClaude4)
    func `every spelling of Claude 4 keeps sampling and a thinking budget`(model: String) throws {
        let gateway = try LLM.Provider.other(#require(URL(string: "https://gateway.test/")), apiKey: "k")
        let name = API.ModelName(rawValue: model)
        let sampled = conversation(.init(model: name, temperature: 0.2, topP: 0.9)).request(for: gateway)
        #expect(sampled.temperature == 0.2)
        #expect(sampled.top_p == 0.9)

        let reasoning = conversation(.init(inference: .reasoning, model: name)).request(for: .anthropic(apiKey: "k"))
        #expect(reasoning.thinking?.type == .enabled)
        #expect(reasoning.thinking?.budget_tokens == 1024)
        #expect(reasoning.output_config == nil)
    }

    @Test(arguments: ["anthropic/claude-opus-4.8", "anthropic/claude-sonnet-5", "claude-opus-4-7", "claude-opus-5-5@20261001", "claude-sonnet-40"])
    func `later Claude models are still treated as modern`(model: String) {
        let name = API.ModelName(rawValue: model)
        #expect(name.supportsAdaptiveThinking)
        #expect(name.alwaysSkipSamplingParams)
    }

    @Test(.disabled("job K2nPzB")) func `a local model distilled from Claude keeps its temperature`() {
        let name: API.ModelName = "qwen3.5-27b-claude-4.6-opus-reasoning-distilled"
        let request = conversation(.init(model: name, temperature: 0.2, topP: 0.9)).request(for: .lmStudio)
        #expect(request.temperature == 0.2)
        #expect(request.top_p == 0.9)
    }

    // MARK: - The reroute

    @Test(.disabled("job ZXq6Pm")) func `a participant's name survives the reroute`() async throws {
        let transport = try FakeTransport(.init(body: recording("responses_gpt-5.5_turn2.json")))
        let llm = LLM(provider: .openAI(apiKey: "k"))
        await llm.use(transport)
        var old = LLM.Conversation(systemPrompt: "S", configuration: .init(model: .gpt52, tools: [Self.tool]))
        old.messages = [API.ChatMessage(content: "I'm in.", role: .user, name: "alice"), API.ChatMessage(content: "Not me.", role: .user, name: "bob")]
        let response = try await llm.chat(conversation: old)
        let sent = try #require(transport.requests.first?.httpBody)
        // Sending it some other way or saying that it was lost would both do. Today neither happens.
        #expect(String(decoding: sent, as: UTF8.self).contains("alice") || !response.warnings.isEmpty)
    }

    // MARK: - Upgrading a stored conversation

    @Test(.disabled("job gUQh50")) func `a stored GPT-4o conversation with stop tokens can be sent`() throws {
        let openAI = LLM.Provider.openAI(apiKey: "k")
        let request = LLM.Request(conversation: conversation(.init(model: .gpt4o, stopTokens: ["END"])), provider: openAI)
        #expect(throws: Never.self) { try body(request, openAI) }
    }

    @Test(.disabled("job gUQh50")) func `a stored GPT-4o conversation keeps its frequency penalty`() throws {
        let openAI = LLM.Provider.openAI(apiKey: "k")
        let old = conversation(.init(model: .gpt4o, frequencyPenalty: 0.5))
        #expect(old.request(for: openAI).frequency_penalty == 0.5)
        #expect(try body(LLM.Request(conversation: old, provider: openAI), openAI)["frequency_penalty"] == .number(0.5))
    }

    /// The exact sequence in MigratingFromTiers.md, "Bring stored conversations along".
    @Test(.disabled("job 0EMCdY")) func `the migration guide's model change gives a request the new model takes`() throws {
        let anthropic = LLM.Provider.anthropic(apiKey: "k")
        var request = LLM.Request(conversation: conversation(.init(modelType: .fast, inference: .reasoning)), provider: anthropic)
        request.model = "claude-opus-5-5"
        #expect(try body(request, anthropic)["thinking"]?["budget_tokens"] == nil)
    }

    // MARK: - Errors

    #if !canImport(FoundationNetworking)
        @Test(.disabled("job qkppP1")) func `a whole JSON error answering a stream request is thrown`() async throws {
            let server = StubServer(body: #"{"error":{"code":402,"message":"Out of credit"}}"#)
            let llm = LLM(provider: .other(server.url, apiKey: nil))
            await #expect(throws: API.OpenAIError.self) {
                _ = try await record(llm.streamChat(conversation: conversation(.init())))
            }
        }
    #endif
}
