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
        let sampled = conversation(.init(model: name, temperature: 0.2, topP: 0.9)).original.request(for: gateway)
        #expect(sampled.temperature == 0.2)
        #expect(sampled.top_p == 0.9)

        let reasoning = conversation(.init(inference: .reasoning, model: name)).original.request(for: .anthropic(apiKey: "k"))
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

    @Test(arguments: [LLM.Provider.lmStudio, .localhost(port: 8080)])
    func `a local model distilled from Claude keeps its temperature`(provider: LLM.Provider) throws {
        let name: API.ModelName = "qwen3.5-27b-claude-4.6-opus-reasoning-distilled"
        let request = conversation(.init(model: name, temperature: 0.2, topP: 0.9)).original.request(for: provider)
        #expect(request.temperature == 0.2)
        #expect(request.top_p == 0.9)

        // A gateway may be serving the real thing, so there the name still counts.
        let gateway = try LLM.Provider.other(#require(URL(string: "https://gateway.test/")), apiKey: "k")
        #expect(conversation(.init(model: "anthropic/claude-opus-5.5", temperature: 0.2)).original.request(for: gateway).temperature == nil)
    }

    // MARK: - The reroute

    /// Sends a conversation with tools to GPT-5, whole or streamed, and returns the reply and the body sent.
    private func reroute(
        _ old: LLM.Conversation, reply: String, streaming: Bool,
    ) async throws -> (response: LLM.ConversationResponse, body: JSONValue) {
        let transport = FakeTransport(.init(body: reply))
        let llm = LLM(provider: .openAI(apiKey: "k"))
        await llm.use(transport)
        var completed: LLM.ConversationResponse?
        if streaming {
            for try await event in await llm.original.streamChat(conversation: old) {
                if case let .completed(response) = event {
                    completed = response
                }
            }
        } else {
            completed = try await llm.original.chat(conversation: old)
        }
        return try (#require(completed), #require(transport.bodies().first))
    }

    private func tooled(maxTokens: Int? = nil) -> LLM.Conversation {
        conversation(.init(model: .gpt52, maxTokens: maxTokens, tools: [Self.tool]))
    }

    private func answer(streaming: Bool) throws -> String {
        try recording("responses_gpt-5.5_turn2" + (streaming ? "_stream.txt" : ".json"))
    }

    @Test(arguments: [false, true])
    func `the reroute says when it leaves out participants' names`(streaming: Bool) async throws {
        var old = tooled()
        #expect(try await reroute(old, reply: answer(streaming: streaming), streaming: streaming).response.warnings.isEmpty)

        old.messages = [API.ChatMessage(content: "I'm in.", role: .user, name: "alice"), API.ChatMessage(content: "Not me.", role: .user, name: "bob")]
        let warnings = try await reroute(old, reply: answer(streaming: streaming), streaming: streaming).response.warnings
        #expect(warnings.count == 1)
        #expect(warnings.first?.contains("names") == true)
    }

    /// Responses refuses a limit under 16, where Chat Completions took 5.
    @Test(arguments: [false, true])
    func `the reroute raises a limit that Responses refuses`(streaming: Bool) async throws {
        for (asked, sent) in [(5, 16), (16, 16), (500, 500)] {
            let body = try await reroute(tooled(maxTokens: asked), reply: answer(streaming: streaming), streaming: streaming).body
            #expect(body["max_output_tokens"] == .integer(sent))
        }
        #expect(try await reroute(tooled(), reply: answer(streaming: streaming), streaming: streaming).body["max_output_tokens"] == nil)

        // The new API leaves it to OpenAI to object.
        let request = LLM.Request(model: "gpt-5.2", user: "U", maxOutputTokens: 5)
        #expect(try body(request, .openAI(apiKey: "k"))["max_output_tokens"] == .integer(5))
    }

    @Test(arguments: [false, true], ["", "Once upon"])
    func `a filtered reply keeps its finish reason through the reroute`(streaming: Bool, text: String) async throws {
        let message = #"{"type":"message","content":[{"type":"output_text","text":"\#(text)"}]}"#
        let reply = #"{"model":"m","status":"incomplete","incomplete_details":{"reason":"content_filter"},"output":[\#(text.isEmpty ? "" : message)]}"#
        let event = #"data: {"type":"response.incomplete","response":\#(reply)}"# + "\n\n"
        let response = try await reroute(tooled(), reply: streaming ? event : reply, streaming: streaming).response
        #expect(response.rawResponse.choices?.first?.finish_reason == "content_filter")
        #expect((response.text ?? "") == text)
    }

    @Test func `a refusal through the reroute still reports stop`() async throws {
        let reply = #"{"model":"m","status":"completed","output":[{"type":"message","content":[{"type":"refusal","refusal":"No."}]}]}"#
        let event = #"data: {"type":"response.completed","response":\#(reply)}"# + "\n\n"
        let response = try await reroute(tooled(), reply: event, streaming: true).response
        #expect(response.rawResponse.choices?.first?.finish_reason == "stop")
        #expect(response.text == nil)
        await #expect(throws: LLM.LLMError.self) {
            _ = try await reroute(tooled(), reply: reply, streaming: false)
        }
    }

    // MARK: - Upgrading a stored conversation

    @Test func `a stored GPT-4o conversation with stop tokens can be sent`() throws {
        let openAI = LLM.Provider.openAI(apiKey: "k")
        let request = LLM.Request(conversation: conversation(.init(model: .gpt4o, stopTokens: ["END"])), provider: openAI)
        #expect(try body(request, openAI)["stop"] == .array([.string("END")]))
    }

    @Test func `a stored GPT-4o conversation keeps its frequency penalty`() throws {
        let openAI = LLM.Provider.openAI(apiKey: "k")
        let old = conversation(.init(model: .gpt4o, frequencyPenalty: 0.5))
        #expect(old.original.request(for: openAI).frequency_penalty == 0.5)
        #expect(try body(LLM.Request(conversation: old, provider: openAI), openAI)["frequency_penalty"] == .number(0.5))
    }

    /// OpenAI refuses a penalty whenever the model reasons (asked 2026-12-20).
    @Test(arguments: [
        ("gpt-4o", nil, true), ("ft:gpt-4.1-mini:me", nil, true),
        ("gpt-5.2", nil, true), ("gpt-5.4", nil, true), ("gpt-5.4-nano", nil, true), ("gpt-5.4-nano", .low, false),
        ("gpt-5.4", API.ChatCompletion.ReasoningEffort.none, true),
        ("gpt-5.5", nil, false), ("gpt-5.5", API.ChatCompletion.ReasoningEffort.none, true), ("gpt-6-luna", nil, false), ("gpt-9", nil, false), ("o3", nil, false),
    ] as [(String, API.ChatCompletion.ReasoningEffort?, Bool)])
    private func `a frequency penalty goes only to the OpenAI models that take it`(
        model: String, effort: API.ChatCompletion.ReasoningEffort?, isSent: Bool,
    ) {
        let name = API.ModelName(rawValue: model)
        let body = conversation(.init(model: name, frequencyPenalty: 0.5, reasoningEffort: effort))
        let oneShot = LLM.ChatConfiguration(
            systemPrompt: "S", user: "U", modelType: .fast, inference: .direct,
            model: name, frequencyPenalty: 0.5, reasoningEffort: effort,
        )
        for request in [body.original.request(for: .openAI(apiKey: "k")), oneShot.original.request(for: .openAI(apiKey: "k"))] {
            #expect(request.frequency_penalty == (isSent ? 0.5 : nil))
        }
        #expect(body.original.request(for: .lmStudio).frequency_penalty == 0.5)
    }

    @Test func `a later system message survives on either of OpenAI's formats`() throws {
        let openAI = LLM.Provider.openAI(apiKey: "k")
        for stopTokens in [nil, ["END"]] {
            var old = conversation(.init(model: .gpt4o, stopTokens: stopTokens))
            old.messages.append(API.ChatMessage(content: "Use Celsius.", role: .system))
            let request = LLM.Request(conversation: old, provider: openAI)
            #expect(request.wire == (stopTokens == nil ? nil : .chatCompletions))
            let sent = try body(request, openAI)
            let history = try #require((sent["messages"] ?? sent["input"])?.arrayValue)
            #expect(history.last?["role"] == .string(stopTokens == nil ? "system" : "user"))
            #expect(try String(decoding: JSONEncoder().encode(history), as: UTF8.self).contains("Use Celsius."))
        }
    }

    /// The original API passes a penalty on to models that refuse it. That is no reason to leave Responses,
    /// which those models need for tools.
    @Test(arguments: ["gpt-6.2-sol", "gpt-5.5", "o3"])
    func `a penalty doesn't move a model that refuses it`(model: String) throws {
        let openAI = LLM.Provider.openAI(apiKey: "k")
        let old = conversation(.init(model: API.ModelName(rawValue: model), frequencyPenalty: 0.5, stopTokens: ["END"], tools: [Self.tool]))
        let request = LLM.Request(conversation: old, provider: openAI)
        #expect(request.wire == nil)
        #expect(try body(request, openAI)["frequency_penalty"] == nil)
    }

    /// The exact sequence in MigratingFromTiers.md, "Bring stored conversations along".
    @Test func `the migration guide's model change gives a request the new model takes`() throws {
        let anthropic = LLM.Provider.anthropic(apiKey: "k")
        var old = conversation(.init(modelType: .fast, inference: .reasoning, temperature: 0.5))
        old.configuration.model = "claude-opus-5-5"
        let sent = try body(LLM.Request(conversation: old, provider: anthropic), anthropic)
        #expect(sent["model"] == .string("claude-opus-5-5"))
        #expect(sent["thinking"]?["type"] == .string("adaptive"))
        #expect(sent["thinking"]?["budget_tokens"] == nil)
        #expect(sent["temperature"] == nil)
    }

    // MARK: - Errors

    #if !canImport(FoundationNetworking)
        @Test(arguments: [
            #"{"error":{"code":402,"message":"Out of credit"}}"#,
            "{\n  \"error\": {\n    \"code\": 402,\n    \"message\": \"Out of credit\"\n  }\n}\n",
            ": PROCESSING\n\n{\"error\":{\"code\":402,\"message\":\"Out of credit\"}}",
        ])
        func `a whole JSON error answering a stream request is thrown`(reply: String) async throws {
            let server = StubServer(body: reply)
            for provider in [LLM.Provider.other(server.url, apiKey: nil), .anthropic(apiKey: "k", baseURL: server.url)] {
                await #expect {
                    _ = try await record(LLM(provider: provider).original.streamChat(conversation: conversation(.init())))
                } throws: { error in
                    guard case API.OpenAIError.providerError(code: "402", message: "Out of credit") = error else { return false }
                    return true
                }
            }
        }

        @Test func `stray lines in a working stream are still ignored`() async throws {
            let server = StubServer(body: """
            {"error":"not an event"}
            data: {"choices":[{"index":0,"delta":{"content":"Hi"}}]}

            {"error":"nor is this"}
            data: [DONE]

            """)
            let stream = await LLM(provider: .other(server.url, apiKey: nil)).original.streamChat(conversation: conversation(.init()))
            #expect(try await record(stream).completed?.text == "Hi")
        }
    #endif
}
