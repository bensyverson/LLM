//
//  RequestBodyGoldenTests.swift
//  LLMTests
//
//  Pins the exact request bodies the original API sends, for every provider and tier.
//

import Foundation
@testable import LLM
import Testing

@Suite("Golden request bodies")
struct RequestBodyGoldenTests {
    private typealias API = LLM.OpenAICompatibleAPI

    private static let providers: [(String, LLM.Provider)] = [
        ("openAI", .openAI(apiKey: "test")),
        ("anthropic", .anthropic(apiKey: "test")),
        ("mistral", .mistral(apiKey: "test")),
        ("lmStudio", .lmStudio),
        ("localhost", .localhost(port: 8080)),
        ("other", .other(URL(filePath: "/"), apiKey: nil)),
    ]

    private static let tiers: [LLM.ModelType] = [.fast, .standard, .flagship]
    private static let inferences: [LLM.InferenceType] = [.direct, .reasoning]

    private static let tool = API.ToolDefinition(
        function: API.FunctionDefinition(
            name: "get_weather",
            description: "Look up the weather",
            parameters: .object(properties: ["city": .string(description: "City")], required: ["city"]),
        ),
    )

    /// A history that covers text, a tool call and a tool result.
    private static let toolHistory: [API.ChatMessage] = [
        API.ChatMessage(content: "Weather in Paris?", role: .user),
        API.ChatMessage(
            content: nil,
            role: .assistant,
            tool_calls: [API.ToolCall(
                id: "call_1",
                function: API.FunctionCall(name: "get_weather", arguments: #"{"city":"Paris"}"#),
            )],
        ),
        API.ChatMessage(content: "18C, rain", role: .tool, tool_call_id: "call_1"),
    ]

    private func json(_ request: API.ChatCompletion) throws -> String {
        try String(decoding: GoldenFile.encoder.encode(request), as: UTF8.self)
    }

    private func configuration(
        _ tier: LLM.ModelType = .fast,
        _ inference: LLM.InferenceType,
        model: API.ModelName? = nil,
        tools: Bool,
        tuned: Bool,
    ) -> LLM.ConversationConfiguration {
        LLM.ConversationConfiguration(
            modelType: tier,
            inference: inference,
            model: model,
            temperature: tuned ? 0.5 : nil,
            frequencyPenalty: tuned ? 0.25 : nil,
            topP: tuned ? 0.75 : nil,
            maxTokens: tuned ? 500 : nil,
            maxReasoningTokens: tuned ? 2048 : nil,
            reasoningEffort: tuned ? .max : nil,
            stopTokens: tuned ? ["END"] : nil,
            tools: tools ? [Self.tool] : nil,
            toolChoice: tools ? .auto : nil,
            parallelToolCalls: tools ? true : nil,
        )
    }

    @Test func `conversation bodies for every provider tier and tool setting`() throws {
        var bodies: [String: String] = [:]
        for (name, provider) in Self.providers {
            for tier in Self.tiers {
                for inference in Self.inferences {
                    for tools in [false, true] {
                        for tuned in [false, true] {
                            let conversation = LLM.Conversation(
                                systemPrompt: "Be brief.",
                                messages: tools ? Self.toolHistory : [API.ChatMessage(content: "Hello", role: .user)],
                                configuration: configuration(tier, inference, tools: tools, tuned: tuned),
                            )
                            let key = "\(name).\(tier).\(inference).\(tools ? "tools" : "plain").\(tuned ? "tuned" : "defaults")"
                            bodies[key] = try json(conversation.original.request(for: provider))
                        }
                    }
                }
            }
        }
        try GoldenFile(name: "conversation_bodies.tsv").verify(bodies)
    }

    @Test func `one shot bodies for every provider and tier`() throws {
        var bodies: [String: String] = [:]
        for (name, provider) in Self.providers {
            for tier in Self.tiers {
                for inference in Self.inferences {
                    for tuned in [false, true] {
                        let config = LLM.ChatConfiguration(
                            systemPrompt: "Be brief.",
                            user: "Hello",
                            modelType: tier,
                            inference: inference,
                            temperature: tuned ? 0.5 : nil,
                            frequencyPenalty: tuned ? 0.25 : nil,
                            topP: tuned ? 0.75 : nil,
                            maxTokens: tuned ? 500 : nil,
                            maxReasoningTokens: tuned ? 2048 : nil,
                            reasoningEffort: tuned ? .max : nil,
                            stopTokens: tuned ? ["END"] : nil,
                        )
                        let key = "\(name).\(tier).\(inference).\(tuned ? "tuned" : "defaults")"
                        bodies[key] = try json(config.original.request(for: provider))
                    }
                }
            }
        }
        try GoldenFile(name: "one_shot_bodies.tsv").verify(bodies)
    }

    /// Older models named explicitly must keep sampling parameters and thinking budgets.
    @Test func `bodies for explicitly named older models`() throws {
        let cases: [(LLM.Provider, [API.ModelName])] = [
            (.openAI(apiKey: "test"), [.gpt35turbo, .gpt4, .gpt4turbo, .gpt4o, .gpt4oMini, .gpt41, .gpt41Nano, .gpt52]),
            (.anthropic(apiKey: "test"), [.claude45Opus, .claude45Sonnet, .claude45Haiku, .claude46Opus, .claude46Sonnet]),
            (.mistral(apiKey: "test"), [.mistralSmall, .devstral]),
            (.localhost(port: 8080), [API.ModelName(rawValue: "qwen4-35b-a3b")]),
        ]
        var bodies: [String: String] = [:]
        for (provider, models) in cases {
            for model in models {
                for inference in Self.inferences {
                    let conversation = LLM.Conversation(
                        systemPrompt: "Be brief.",
                        messages: [API.ChatMessage(content: "Hello", role: .user)],
                        configuration: configuration(.fast, inference, model: model, tools: false, tuned: true),
                    )
                    bodies["\(model.rawValue).\(inference)"] = try json(conversation.original.request(for: provider))
                }
            }
        }
        try GoldenFile(name: "older_model_bodies.tsv").verify(bodies)
    }
}
