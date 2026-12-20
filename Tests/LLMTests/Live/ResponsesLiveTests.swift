//
//  ResponsesLiveTests.swift
//  LLMTests
//
//  Small PAID requests to OpenAI, off unless asked for:
//  LLM_LIVE_TESTS=1 OPENAI_API_KEY=... swift test --filter Live
//

import Foundation
@testable import LLM
import Testing

private let openAIKey: String? = {
    let environment = ProcessInfo.processInfo.environment
    return environment["LLM_LIVE_TESTS"] == "1" ? environment["OPENAI_API_KEY"] : nil
}()

@Suite("Live OpenAI tool loop", .enabled(if: openAIKey != nil))
struct ResponsesLiveTests {
    private func conversation(_ model: String?) -> LLM.Conversation {
        LLM.Conversation(
            systemPrompt: "Always use the tool for weather. Answer in one sentence.",
            configuration: LLM.ConversationConfiguration(
                modelType: .flagship, inference: .reasoning,
                model: model.map { LLM.OpenAICompatibleAPI.ModelName(rawValue: $0) },
                temperature: 0.5, reasoningEffort: .low,
                tools: [LLM.OpenAICompatibleAPI.ToolDefinition(function: LLM.OpenAICompatibleAPI.FunctionDefinition(
                    name: "get_weather", description: "Look up the current weather in a city.",
                    parameters: .object(properties: ["city": .string()], required: ["city"]),
                ))],
            ),
        ).addingUserMessage("What is 17*23, and what's the weather in Paris?")
    }

    private func streamed(_ llm: LLM, _ conversation: LLM.Conversation) async throws -> LLM.ConversationResponse {
        var text = ""
        var completed: LLM.ConversationResponse?
        for try await event in await llm.original.streamChat(conversation: conversation) {
            switch event {
            case let .textDelta(delta): text += delta
            case let .completed(response): completed = response
            default: break
            }
        }
        let response = try #require(completed)
        #expect(text == response.text ?? "")
        return response
    }

    /// `nil` is the `.flagship` tier.
    @Test(arguments: [nil, "gpt-6.3-astra", "gpt-6-luna"], [false, true])
    func `two turns with a tool`(model: String?, streaming: Bool) async throws {
        let llm = try LLM(provider: .openAI(apiKey: #require(openAIKey)))
        func send(_ conversation: LLM.Conversation) async throws -> LLM.ConversationResponse {
            streaming ? try await streamed(llm, conversation) : try await llm.original.chat(conversation: conversation)
        }

        let first = try await send(conversation(model))
        let call = try #require(first.toolCalls.first)
        #expect(call.function.arguments.contains("Paris"))

        let second = try await send(first.conversation.addingToolResultMessage(toolCallId: call.id, content: "18C, rain"))
        #expect(second.text?.contains("18") == true)
        #expect(second.text?.contains("391") == true)
        #expect((second.rawResponse.usage.prompt_tokens ?? 0) > 0)
    }

    /// The neutral core replays reasoning and phases, which the original API can't.
    @Test func `replayed reasoning and phases are accepted`() async throws {
        let llm = try LLM(provider: .openAI(apiKey: #require(openAIKey)))
        var request = LLM.Request(model: "gpt-6.3-astra", user: "Say what you'll do, then check the weather in Paris with the tool.")
        request.tools = conversation(nil).configuration.tools ?? []
        request.effort = .medium
        let first = try await llm.send(request, through: ResponsesCoder.self)
        request.messages.append(LLM.Message(
            role: .assistant,
            // Sends a phase even if the model made no remark this time.
            content: [.text("One moment.", phase: .commentary)] + first.message.content,
        ))
        request.messages.append(.toolResults(first.toolCalls.map { LLM.ToolResult(id: $0.id, content: [.text("18C, rain")]) }))
        let second = try await llm.send(request, through: ResponsesCoder.self)
        #expect(second.finalAnswer?.contains("18") == true)
    }
}
