//
//  MessagesLiveTests.swift
//  LLMTests
//
//  Small PAID requests to Anthropic, off unless asked for:
//  LLM_LIVE_TESTS=1 ANTHROPIC_API_KEY=... swift test --filter Live
//

import Foundation
@testable import LLM
import Testing

private let anthropicKey: String? = {
    let environment = ProcessInfo.processInfo.environment
    return environment["LLM_LIVE_TESTS"] == "1" ? environment["ANTHROPIC_API_KEY"] : nil
}()

@Suite("Live Claude tool loop", .enabled(if: anthropicKey != nil))
struct MessagesLiveTests {
    @Test(arguments: ["claude-opus-5-5", "claude-sonnet-5-5"], [false, true])
    func `two turns with thinking replayed`(model: String, streaming: Bool) async throws {
        let llm = try LLM(provider: .anthropic(apiKey: #require(anthropicKey)))
        func send(_ request: LLM.Request) async throws -> LLM.Response {
            guard streaming else { return try await llm.send(request, through: MessagesCoder.self) }
            let (events, continuation) = AsyncStream.makeStream(of: LLM.Event.self)
            let response = try await llm.stream(request, through: MessagesCoder.self) { continuation.yield($0) }
            continuation.finish()
            var text = "", thoughts = ""
            for await event in events {
                switch event {
                case let .text(delta, _): text += delta
                case let .reasoning(delta): thoughts += delta
                default: break
                }
            }
            #expect(text == response.text ?? "")
            #expect(thoughts == response.reasoning ?? "")
            return response
        }

        var request = LLM.Request(
            model: model, system: "Always use the tool for weather.",
            user: """
            Three friends split a bill: Ana paid 2/5, Ben paid 3/7 of the remainder, and Cy paid the last $36. \
            Work out the total carefully, then look up the weather in Paris. Finish with the total and the temperature.
            """,
        )
        request.effort = .high
        request.tools = [LLM.OpenAICompatibleAPI.ToolDefinition(function: LLM.OpenAICompatibleAPI.FunctionDefinition(
            name: "get_weather", description: "Look up the current weather in a city.",
            parameters: .object(properties: ["city": .string()], required: ["city"]),
        ))]

        let first = try await send(request)
        #expect(first.stopReason == .toolUse)
        request.messages.append(first.message)
        request.messages.append(.toolResults(first.toolCalls.map { LLM.ToolResult(id: $0.id, content: [.text("18C, rain")]) }))
        let second = try await send(request)
        #expect(second.stopReason == .endTurn)
        #expect(second.text?.contains("18") == true)
        #expect(second.text?.contains("105") == true)
    }
}
