//
//  MigrationGuideTests.swift
//  LLMTests
//
//  Compiles what the migration guide tells people to write, as another package would. Nothing is sent.
//

import Foundation
import LLM
import Testing

@Suite("The migration guide")
struct MigrationGuideTests {
    @Test func `a stored conversation can be decoded and converted`() throws {
        let stored = try JSONEncoder().encode(LLM.Conversation(systemPrompt: "Be brief.").addingUserMessage("Hi"))
        var old = try JSONDecoder().decode(LLM.Conversation.self, from: stored)
        old.configuration.model = "claude-opus-5-5"
        let request = LLM.Request(conversation: old, provider: .anthropic(apiKey: "k"))
        #expect(request.model == "claude-opus-5-5")
        #expect(request.system == "Be brief.")
        #expect(request.messages == [.user("Hi")])
    }

    private func callSites(_ llm: LLM, old: LLM.Conversation) async throws {
        var request = LLM.Request(model: "claude-opus-5-5", system: "Be brief.", user: "Name a river.")
        let first = try await llm.send(request)
        request.messages += [first.message, .user("Where does it end?")]
        let response = try await llm.send(request)
        request.messages += [response.message, .toolResults(response.toolCalls.map { call in
            LLM.ToolResult(id: call.id, content: [.text(call.function.name)])
        })]
        for try await event in llm.stream(request) {
            switch event {
            case let .text(delta, _): print(delta)
            case let .reasoning(delta): print(delta)
            case let .toolCall(delta): print(delta)
            case .audio: break
            case let .completed(response): print(response)
            }
        }
        do {
            _ = try await llm.send(LLM.Request(conversation: old, provider: llm.provider))
        } catch let error as LLM.APIError where error.kind == .rateLimited {
            print(error)
        }
    }
}
