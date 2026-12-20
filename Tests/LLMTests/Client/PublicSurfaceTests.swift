//
//  PublicSurfaceTests.swift
//  LLMTests
//
//  Uses the library as another package would: no @testable import, so a missing `public` fails to build.
//

import Foundation
import LLM
import Testing

@Suite("The public surface")
struct PublicSurfaceTests {
    @Test func `a request can be written in one go`() throws {
        let tool = LLM.OpenAICompatibleAPI.ToolDefinition(
            function: .init(name: "f", description: "d", parameters: .object(properties: [:], required: [])),
        )
        let request = LLM.Request(
            model: "claude-opus-5-5", system: "S", user: "Hi", tools: [tool], toolChoice: .auto, parallelToolCalls: true,
            effort: .high, reasoningDisplay: .omitted, maxOutputTokens: 10, temperature: 1, topP: 1, stopSequences: ["x"],
            caching: .off, wire: .messages, extraBody: ["a": .bool(true)],
        )
        #expect(request.model == LLM.OpenAICompatibleAPI.ModelName(rawValue: "claude-opus-5-5"))
        #expect(request.messages == [.user("Hi")])
        #expect(try JSONDecoder().decode(LLM.Request.self, from: JSONEncoder().encode(request)) == request)

        let name = "from-a-variable"
        #expect(LLM.Request(model: name, user: "Hi").model.rawValue == name)
        #expect(try !LLM.body(for: request, provider: .anthropic(apiKey: "k")).isEmpty)
    }

    @Test func `every value can be built and read`() {
        let call = LLM.OpenAICompatibleAPI.ToolCall(id: "1", function: .init(name: "f", arguments: "{}"))
        let opaque = LLM.Opaque(wire: .chatCompletions, json: .null)
        let message = LLM.Message(role: .assistant, content: [
            .reasoning(text: "Hmm", replay: opaque), .text("One moment", phase: .commentary), .text("Hi"), .toolCall(call), .opaque(opaque),
        ])
        let response = LLM.Response(
            message: message, stopReason: .toolUse, usage: LLM.Usage(inputTokens: 1, outputTokens: 2, cacheReadTokens: 3),
            model: "m", requestID: "r", warnings: [],
        )
        #expect(response.text == "One momentHi")
        #expect(response.finalAnswer == "Hi")
        #expect(response.reasoning == "Hmm")
        #expect(response.toolCalls == [call])
        #expect(response.usage.totalInputTokens == 4)
        #expect([response.message].droppingReasoning().first?.content.count == 4)

        let result = LLM.ToolResult(id: "1", content: [.image(data: Data(), mediaType: "image/png")], isError: true)
        #expect(LLM.Message.toolResults([result]).content == [.toolResult(result)])
        #expect(LLM.Message.user([.document(data: Data(), mediaType: "application/pdf", title: nil)]).role == .user)

        let error = LLM.APIError(kind: .overloaded, message: "Busy", status: 529, retryAfter: .seconds(1))
        #expect(error.isRetryable)
        #expect(error.localizedDescription.contains("Busy"))
        #expect(LLM.Effort(rawValue: "turbo").rawValue == "turbo")
    }

    @Test func `audio can be asked for, sent and read`() throws {
        let output = LLM.AudioOutput(voice: "alloy", format: .wav)
        var request = LLM.Request(model: "m", messages: [.user([.audio(data: Data([1]), format: .mp3)])], audio: output)
        #expect(LLM.Request(model: "m", user: "Hi", audio: output).audio == output)
        request.audio = nil
        let clip = LLM.AudioClip(data: Data([1]), format: LLM.AudioFormat(rawValue: "flac"), transcript: "Hi")
        let response = LLM.Response(
            message: .user("Hi"), stopReason: .endTurn, usage: LLM.Usage(), model: "m", audio: clip,
        )
        #expect(response.audio?.transcript == "Hi")
        #expect(try JSONDecoder().decode(LLM.Response.self, from: JSONEncoder().encode(response)) == response)
    }

    @Test func `facts can be written and corrected by hand`() throws {
        var info = LLM.ModelInfo(
            id: "m", displayName: "M",
            facts: LLM.ModelFacts(
                efforts: [.low], imageInput: true, pdfInput: true, audioInput: true, audioOutput: true, tools: true,
                forcedToolChoice: true, sampling: true, contextWindow: 1, maxOutputTokens: 1,
            ),
            isDeprecated: true,
        )
        info.facts.efforts = nil
        let request = LLM.Request(model: info.id, user: "Hi", facts: info.facts)
        #expect(request.facts == info.facts)
        #expect(LLM.Request(model: info.id, messages: [], facts: info.facts).facts == info.facts)
        #expect(try JSONDecoder().decode(LLM.ModelInfo.self, from: JSONEncoder().encode(info)) == info)
    }

    /// Compiles the shapes a caller writes; nothing is sent.
    private func callSites(_ llm: LLM) async throws {
        let names = try await llm.models().map(\.id)
        let info = try await llm.modelInfo(for: names[0])
        _ = try await llm.send(.init(model: info.id, user: "Hi", effort: info.facts.efforts?.last, facts: info.facts))
        let reply = try await llm.send(.init(model: "m", user: "Hi", effort: .low))
        _ = reply.text
        for try await event in llm.stream(.init(model: "m", messages: [reply.message])) {
            switch event {
            case let .text(delta, phase): _ = (delta, phase)
            case let .reasoning(delta): _ = delta
            case let .audio(sound): _ = sound.count
            case let .toolCall(delta): _ = delta.argumentsFragment
            case let .completed(response): _ = response
            }
        }
    }
}
