//
//  PublicLiveTests.swift
//  LLMTests
//
//  Small requests to every provider through the public API, off unless asked for. All but the
//  local server's are PAID, and each provider is skipped without its key or address:
//  LLM_LIVE_TESTS=1 OPENROUTER_API_KEY=... MISTRAL_API_KEY=... LLM_LOCAL_PORT=8080 LLM_LOCAL_MODEL=... swift test --filter Live
//

import Foundation
import LLM
import Testing

private enum Live: String, CaseIterable {
    case gemini, claudeOnOpenRouter, mistral, local, openAI, anthropic

    var environmentKey: String {
        switch self {
        case .gemini, .claudeOnOpenRouter: "OPENROUTER_API_KEY"
        case .mistral: "MISTRAL_API_KEY"
        case .local: "LLM_LOCAL_PORT"
        case .openAI: "OPENAI_API_KEY"
        case .anthropic: "ANTHROPIC_API_KEY"
        }
    }

    var setting: String? {
        let environment = ProcessInfo.processInfo.environment
        return environment["LLM_LIVE_TESTS"] == "1" ? environment[environmentKey] : nil
    }

    var provider: LLM.Provider? {
        guard let setting else { return nil }
        return switch self {
        case .gemini, .claudeOnOpenRouter: .openRouter(apiKey: setting)
        case .mistral: .mistral(apiKey: setting)
        case .local: Int(setting).map { .localhost(port: $0) }
        case .openAI: .openAI(apiKey: setting)
        case .anthropic: .anthropic(apiKey: setting)
        }
    }

    var model: LLM.OpenAICompatibleAPI.ModelName {
        switch self {
        case .gemini: "google/gemini-4-argon"
        case .claudeOnOpenRouter: "anthropic/claude-sonnet-5.5"
        case .mistral: "mistral-5-flash"
        case .local: .init(rawValue: ProcessInfo.processInfo.environment["LLM_LOCAL_MODEL"] ?? "qwen4-35b-a3b")
        case .openAI: "gpt-6-luna"
        case .anthropic: "claude-haiku-5-5"
        }
    }

    static var available: [Live] {
        allCases.filter { $0.provider != nil }
    }
}

@Suite("Live public API", .enabled(if: !Live.available.isEmpty))
struct PublicLiveTests {
    @Test(arguments: Live.available, [false, true])
    private func `two turns with a tool, reasoning replayed`(live: Live, streaming: Bool) async throws {
        let llm = try LLM(provider: #require(live.provider))
        func send(_ request: LLM.Request) async throws -> LLM.Response {
            guard streaming else { return try await llm.send(request) }
            var text = "", thoughts = "", kinds: [String] = [], completed: LLM.Response?
            for try await event in llm.stream(request) {
                switch event {
                case let .text(delta, _): text += delta; kinds.append("text")
                case let .reasoning(delta): thoughts += delta; kinds.append("reasoning")
                case .toolCall, .audio: break
                case let .completed(response): completed = response
                }
            }
            let response = try #require(completed)
            #expect(text == response.text ?? "")
            #expect(thoughts == response.reasoning ?? "")
            #expect(thoughts.isEmpty || kinds.first == "reasoning", "Thinking arrives before the answer")
            return response
        }

        var request = LLM.Request(
            model: live.model, system: "Always use the tool for weather.",
            user: """
            Three friends split a bill: Ana paid 2/5, Ben paid 3/7 of the remainder, and Cy paid the last $36. \
            Work out the total carefully, then look up the weather in Paris. Finish with the total and the temperature.
            """,
            tools: [LLM.OpenAICompatibleAPI.ToolDefinition(function: .init(
                name: "get_weather", description: "Look up the current weather in a city.",
                parameters: .object(properties: ["city": .string()], required: ["city"]),
            ))],
            effort: .high, maxOutputTokens: 6000,
        )
        let first = try await send(request)
        #expect(first.stopReason == .toolUse)
        #expect(first.usage.outputTokens > 0)
        #expect(first.warnings == [])
        request.messages.append(first.message)
        request.messages.append(.toolResults(first.toolCalls.map { LLM.ToolResult(id: $0.id, content: [.text("18C, rain")]) }))
        let second = try await send(request)
        #expect(second.stopReason == .endTurn)
        #expect(second.text?.contains("18") == true)
        #expect(second.text?.contains("105") == true)
        print("[live] \(live) streaming=\(streaming) reasoning=\(first.reasoning?.count ?? 0) chars, id=\(first.requestID != nil), \(second.usage)")
    }

    private static let redSquare = "iVBORw0KGgoAAAANSUhEUgAAAEAAAABACAIAAAAlC+aJAAAAb0lEQVR4nO3PAQkAAAyEwO9feoshgnABdLep8QUNyPEFDcjxBQ3I8QUNyPEFDcjxBQ3I8QUNyPEFDcjxBQ3I8QUNyPEFDcjxBQ3I8QUNyPEFDcjxBQ3I8QUNyPEFDcjxBQ3I8QUNyPEFDcjxBQ3IPanc8OLDQitxAAAAAElFTkSuQmCC"
    private static let marmalade = "JVBERi0xLjQKMSAwIG9iajw8L1R5cGUvQ2F0YWxvZy9QYWdlcyAyIDAgUj4+IGVuZG9iagoyIDAgb2JqPDwvVHlwZS9QYWdlcy9LaWRzWzMgMCBSXS9Db3VudCAxPj4gZW5kb2JqCjMgMCBvYmo8PC9UeXBlL1BhZ2UvUGFyZW50IDIgMCBSL01lZGlhQm94WzAgMCA0MDAgMjAwXS9Db250ZW50cyA0IDAgUi9SZXNvdXJjZXM8PC9Gb250PDwvRjEgNSAwIFI+Pj4+Pj4gZW5kb2JqCjQgMCBvYmo8PC9MZW5ndGggNTg+PnN0cmVhbQpCVCAvRjEgMjQgVGYgNDAgMTAwIFRkIChUaGUgY29kZSB3b3JkIGlzIG1hcm1hbGFkZS4pIFRqIEVUCmVuZHN0cmVhbSBlbmRvYmoKNSAwIG9iajw8L1R5cGUvRm9udC9TdWJ0eXBlL1R5cGUxL0Jhc2VGb250L0hlbHZldGljYT4+IGVuZG9iagp4cmVmCjAgNgowMDAwMDAwMDAwIDY1NTM1IGYgCjAwMDAwMDAwMDkgMDAwMDAgbiAKMDAwMDAwMDA1MyAwMDAwMCBuIAowMDAwMDAwMTAzIDAwMDAwIG4gCjAwMDAwMDAyMTQgMDAwMDAgbiAKMDAwMDAwMDMxOCAwMDAwMCBuIAp0cmFpbGVyPDwvU2l6ZSA2L1Jvb3QgMSAwIFI+PgpzdGFydHhyZWYKMzgwCiUlRU9G"

    /// Only the chat providers: media on the other two formats would cost more and has its own tests.
    @Test(arguments: Live.available.filter { [.gemini, .mistral, .local].contains($0) })
    private func `images and documents are seen, in tool results too`(live: Live) async throws {
        let llm = try LLM(provider: #require(live.provider))
        let image = try LLM.Block.image(data: #require(Data(base64Encoded: Self.redSquare)), mediaType: "image/png")
        let pdf = try LLM.Block.document(data: #require(Data(base64Encoded: Self.marmalade)), mediaType: "application/pdf", title: "a.pdf")
        let call = LLM.OpenAICompatibleAPI.ToolCall(id: "abcdefghi", function: .init(name: "take_photo", arguments: "{}"))
        let response = try await llm.send(LLM.Request(
            model: live.model,
            messages: [
                .user([.text("Read this document, then take a photo."), pdf]),
                LLM.Message(role: .assistant, content: [.toolCall(call)]),
                .toolResults([LLM.ToolResult(id: call.id, content: [.text("The photo:"), image])]),
                .user("Reply with only the document's code word and the photo's colour."),
            ],
            tools: [LLM.OpenAICompatibleAPI.ToolDefinition(function: .init(
                name: "take_photo", description: "Take a photo.", parameters: .object(properties: [:], required: []),
            ))],
            maxOutputTokens: 3000,
        ))
        #expect(response.text?.lowercased().contains("marmalade") == true)
        #expect(response.text?.lowercased().contains("red") == true)
    }

    @Test(arguments: Live.available)
    private func `the catalog knows the model, and its facts let a request through`(live: Live) async throws {
        let llm = try LLM(provider: #require(live.provider))
        #expect(try await llm.models().contains { $0.id == live.model })
        let info = try await llm.modelInfo(for: live.model)
        #expect(info.id == live.model)
        print("[live] \(live) \(info)")
        let response = try await llm.send(LLM.Request(
            model: live.model, user: "Say hi.", effort: info.facts.efforts?.first, maxOutputTokens: 2000, facts: info.facts,
        ))
        #expect(response.text?.isEmpty == false)

        do {
            _ = try await llm.modelInfo(for: "no-such-model-1")
            Issue.record("It was found")
        } catch let error as LLM.APIError {
            #expect(error.kind == .notFound)
        }
    }

    @Test(arguments: Live.available)
    private func `an unknown model is reported in the provider's words`(live: Live) async throws {
        let llm = try LLM(provider: #require(live.provider))
        do {
            _ = try await llm.send(LLM.Request(model: "no-such-model-1", user: "Hi"))
            Issue.record("It answered")
        } catch let error as LLM.APIError {
            print("[live] \(live) \(error.kind) \(error.status ?? 0) \(error.message.prefix(120))")
            #expect(error.status != nil)
            #expect([.notFound, .invalidRequest].contains(error.kind))
        }
    }
}
