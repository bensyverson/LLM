//
//  SourceProbes.swift
//  LLMTests
//
//  Reasoning and other provider data go back only to the server they came from.
//

import Foundation
@testable import LLM
import Testing

@Suite("Where provider data goes back to")
struct SourceProbes {
    private static let providers: [(LLM.Provider, String)] = [
        (.openAI(apiKey: "k"), "api.openai.com"),
        (.anthropic(apiKey: "k"), "api.anthropic.com"),
        (.anthropic(apiKey: "k", baseURL: URL(string: "https://me:pw@Gateway.Example:8443/Team/anthropic/?token=s#x")), "gateway.example:8443/Team/anthropic"),
        (.mistral(apiKey: "k"), "api.mistral.ai"),
        (.openRouter(apiKey: "k"), "openrouter.ai/api"),
        (.lmStudio, "localhost:1234"),
        (.localhost(port: 1234), "localhost:1234"),
        (.other(URL(string: "https://openrouter.ai/api")!, apiKey: nil), "openrouter.ai/api"),
    ]

    private func opaque(_ source: String?, wire: LLM.Wire, _ text: String) -> LLM.Opaque {
        LLM.Opaque(wire: wire, json: .object(["type": .string("x"), "data": .string(text)]), source: source)
    }

    @Test(arguments: providers)
    func `a source is the server's address without its secrets`(provider: LLM.Provider, expected: String) async {
        #expect(provider.source == expected)
        let baseURL = await LLM(provider: provider).providerApi.baseURL
        #expect(baseURL.host()?.lowercased() == expected.split(whereSeparator: { ":/".contains($0) }).first.map(String.init))
        #expect(baseURL.port == nil || expected.contains(":\(baseURL.port ?? 0)"))
    }

    /// Whole and streamed, in every format.
    @Test(arguments: [
        (LLM.Provider.anthropic(apiKey: "k"), "messages_claude-opus-5-5_turn1_stream.txt", "api.anthropic.com"),
        (.openAI(apiKey: "k"), "responses_gpt-5.5_turn1_stream.txt", "api.openai.com"),
        (.openRouter(apiKey: "k"), "chat_anthropic_claude-sonnet-5.5_turn1_stream.txt", "openrouter.ai/api"),
    ])
    func `a reply says where it came from, and returns only there`(provider: LLM.Provider, name: String, source: String) async throws {
        let transport = try FakeTransport(.init(body: recording(name)), .init(body: recording(name)))
        let llm = LLM(provider: provider)
        await llm.use(transport)
        let response = try await llm.send(LLM.Request(model: "m", user: "Hi"))
        let replays = response.message.content.compactMap { block in
            if case let .reasoning(_, replay) = block {
                replay
            } else {
                nil
            }
        }
        #expect(!replays.isEmpty)
        #expect(replays.allSatisfy { $0.source == source })

        let next = LLM.Request(model: "m", messages: [.user("Hi"), response.message, .user("More")], wire: replays.first?.wire)
        _ = try await llm.send(next)
        let first = try #require(replays.first)
        let secret = try #require(longestText(in: first.json))
        let posted = try #require(transport.bodies().last)
        #expect(posted.holds(secret))
        #expect(try body(next, provider).holds(secret))
        #expect(try !body(next, .other(#require(URL(string: "https://elsewhere.example")), apiKey: nil)).holds(secret))

        // Stored before the library noted sources.
        var unknown = next
        unknown.messages[1].content = response.message.content.map { block in
            guard case let .reasoning(text, .some(replay)) = block else { return block }
            return .reasoning(text: text, replay: LLM.Opaque(wire: replay.wire, json: replay.json))
        }
        #expect(try body(unknown, .other(#require(URL(string: "https://elsewhere.example")), apiKey: nil)).holds(secret))
    }

    @Test func `a reply that isn't streamed is marked too`() async throws {
        let transport = FakeTransport(.init(
            body: #"{"model":"m","choices":[{"message":{"content":[{"type":"hologram"}]},"finish_reason":"stop"}]}"#,
        ))
        let llm = LLM(provider: .openAI(apiKey: "k"))
        await llm.use(transport)
        var request = LLM.Request(model: "gpt-audio-1.5", user: "Hi")
        request.audio = LLM.AudioOutput(voice: "alloy", format: .wav)
        let response = try await llm.send(request)
        guard case let .opaque(opaque) = response.message.content.first else { Issue.record("Nothing kept"); return }
        #expect(opaque.source == "api.openai.com")
    }

    @Test(arguments: [LLM.Wire.messages, .responses, .chatCompletions])
    func `foreign data is left out, in tool results too`(wire: LLM.Wire) throws {
        let blocks = ["here": "localhost:80", "there": "localhost:81", "unknown": nil].map { text, source in
            LLM.Block.opaque(opaque(source, wire: wire, text))
        }
        let nested = LLM.Message.toolResults([LLM.ToolResult(id: "1", content: [.text("kept")] + blocks)])
        let request = LLM.Request(model: "m", messages: [LLM.Message(role: .assistant, content: blocks), nested], wire: wire)
        let sent = try body(request, .localhost(port: 80))
        let turns = try #require((sent["messages"] ?? sent["input"])?.arrayValue)
        #expect(sent.holds("here") && sent.holds("unknown") && sent.holds("kept"))
        #expect(!sent.holds("there"))
        // Responses takes no provider data inside a tool's output, whoever made it.
        #expect(turns.last?.holds("here") == (wire != .responses))
    }

    @Test func `old JSON has no source, and a new one is stored`() throws {
        let old = try JSONDecoder().decode(LLM.Opaque.self, from: Data(#"{"wire":"messages","json":{}}"#.utf8))
        #expect(old.source == nil)
        let new = opaque("api.openai.com", wire: .responses, "x")
        #expect(try JSONDecoder().decode(LLM.Opaque.self, from: JSONEncoder().encode(new)) == new)
    }

    private func body(_ request: LLM.Request, _ provider: LLM.Provider) throws -> JSONValue {
        try JSONDecoder().decode(JSONValue.self, from: LLM.body(for: request, provider: provider))
    }

    private func longestText(in json: JSONValue) -> String? {
        json.texts.max { $0.count < $1.count }
    }
}

private extension JSONValue {
    var texts: [String] {
        switch self {
        case let .string(text): [text]
        case let .array(elements): elements.flatMap(\.texts)
        case let .object(members): members.values.flatMap(\.texts)
        default: []
        }
    }

    func holds(_ text: String) -> Bool {
        texts.contains(text)
    }
}
