//
//  SurfaceProbes.swift
//  LLMTests
//
//  Reviewer probes for Decisions, Catalog and the new public surface (job leaf spI5vi).
//

import Foundation
@testable import LLM
import Testing

@Suite("Review probes: surface")
struct SurfaceProbes {
    private func decide(_ provider: LLM.Provider, _ reply: String, _ request: LLM.DecisionRequest) async throws -> LLM.DecisionResponse {
        let llm = LLM(provider: provider)
        await llm.use(FakeTransport(.init(body: reply)))
        return try await llm.decide(request)
    }

    private func info(_ format: CatalogFormat, _ json: String) throws -> LLM.ModelInfo {
        try #require(format.info(parsed(json)))
    }

    // MARK: - Decisions

    @Test func `P1 one odd answer fails the other valid answers`() async throws {
        let request = LLM.DecisionRequest(
            model: "m", state: .string("x"), questions: [.predicate("a", "A?"), .predicate("b", "B?")],
        )
        let reply = #"{"model":"m","answers":{"a":{"type":"noul","noul":0.9},"b":{"type":"noul","noul":"0.2"}}}"#
        let response = try await decide(.localhost(port: 1), reply, request)
        #expect(try response.probability("a") == 0.9)
        #expect(response.answers.map(\.id) == ["a", "b"])
        #expect(try response.answers[1].value == .unknown(parsed(#"{"type":"noul","noul":"0.2"}"#)))
        #expect(throws: LLM.AnswerError(id: "b", reason: .unreadable)) { try response.probability("b") }
        #expect(LLM.AnswerError(id: "b", reason: .unreadable).localizedDescription.contains("can't be read"))
    }

    @Test func `P2 a probability outside 0 to 1 is passed on as is`() async throws {
        let request = LLM.DecisionRequest(model: "m", state: .string("x"), questions: [.predicate("a", "A?"), .predicate("c", "C?")])
        let reply = #"{"model":"m","answers":{"a":{"type":"noul","noul":1.7},"c":{"type":"noul","noul":0.5}}}"#
        let response = try await decide(.localhost(port: 1), reply, request)
        #expect(throws: LLM.AnswerError(id: "a", reason: .unreadable)) { try response.probability("a") }
        // Both ends of the range are valid.
        for edge in ["0", "1", "0.5"] {
            let ok = try await decide(.localhost(port: 1), #"{"answers":{"a":{"type":"noul","noul":\#(edge)}}}"#, request)
            _ = try ok.probability("a")
        }
        let negative = try await decide(.localhost(port: 1), #"{"answers":{"a":{"type":"noul","noul":0.4},"b":{"type":"noul","noul":-0.1}}}"#, .init(model: "m", state: .string("x"), questions: [.predicate("a", "A?"), .predicate("b", "B?")]))
        #expect(throws: LLM.AnswerError.self) { try negative.probability("b") }
        #expect(try negative.probability("a") == 0.4)
    }

    @Test func `P3 a null answer reads as unknown, not as no`() async throws {
        let request = LLM.DecisionRequest(
            model: "m", state: .string("x"), questions: [.predicate("a", "A?"), .predicate("b", "B?")],
        )
        let reply = #"{"model":"m","answers":{"a":null,"b":{"type":"noul","noul":0.4}}}"#
        let response = try await decide(.localhost(port: 1), reply, request)
        #expect(throws: LLM.AnswerError.self) { try response.probability("a") }
        #expect(try response.probability("b") == 0.4)
    }

    @Test(arguments: [LLM.Provider.localhost(port: 1), .openAI(apiKey: "k")])
    func `P4 awkward ids and keys survive the writer in order`(provider: LLM.Provider) throws {
        let ids = ["a.b", "q\"uote", "back\\slash", "é", "e\u{301}x", "😀", "new\nline", "slash/x", "<&>", "\u{2028}", "z", "a"]
        let questions = ids.map { LLM.Question.choice($0, "I\"\\\n", options: [.init("z\"", "d"), .init("a.b"), .init("é")]) }
        let request = LLM.DecisionRequest(model: "m/x y", state: .object(["b": .integer(1), "a": .string("é/")]), questions: questions)
        let coder: any DecisionCoder.Type = provider == .openAI(apiKey: "k") ? OpenAIDecisionCoder.self : SystemOneCoder.self
        let data: Data
        do { data = try coder.body(for: request) } catch { Issue.record("\(error)"); return }
        // Byte search, since Swift's String search treats NFC and NFD as equal.
        let plain = JSONEncoder()
        plain.outputFormatting = .withoutEscapingSlashes
        var cursor = data.startIndex
        for id in ids {
            let encoded = try plain.encode(id)
            guard let found = data.range(of: encoded, in: cursor ..< data.endIndex) else {
                Issue.record("\(id) out of order or missing"); return
            }
            cursor = found.upperBound
        }
        _ = try JSONDecoder().decode(JSONValue.self, from: data)
    }

    @Test func `P5 NFC and NFD ids are two questions to the server but one to Swift`() throws {
        let request = LLM.DecisionRequest(
            model: "m", state: .string("x"), questions: [.predicate("\u{e9}", "A?"), .predicate("e\u{301}", "B?")],
        )
        // Refused locally, which is safe: the reply's lookup would conflate them.
        #expect(throws: LLM.APIError.self) { try request.checkNames() }
    }

    @Test func `P6 openai score answer with a dropped level keeps misaligned probabilities`() throws {
        let answer = try parsed(#"{"type":"score","name":"s","score":1.0,"probabilities":[{"value":0,"probability":0.5},{"value":"x","probability":0.2},{"value":2,"probability":0.3}]}"#)
        guard case let .score(score) = OpenAIDecisionCoder.value(of: answer) else { Issue.record("not a score"); return }
        // Levels 0 and 2 survive; they must not be presented as levels 0 and 1.
        #expect(score.probabilities.isEmpty || score.probabilities == [0.5, 0, 0.3], "\(score.probabilities)")
    }

    @Test func `P7 an answer with an unknown type but a question of another kind`() async throws {
        let request = LLM.DecisionRequest(model: "m", state: .string("x"), questions: [.predicate("a", "A?")])
        let reply = #"{"model":"m","answers":{"a":{"type":"choice","choice":"yes"}}}"#
        let response = try await decide(.localhost(port: 1), reply, request)
        #expect(throws: LLM.AnswerError.self) { try response.probability("a") }
    }

    // MARK: - Catalog

    @Test func `C1 an empty supported_parameters list is not a statement about tools`() throws {
        let info = try info(.openRouter, #"{"id":"a/b","supported_parameters":[]}"#)
        #expect(info.facts.tools == nil, "tools \(String(describing: info.facts.tools))")
    }

    @Test func `C2 a model name with space, question mark and hash stays in the path`() async throws {
        let llm = LLM(provider: .mistral(apiKey: "k"))
        let transport = FakeTransport(.init(body: #"{"id":"x"}"#))
        await llm.use(transport)
        _ = try? await llm.modelInfo(for: "a b?c#d%e")
        let url = try #require(transport.requests.first?.url)
        #expect(url.query == nil && url.fragment == nil, "\(url.absoluteString)")
    }

    @Test func `C3 odd entries in a list are skipped, not fatal`() async throws {
        let body = #"{"data":[null,5,"x",[1],{"id":7},{"id":"ok","capabilities":"x","max_context_length":"big"},{"id":"ok2","capabilities":{"effort":[1],"thinking":5}}]}"#
        let llm = LLM(provider: .anthropic(apiKey: "k"))
        await llm.use(FakeTransport(.init(body: body)))
        let models = try await llm.models()
        #expect(models.map(\.id.rawValue) == ["ok", "ok2"])
    }

    @Test func `C4 Anthropic page with has_more and no new ids ends`() async throws {
        let page = #"{"data":[{"id":"a"}],"has_more":true,"last_id":"a"}"#
        let llm = LLM(provider: .anthropic(apiKey: "k"))
        let transport = FakeTransport(.init(body: page), .init(body: page))
        await llm.use(transport)
        #expect(try await llm.models().count == 1)
        #expect(transport.requests.count == 2)
    }

    @Test func `C5 Anthropic with effort unsupported and thinking off allowed`() throws {
        let json = #"{"id":"x","capabilities":{"effort":{"supported":false},"thinking":{"types":{"disabled":{"supported":true}}}}}"#
        let facts = try info(.anthropic, json).facts
        // Effort unsupported: only none can be asked. Check we don't also deny what the provider would take.
        #expect(facts.efforts == [.off], "\(String(describing: facts.efforts))")
    }

    @Test func `C7 a request with an effort of none is refused when the list lacks none`() throws {
        var request = LLM.Request(model: "m", user: "x", facts: LLM.ModelFacts(efforts: [.low, .high]))
        request.effort = LLM.Effort.off
        #expect(throws: LLM.APIError.self) { try request.checkFacts() }
    }

    // MARK: - Public surface

    @Test func `S1 effort dot none at a call site means no effort`() {
        let request = LLM.Request(model: "m", user: "x", effort: .off)
        #expect(request.effort?.rawValue == "none", "effort: .off was lost")
    }

    @Test func `S2 facts with an effort of none in a request are checked`() throws {
        let facts = LLM.ModelFacts(efforts: [.low])
        let request = LLM.Request(model: "m", user: "x", effort: .off, facts: facts)
        // If .off became nil this passes silently instead of refusing.
        #expect(throws: LLM.APIError.self) { try request.checkFacts() }
    }

    // MARK: - Docs

    @Test func `D1 the guide says Mistral has no decisions, yet decide sends it a request`() async throws {
        let transport = FakeTransport(.init(body: #"{"answers":{"a":{"type":"noul","noul":0.5}}}"#))
        let llm = LLM(provider: .mistral(apiKey: "k"))
        await llm.use(transport)
        _ = try await llm.decide(.init(model: "m", state: .string("x"), questions: [.predicate("a", "A?")]))
        #expect(transport.requests.count == 1)
        let guide = URL(filePath: #filePath).deletingLastPathComponent().deletingLastPathComponent().deletingLastPathComponent()
            .deletingLastPathComponent().appending(path: "Sources/LLM/Documentation.docc/MakingDecisions.md")
        let text = try String(contentsOf: guide, encoding: .utf8)
        #expect(!text.contains("| `.anthropic`, `.mistral` | None |"), "The table says Mistral has no API, but a request is sent")
    }

    @Test func `T1 ToolChoice none written in full is kept, and a bare one is nil`() {
        let full = LLM.Request(model: "m", user: "x", toolChoice: LLM.OpenAICompatibleAPI.ToolChoice.none)
        #expect(full.toolChoice != nil)
        let bare = LLM.Request(model: "m", user: "x", toolChoice: .none)
        #expect(bare.toolChoice == nil, "documented trap")
    }
}
