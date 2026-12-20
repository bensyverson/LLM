//
//  DecideTests.swift
//  LLMTests
//
//  `decide` itself: which API it uses, what it refuses to send, and how it fails.
//

import Foundation
@testable import LLM
import Testing

@Suite("decide")
struct DecideTests {
    private let request = LLM.DecisionRequest(model: "m", state: .string("Help!"), questions: [.predicate("urgent", "Urgent?")])
    private let systemOne = #"{"model":"m","answers":{"urgent":{"type":"noul","noul":0.9}},"usage":{"input_tokens":7},"id":"gen-1"}"#
    private let openAI = #"{"model":"m","answers":[{"type":"predicate","name":"urgent","probability":0.9}],"usage":{"input_tokens":7}}"#

    private func decide(
        _ provider: LLM.Provider, _ transport: FakeTransport, _ request: LLM.DecisionRequest? = nil,
    ) async throws -> LLM.DecisionResponse {
        let llm = LLM(provider: provider)
        await llm.use(transport)
        return try await llm.decide(request ?? self.request)
    }

    private func failure(
        _ provider: LLM.Provider, _ transport: FakeTransport, _ request: LLM.DecisionRequest? = nil,
    ) async -> LLM.APIError? {
        await #expect(throws: LLM.APIError.self) { try await decide(provider, transport, request) }
    }

    // MARK: - Choosing an API

    @Test(arguments: [
        (LLM.Provider.openAI(apiKey: "k"), "https://api.openai.com/v1/decisions"),
        (.openRouter(apiKey: "k"), "https://openrouter.ai/api/v1/systemone"),
        (.mistral(apiKey: "k"), "https://api.mistral.ai/v1/systemone"),
        (.lmStudio, "http://localhost:1234/v1/systemone"),
        (.localhost(port: 8080), "http://localhost:8080/v1/systemone"),
        (.other(URL(string: "https://api.typesafe.ai/")!, apiKey: "k"), "https://api.typesafe.ai/v1/systemone"),
    ])
    func `each provider gets its own API`(provider: LLM.Provider, url: String) async throws {
        let transport = FakeTransport(.init(body: url.hasSuffix("decisions") ? openAI : systemOne))
        let response = try await decide(provider, transport)
        #expect(try response.probability("urgent") == 0.9)
        #expect(response.usage.inputTokens == 7)
        #expect(transport.requests.first?.url?.absoluteString == url)
        #expect(transport.requests.first?.httpMethod == "POST")
        #expect(transport.requests.first?.value(forHTTPHeaderField: "Authorization") == (provider.isLocal ? nil : "Bearer k"))
    }

    @Test func `the id in the body is used when no header has one`() async throws {
        #expect(try await decide(.lmStudio, FakeTransport(.init(body: systemOne))).requestID == "gen-1")
        let headers = ["x-typesafe-request-id": "req_1"]
        #expect(try await decide(.lmStudio, FakeTransport(.init(headers: headers, body: systemOne))).requestID == "req_1")
    }

    @Test func `Anthropic has no such API`() async {
        let transport = FakeTransport()
        #expect(await failure(.anthropic(apiKey: "k"), transport)?.kind == .unsupported)
        #expect(transport.requests.isEmpty)
    }

    // MARK: - Requests that would lose something

    @Test(arguments: [
        ([], "question"),
        ([.predicate("a", "?"), .score("a", "?", levels: ["x", "y"])], "a"),
        ([.choice("c", "?", options: [.init("twice"), .init("twice", "again")])], "twice"),
    ] as [([LLM.Question], String)])
    func `duplicates and empty requests aren't sent`(questions: [LLM.Question], named: String) async {
        for provider in [LLM.Provider.lmStudio, .openAI(apiKey: "k")] {
            let transport = FakeTransport()
            let error = await failure(provider, transport, LLM.DecisionRequest(model: "m", state: .null, questions: questions))
            #expect(error?.kind == .invalidRequest)
            #expect(error?.message.contains(named) == true)
            #expect(transport.requests.isEmpty)
        }
    }

    // MARK: - Failures

    @Test(arguments: [
        // Observed on the local server, then TypeSafe's two others as Goodall recorded them, then Mistral's.
        (422, #"{"detail":[{"loc":["body","questions","a","type"],"msg":"type must be noul","type":"value_error"}]}"#,
         LLM.APIError.Kind.invalidRequest, "body.questions.a.type: type must be noul"),
        (422, #"{"detail":[{"loc":["q",0],"msg":"one"},{"msg":"two"}]}"#, .invalidRequest, "q.0: one; two"),
        (400, #"{"detail":{"error_type":"api_usage_error","message":"Unknown model: x"}}"#, .invalidRequest, "Unknown model: x"),
        (400, #"{"detail":"Too long"}"#, .invalidRequest, "Too long"),
        (404, #"{"message":"no Route matched with those values","request_id":"1"}"#, .notFound, "no Route matched with those values"),
        (400, #"{"error":{"message":"Bad state","code":400}}"#, .invalidRequest, "Bad state"),
        (413, #"{"error":"text must not exceed 64 KiB"}"#, .invalidRequest, "text must not exceed 64 KiB"),
        (400, #"{"detail":[]}"#, .invalidRequest, #"{"detail":[]}"#),
    ])
    func `a failure keeps the server's own words`(status: Int, body: String, kind: LLM.APIError.Kind, message: String) async {
        let error = await failure(.lmStudio, FakeTransport(.init(status: status, body: body)))
        #expect(error?.kind == kind)
        #expect(error?.message == message)
        #expect(error?.status == status)
        #expect(error?.body == body)
    }

    @Test func `a network failure is an APIError`() async {
        #expect(await failure(.lmStudio, FakeTransport())?.kind == .transport)
    }
}
