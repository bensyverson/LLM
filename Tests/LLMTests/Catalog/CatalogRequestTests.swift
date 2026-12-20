//
//  CatalogRequestTests.swift
//  LLMTests
//
//  Which endpoints `models` and `modelInfo` ask, and how they fail.
//

import Foundation
@testable import LLM
import Testing
#if canImport(FoundationNetworking)
    import FoundationNetworking
#endif

@Suite("Asking for catalogs")
struct CatalogRequestTests {
    private func client(_ provider: LLM.Provider, _ transport: FakeTransport) async -> LLM {
        let llm = LLM(provider: provider, timeout: 7)
        await llm.use(transport)
        return llm
    }

    private func urls(_ transport: FakeTransport) -> [String] {
        transport.requests.compactMap { $0.url?.absoluteString }
    }

    private func failure(_ body: () async throws -> Void) async -> LLM.APIError? {
        do {
            try await body()
            return nil
        } catch {
            return error as? LLM.APIError
        }
    }

    @Test(arguments: [
        (LLM.Provider.anthropic(apiKey: "k"), "https://api.anthropic.com/v1/models?limit=1000"),
        (.openAI(apiKey: "k"), "https://api.openai.com/v1/models"),
        (.mistral(apiKey: "k"), "https://api.mistral.ai/v1/models"),
        (.openRouter(apiKey: "k"), "https://openrouter.ai/api/v1/models"),
        (.localhost(port: 8080), "http://localhost:8080/v1/models"),
    ])
    func `a list is one authenticated GET`(provider: LLM.Provider, url: String) async throws {
        let transport = FakeTransport(.init(body: #"{"data":[]}"#))
        #expect(try await client(provider, transport).models() == [])
        #expect(urls(transport) == [url])
        let request = try #require(transport.requests.first)
        #expect(request.httpMethod == "GET")
        #expect(request.httpBody == nil)
        #expect(request.timeoutInterval == 7)
        let key = request.value(forHTTPHeaderField: provider.isAnthropic ? "x-api-key" : "Authorization")
        #expect(key == (provider.isLocal ? nil : provider.isAnthropic ? "k" : "Bearer k"))
        #expect(request.value(forHTTPHeaderField: "anthropic-version") == (provider.isAnthropic ? "2023-06-01" : nil))
    }

    @Test(arguments: [
        (LLM.Provider.anthropic(apiKey: "k"), "claude-opus-5-5", "https://api.anthropic.com/v1/models/claude-opus-5-5"),
        (.openAI(apiKey: "k"), "ft:gpt-5.5:me::1", "https://api.openai.com/v1/models/ft:gpt-5.5:me::1"),
        (.mistral(apiKey: "k"), "mistral-5-flash", "https://api.mistral.ai/v1/models/mistral-5-flash"),
        // OpenRouter spells this one in the singular, and wraps the reply.
        (.openRouter(apiKey: "k"), "a/b:free", "https://openrouter.ai/api/v1/model/a/b:free"),
    ])
    func `one model is looked up by name`(provider: LLM.Provider, model: String, url: String) async throws {
        let entry = #"{"id":"\#(model)","context_length":5}"#
        let transport = FakeTransport(.init(body: url.contains("openrouter") ? #"{"data":\#(entry)}"# : entry))
        let info = try await client(provider, transport).modelInfo(for: .init(rawValue: model))
        #expect(info.id.rawValue == model)
        #expect(info.facts.contextWindow == (url.contains("openrouter") ? 5 : nil))
        #expect(urls(transport) == [url])
    }

    @Test func `a local server's model is found in its list`() async throws {
        let body = try recording("catalog_local.json")
        let transport = FakeTransport(.init(body: body), .init(body: body))
        let llm = await client(.localhost(port: 8080), transport)
        #expect(try await llm.modelInfo(for: "qwen4-35b-a3b").id == "qwen4-35b-a3b")

        let error = await failure { _ = try await llm.modelInfo(for: "qwen") }
        #expect(error?.kind == .notFound)
        #expect(error?.message == "The server has no model named qwen. It lists: local/qwen4-35b-a3b, qwen4-35b-a3b.")
        #expect(urls(transport).allSatisfy { $0 == "http://localhost:8080/v1/models" }, "Many servers can't look up one model")
    }

    @Test(arguments: [
        (LLM.Provider.anthropic(apiKey: "k"), #""has_more":true,"last_id":"a""#, "limit=1000&after_id=a"),
        (.openRouter(apiKey: "k"), #""links":{"next":"/api/v1/models?offset=1&limit=1"}"#, "offset=1&limit=1"),
    ])
    func `a list in pages is read to the end`(provider: LLM.Provider, next: String, query: String) async throws {
        let transport = FakeTransport(
            .init(body: #"{"data":[{"id":"a"}],"# + next + "}"),
            .init(body: #"{"data":[{"id":"b"}],"has_more":false,"last_id":"b","links":{"next":null}}"#),
        )
        #expect(try await client(provider, transport).models().map(\.id.rawValue) == ["a", "b"])
        #expect(transport.requests.last?.url?.query() == query)
        #expect(transport.requests.last?.url?.path() == transport.requests.first?.url?.path())
    }

    @Test(.timeLimit(.minutes(1))) func `a list whose pages repeat ends`() async throws {
        let page = FakeTransport.Canned(body: #"{"data":[{"id":"a"}],"has_more":true,"last_id":"a"}"#)
        let transport = FakeTransport(page, page, page, page)
        #expect(try await client(.anthropic(apiKey: "k"), transport).models().count == 1)
        #expect(transport.requests.count == 2)
    }

    // MARK: - Failures

    @Test func `a provider's refusal keeps its own words`() async {
        let transport = FakeTransport(.init(status: 404, body: #"{"error":{"message":"Model not found: x","code":404}}"#))
        let error = await failure { _ = try await client(.openRouter(apiKey: "k"), transport).modelInfo(for: "x") }
        #expect(error?.kind == .notFound)
        #expect(error?.message == "Model not found: x")
    }

    @Test(arguments: ["<html>", "{}", #"{"data":7}"#])
    func `a reply that isn't a list is malformed`(body: String) async {
        let error = await failure { _ = try await client(.lmStudio, FakeTransport(.init(body: body))).models() }
        #expect(error?.kind == .malformedResponse)
        #expect(error?.body == body)
    }

    @Test func `a reply that isn't a model is malformed`() async {
        let transport = FakeTransport(.init(body: #"{"object":"model"}"#))
        let error = await failure { _ = try await client(.openAI(apiKey: "k"), transport).modelInfo(for: "x") }
        #expect(error?.kind == .malformedResponse)
    }

    @Test func `network failures are APIErrors`() async {
        let error = await failure { _ = try await client(.lmStudio, FakeTransport()).models() }
        #expect(error?.kind == .transport)
    }
}
