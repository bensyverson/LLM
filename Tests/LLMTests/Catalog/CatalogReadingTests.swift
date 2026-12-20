//
//  CatalogReadingTests.swift
//  LLMTests
//
//  What each provider's recorded model list says, as facts. `nil` means the list doesn't say.
//

import Foundation
@testable import LLM
import Testing

@Suite("Reading catalogs")
struct CatalogReadingTests {
    private func models(_ provider: LLM.Provider, _ fixture: String) async throws -> [String: LLM.ModelInfo] {
        let llm = LLM(provider: provider)
        try await llm.use(FakeTransport(.init(body: recording(fixture))))
        let models = try await llm.models()
        return Dictionary(uniqueKeysWithValues: models.map { ($0.id.rawValue, $0) })
    }

    @Test func `Anthropic's list gives efforts, limits and inputs`() async throws {
        let models = try await models(.anthropic(apiKey: "k"), "catalog_anthropic.json")
        #expect(models.count == 5)
        #expect(models["claude-opus-5-5"] == LLM.ModelInfo(
            id: "claude-opus-5-5", displayName: "Claude Opus 5.5",
            facts: LLM.ModelFacts(
                efforts: [.low, .medium, .high, .xhigh, .max], imageInput: true, pdfInput: true,
                contextWindow: 1_000_000, maxOutputTokens: 128_000,
            ),
            isDeprecated: false,
        ))
        #expect(models["claude-haiku-5-5"]?.facts.efforts == [.none, .low, .medium, .high, .xhigh, .max], "Its thinking can be disabled")
        #expect(models["claude-sonnet-4-6"]?.facts.efforts == [.none, .low, .medium, .high, .max])
        #expect(models["claude-haiku-4-5-20251001"]?.facts.efforts == [.none], "It refuses every effort but can be told not to think")
        #expect(models["claude-opus-4-5-20251101"]?.isDeprecated == true)
    }

    @Test func `Mistral's list gives efforts, inputs and tools`() async throws {
        let models = try await models(.mistral(apiKey: "k"), "catalog_mistral.json")
        #expect(models["mistral-5-flash"] == LLM.ModelInfo(
            id: "mistral-5-flash", displayName: "mistral-5-flash",
            facts: LLM.ModelFacts(
                efforts: [.low, .high, .max], imageInput: true, tools: true, contextWindow: 1_048_576,
            ),
            isDeprecated: false,
        ))
        #expect(models["mistral-small-2603"]?.facts.efforts == [.none, .high])
        #expect(models["mistral-large-2512"]?.facts.efforts == [], "It refuses even none")
        #expect(models["codestral-2508"]?.facts.imageInput == false)
        #expect(models["codestral-2508"]?.facts.pdfInput == nil, "It reads PDFs, though the list doesn't say so")
        #expect(models["voxtral-small-2507"]?.facts.audioInput == true)
        #expect(models["mistral-large-2512"]?.facts.audioInput == nil, "It hears audio, though the list denies it")

        let clip = LLM.Message.user([.audio(data: Data([1]), format: .wav)])
        let request = LLM.Request(model: "mistral-5-flash", messages: [clip], facts: models["mistral-5-flash"]?.facts)
        #expect(try !LLM.body(for: request, provider: .mistral(apiKey: "k")).isEmpty)
        #expect(models["voxtral-mini-2602"]?.isDeprecated == true)
    }

    @Test func `OpenRouter's list gives efforts, inputs, tools and sampling`() async throws {
        let models = try await models(.openRouter(apiKey: "k"), "catalog_openrouter.json")
        #expect(models["google/gemini-4-argon"] == LLM.ModelInfo(
            id: "google/gemini-4-argon", displayName: "Google: Gemini 4 Argon",
            facts: LLM.ModelFacts(
                efforts: [.low, .medium, .high], imageInput: true, pdfInput: true, audioInput: true, audioOutput: false,
                tools: true, sampling: true, contextWindow: 1_048_576, maxOutputTokens: 943_718,
            ),
            isDeprecated: false,
        ))
        #expect(models["openai/gpt-6-luna"]?.facts.efforts == [.none, .low, .medium, .high, .xhigh, .max])
        #expect(models["openai/gpt-6-luna"]?.facts.sampling == false)
        #expect(models["mistralai/mistral-5-flash"]?.facts.sampling == nil, "It takes top_p but not temperature")
        #expect(models["mistralai/mistral-5-flash"]?.facts.pdfInput == nil, "OpenRouter reads PDFs for models that can't")
        #expect(models["anthropic/claude-haiku-4.5"]?.facts.efforts == nil, "It thinks, but the list doesn't name its efforts")
        #expect(models["anthropic/claude-sonnet-5.5"]?.facts.forcedToolChoice == nil, "The list offers it and the model refuses it")
        #expect(models["google/gemini-3.7-flash"]?.isDeprecated == true)

        let plain = try #require(models["mistralai/mistral-small-24b-instruct-2501"]).facts
        #expect(plain.efforts == [.none], "It never thinks")
        #expect(plain.imageInput == false)
        #expect(plain.tools == false)
        #expect(plain.forcedToolChoice == false)
    }

    @Test func `OpenAI's list gives names and shutdowns alone`() async throws {
        let models = try await models(.openAI(apiKey: "k"), "catalog_openai.json")
        #expect(models["gpt-6-luna"] == LLM.ModelInfo(id: "gpt-6-luna", isDeprecated: false))
        #expect(models["gpt-4o-2024-11-20"]?.isDeprecated == true)
    }

    @Test func `a local server's list gives efforts, inputs and context`() async throws {
        let models = try await models(.localhost(port: 8080), "catalog_local.json")
        #expect(models["qwen4-35b-a3b"] == LLM.ModelInfo(
            id: "qwen4-35b-a3b",
            facts: LLM.ModelFacts(
                // The list leaves out none, which the server accepts.
                efforts: [.none, .low, .high, .xhigh], imageInput: true, pdfInput: true, audioInput: false, contextWindow: 262_144,
            ),
        ))
    }

    @Test(arguments: [
        (#"{"id":"m","object":"model"}"#, LLM.ModelFacts()),
        (#"{"id":"m","max_model_len":4096}"#, LLM.ModelFacts(contextWindow: 4096)),
        (#"{"id":"m","vision":false}"#, LLM.ModelFacts(imageInput: false)),
        (#"{"id":"m","input_modalities":["text"]}"#, LLM.ModelFacts(imageInput: false, audioInput: false)),
        (#"{"id":"m","context_length":"big","reasoning":7,"input_modalities":{}}"#, LLM.ModelFacts()),
    ])
    func `other servers may say less, or something odd`(entry: String, facts: LLM.ModelFacts) async throws {
        let llm = LLM(provider: .lmStudio)
        await llm.use(FakeTransport(.init(body: #"{"data":["# + entry + "]}")))
        #expect(try await llm.models() == [LLM.ModelInfo(id: "m", facts: facts)])
    }

    @Test(arguments: [
        LLM.Provider.anthropic(apiKey: "k"), .mistral(apiKey: "k"), .openRouter(apiKey: "k"), .openAI(apiKey: "k"), .localhost(port: 1),
    ])
    func `a bare entry leaves everything unknown`(provider: LLM.Provider) async throws {
        let llm = LLM(provider: provider)
        await llm.use(FakeTransport(.init(body: #"{"data":[{"id":"m"},{"name":"no id"}]}"#)))
        #expect(try await llm.models() == [LLM.ModelInfo(id: "m")])
    }

    @Test func `an effort the library has never heard of is kept, after the ones it knows`() async throws {
        let llm = LLM(provider: .mistral(apiKey: "k"))
        await llm.use(FakeTransport(.init(body: #"{"data":[{"id":"m","reasoning_efforts":["ultra","max","low"]}]}"#)))
        #expect(try await llm.models().first?.facts.efforts == [.low, .max, LLM.Effort(rawValue: "ultra")])
    }
}
