//
//  OpenRouterProviderTests.swift
//  LLMTests
//

import Foundation
@testable import LLM
import Testing

@Suite("The OpenRouter provider")
struct OpenRouterProviderTests {
    private let provider = LLM.Provider.openRouter(apiKey: "k")

    @Test func `it has a credential-free twin`() {
        #expect(provider.simpleProvider == .openRouter)
        #expect(LLM.SimpleProvider.openRouter.fullProvider(using: "k") == provider)
        #expect(!provider.isLocal && !provider.isOpenAI && !provider.isAnthropic && !provider.isMistral)
    }

    @Test func `the original API reaches it too`() {
        let api = LLM.OpenAICompatibleAPI.openRouter(apiKey: "k")
        #expect(api.baseURL.appending(path: api.chatEndpoint).absoluteString == "https://openrouter.ai/api/v1/chat/completions")
        #expect(api.authenticationMethod == .bearer(apiKey: "k"))
        #expect(provider.original.model(type: .flagship, inference: .direct) == .placeholder, "It has no tiers: callers name a model")
    }

    /// OpenRouter reports no limits, so a conservative default would never be raised.
    @Test func `it isn't throttled by a guess`() async {
        #expect(await provider.chatLimiter.maxTokens > 1_000_000)
        #expect(await LLM.Provider.mistral(apiKey: "k").chatLimiter.maxTokens == 40000)
    }

    /// Header names as Mistral sends them (observed 2026-12-19).
    @Test func `Mistral's limits are read from its own headers`() {
        let headers = [
            "x-ratelimit-limit-tokens-minute": "260000000", "x-ratelimit-remaining-tokens-minute": "259999868",
            "x-ratelimit-limit-req-minute": "60000", "x-ratelimit-remaining-req-minute": "59999",
        ]
        #expect(LLM.RateLimitInfo.parse(headerLookup: { headers[$0] }, provider: .mistral(apiKey: "k")) == LLM.RateLimitInfo(
            requestLimit: 60000, tokenLimit: 260_000_000, requestsRemaining: 59999, tokensRemaining: 259_999_868,
        ))
    }
}
