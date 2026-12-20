//
//  DecisionLiveTests.swift
//  LLMTests
//
//  The same questions to every decision API. PAID (a fraction of a cent), and off unless asked for:
//  LLM_LIVE_TESTS=1 LLM_LOCAL_PORT=8080 OPENAI_API_KEY=... OPENROUTER_API_KEY=... swift test --filter DecisionLive
//

import Foundation
import LLM
import Testing

private let environment = ProcessInfo.processInfo.environment

@Suite("Live decisions", .enabled(if: environment["LLM_LIVE_TESTS"] == "1"))
struct DecisionLiveTests {
    private var models: [(LLM.Provider, LLM.OpenAICompatibleAPI.ModelName)] {
        var models: [(LLM.Provider, LLM.OpenAICompatibleAPI.ModelName)] = []
        if let key = environment["OPENAI_API_KEY"] {
            models.append((.openAI(apiKey: key), "gpt-6-luna"))
        }
        if let key = environment["OPENROUTER_API_KEY"] {
            models += [(.openRouter(apiKey: key), "typesafe/jev-1.14"), (.openRouter(apiKey: key), "openai/gpt-6-luna-decisions")]
        }
        if let port = environment["LLM_LOCAL_PORT"].flatMap(Int.init) {
            models.append((.localhost(port: port), "qwen4-35b-a3b"))
        }
        return models
    }

    @Test func `every kind of question is answered`() async throws {
        let body = JSONValue.string("Help! My payouts have been failing for 3 days and I have staff to pay.")
        for (provider, model) in models {
            let llm = LLM(provider: provider)
            for state in [body, .object(["subject": .string("Payouts \"failing\""), "body": body])] {
                let response = try await llm.decide(.init(model: model, state: state, questions: [
                    .choice("team", "Which team should handle this ticket?", options: [
                        .init("technical", "Bugs, outages"), .init("billing", "Payments, payouts"), .init("sales"),
                    ]),
                    .predicate("urgent", "Does this ticket convey urgency?", whenTrue: "Work or pay is blocked", whenFalse: "It can wait"),
                    .score("anger", "How frustrated is the customer?", levels: ["Calm", "Annoyed", "Furious"]),
                ]))
                print("[live] \(model.rawValue) decided \(response.answers), \(response.usage), id \(response.requestID ?? "none")")
                #expect(try response.choice("team").key == "billing", "\(model.rawValue)")
                #expect(try response.probability("urgent") > 0.5, "\(model.rawValue)")
                #expect(try (0 ... 2).contains(response.score("anger").value), "\(model.rawValue)")
                #expect(response.usage.totalInputTokens > 0)
            }

            let error = await #expect(throws: LLM.APIError.self) {
                try await llm.decide(.init(model: "no-such-model", state: body, questions: [.predicate("q", "?")]))
            }
            print("[live] \(model.rawValue)'s server on an unknown model: \(error?.kind.rawValue ?? ""), \(error?.message ?? "")")
            #expect(error?.message.hasPrefix("{") == false)
        }
    }
}
