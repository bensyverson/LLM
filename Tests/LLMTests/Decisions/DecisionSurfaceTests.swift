//
//  DecisionSurfaceTests.swift
//  LLMTests
//
//  Uses decisions as another package would: no @testable import, so a missing `public` fails to build.
//

import Foundation
import LLM
import Testing

@Suite("The public surface of decisions")
struct DecisionSurfaceTests {
    @Test func `requests and replies can be built, read and stored`() throws {
        let request = LLM.DecisionRequest(model: "typesafe/jev-1.14", state: .string("Help!"), questions: [
            .choice("team", "Which team?", options: [.init("billing", "Payments"), .init("technical")]),
            .predicate("urgent", "Urgent?", whenTrue: "Yes", whenFalse: "No"),
            LLM.Question(id: "anger", kind: .score(instructions: "How angry?", levels: ["Calm", "Furious"])),
        ])
        #expect(try JSONDecoder().decode(LLM.DecisionRequest.self, from: JSONEncoder().encode(request)) == request)

        let response = LLM.DecisionResponse(answers: [
            .init(id: "team", value: .choice(.init(key: "billing", probabilities: ["billing": 1], confidence: 1))),
            .init(id: "urgent", value: .probability(0.9)),
            .init(id: "anger", value: .score(.init(value: 0.4, probabilities: [0.6, 0.4], confidence: 0.5))),
            .init(id: "other", value: .refusal),
        ], model: "m", usage: LLM.Usage(inputTokens: 1), requestID: "r")
        #expect(try response.choice("team").key == "billing")
        #expect(try response.probability("urgent") >= 0.8)
        #expect(try response.score("anger").value == 0.4)
        #expect(throws: LLM.AnswerError.self) { try response.score("other") }
        #expect(try JSONDecoder().decode(LLM.DecisionResponse.self, from: JSONEncoder().encode(response)) == response)
    }

    /// Compiles the shape a caller writes; nothing is sent.
    private func callSite(_ llm: LLM) async throws -> Bool {
        let decision = try await llm.decide(.init(model: "m", state: .string("s"), questions: [.predicate("q", "?")]))
        return try decision.probability("q") >= 0.8
    }
}
