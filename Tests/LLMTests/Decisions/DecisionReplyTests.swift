//
//  DecisionReplyTests.swift
//  LLMTests
//
//  Recorded and hand-written decision replies.
//

import Foundation
@testable import LLM
import Testing

@Suite("Decision replies")
struct DecisionReplyTests {
    private let questions: [LLM.Question] = [
        .choice("team", "?", options: [.init("technical"), .init("billing"), .init("sales")]),
        .predicate("urgent", "?"),
        .score("anger", "?", levels: ["Calm", "Annoyed", "Furious"]),
    ]
    private let reply = HTTPReply(status: 200, headers: ["x-request-id": "r"])

    private func read(_ isOpenAI: Bool, _ body: String) throws -> LLM.DecisionResponse {
        let coder: any DecisionCoder.Type = isOpenAI ? OpenAIDecisionCoder.self : SystemOneCoder.self
        return try coder.response(
            from: Data(body.utf8), to: LLM.DecisionRequest(model: "m", state: .null, questions: questions), reply: reply,
        )
    }

    private func systemOne(_ answers: String) throws -> LLM.DecisionResponse {
        try read(false, #"{"model":"m","answers":{\#(answers)}}"#)
    }

    // MARK: - Recordings

    @Test(arguments: [
        ("decisions_gpt-6-luna.json", true, "gpt-6-luna", 0.99, 1.12, 410),
        ("decisions_openai_gpt-6-luna-decisions.json", false, "openai/gpt-6-luna-decisions-20261006", 0.99, 1.12, 410),
        ("decisions_typesafe_jev-1.14.json", false, "typesafe/jev-1.14-20261014", 0.96, 1.19, 410),
        ("decisions_qwen4-35b-a3b.json", false, "local/qwen4-35b-a3b", 0.9995, 1.1846, 482),
    ])
    func `every provider's answers read alike`(
        file: String, isOpenAI: Bool, model: String, urgent: Double, anger: Double, tokens: Int,
    ) throws {
        let response = try read(isOpenAI, recording(file))
        #expect(response.model == model)
        #expect(response.requestID == "r")
        #expect(response.usage.totalInputTokens == tokens)
        #expect(response.answers.map(\.id) == ["team", "urgent", "anger"])

        let team = try response.choice("team")
        #expect(team.key == "billing")
        #expect(Set(team.probabilities.keys) == ["technical", "billing", "sales"])
        #expect(try #require(team.probabilities["billing"]) > 0.9)
        #expect(try #require(team.confidence) > 0.9)
        #expect(try abs(response.probability("urgent") - urgent) < 0.001)
        let score = try response.score("anger")
        #expect(abs(score.value - anger) < 0.001)
        #expect(score.probabilities.count == 3)
        #expect(score.probabilities[1] > 0.8)
        #expect(score.confidence != nil)
    }

    // MARK: - Tolerance

    @Test func `answers come back in the order of the questions`() throws {
        let response = try systemOne(#""urgent":{"type":"noul","noul":1},"team":{"type":"choice","choice":"sales"}"#)
        #expect(response.answers.map(\.id) == ["team", "urgent"])
        #expect(try response.choice("team") == LLM.Answer.Choice(key: "sales"))
        #expect(try response.probability("urgent") == 1)
    }

    @Test func `level probabilities with a gap are left out`() throws {
        let response = try systemOne(#""anger":{"type":"score","score":2,"probabilities":{"0":0.1,"2":0.9}}"#)
        #expect(try response.score("anger") == LLM.Answer.Score(value: 2))
    }

    @Test func `a level given twice doesn't crash`() throws {
        let response = try systemOne(#""anger":{"type":"score","score":1,"probabilities":{"0":0.5,"1":0.5,"01":0.5}}"#)
        #expect(try response.score("anger").value == 1)
    }

    @Test func `an answer of an unknown kind is kept`() throws {
        let response = try systemOne(#""team":{"type":"box","box":[1]}"#)
        #expect(try response.answers == [.init(id: "team", value: .unknown(parsed(#"{"type":"box","box":[1]}"#)))])
    }

    @Test(arguments: [
        (false, #"{"answers":{"urgent":{"type":"noul"}}}"#),
        (false, #"{"answers":{"team":{"type":"choice"}}}"#),
        (false, #"{"answers":{"anger":{"type":"score","score":null}}}"#),
        (false, #"{"answers":{}}"#),
        (false, "{}"),
        (false, "<html>"),
        (true, #"{"answers":[{"type":"predicate","name":"urgent"}]}"#),
        (true, #"{"answers":[]}"#),
        (true, "<html>"),
    ])
    func `a missing value is an error, not a zero`(isOpenAI: Bool, body: String) throws {
        let error = #expect(throws: LLM.APIError.self) { try read(isOpenAI, body) }
        #expect(error?.kind == .malformedResponse)
        #expect(error?.body == body)
    }

    @Test func `an error inside a successful reply is thrown`() throws {
        // What older versions of LM Studio answer.
        let error = #expect(throws: LLM.APIError.self) {
            try read(false, #"{"error":"Unexpected endpoint or method. (POST /v1/systemone)"}"#)
        }
        #expect(error?.message == "Unexpected endpoint or method. (POST /v1/systemone)")
    }

    // MARK: - Refusals and wrong questions

    /// Documented by OpenAI, and never drawn in a live call.
    @Test func `a refusal is an answer, and reading it as a value throws`() throws {
        let response = try read(true, """
        {"model":"m","answers":[{"type":"refusal","name":"team"},{"type":"predicate","name":"urgent","probability":0}]}
        """)
        #expect(response.answers.first == .init(id: "team", value: .refusal))
        #expect(try response.probability("urgent") == 0)
        let error = #expect(throws: LLM.AnswerError.self) { try response.choice("team") }
        #expect(error?.reason == .refused)
        #expect(error?.id == "team")
        #expect(error?.localizedDescription.contains("team") == true)
    }

    @Test func `asking for the wrong answer throws`() throws {
        let response = try systemOne(#""urgent":{"type":"noul","noul":1}"#)
        #expect(throws: LLM.AnswerError(id: "urgent", reason: .differentKind)) { try response.score("urgent") }
        #expect(throws: LLM.AnswerError(id: "nope", reason: .missing)) { try response.probability("nope") }
    }
}
