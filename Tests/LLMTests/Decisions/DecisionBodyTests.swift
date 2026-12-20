//
//  DecisionBodyTests.swift
//  LLMTests
//
//  The exact bytes `decide` posts. Order matters: reversing the options can change the answer.
//

import Foundation
@testable import LLM
import Testing

@Suite("Decision request bodies")
struct DecisionBodyTests {
    private let request = LLM.DecisionRequest(
        model: "m", state: .object(["subject": .string("Payouts"), "body": .string("Help!")]), questions: [
            .choice("team", "Which team?", options: [.init("technical", "Bugs"), .init("billing", "Payments"), .init("a/b")]),
            .predicate("urgent", "Is it urgent?"),
            .score("anger", "How angry?", levels: ["Calm", "Annoyed", "Furious"]),
        ],
    )

    private func systemOne(_ request: LLM.DecisionRequest) throws -> String {
        try String(decoding: SystemOneCoder.body(for: request), as: UTF8.self)
    }

    private func openAI(_ request: LLM.DecisionRequest) throws -> String {
        try String(decoding: OpenAIDecisionCoder.body(for: request), as: UTF8.self)
    }

    private func asking(_ question: LLM.Question, about state: JSONValue = .string("s")) -> LLM.DecisionRequest {
        LLM.DecisionRequest(model: "m", state: state, questions: [question])
    }

    // MARK: - System One

    @Test func `System One keeps questions, options and levels in order`() throws {
        #expect(try systemOne(request) == #"{"state":{"body":"Help!","subject":"Payouts"},"model":"m","questions":{"#
            + #""team":{"type":"choice","instructions":"Which team?","criteria":{"technical":"Bugs","billing":"Payments","a/b":null}},"#
            + #""urgent":{"type":"noul","instructions":"Is it urgent?"},"#
            + #""anger":{"type":"score","instructions":"How angry?","criteria":["Calm","Annoyed","Furious"]}}}"#)
    }

    @Test func `System One has members for what yes and no mean`() throws {
        let both = try systemOne(asking(.predicate("q", "Urgent?", whenTrue: "Work is blocked", whenFalse: "It can wait")))
        #expect(both.contains(#""criteria":{"true":"Work is blocked","false":"It can wait"}"#))
        let one = try systemOne(asking(.predicate("q", "Urgent?", whenTrue: "Work is blocked")))
        #expect(one.contains(#""criteria":{"true":"Work is blocked"}"#))
    }

    @Test func `System One takes any JSON as the state`() throws {
        #expect(try systemOne(asking(.predicate("q", "?"), about: .array([.string("a"), .integer(1)]))).hasPrefix(#"{"state":["a",1],"#))
    }

    @Test func `text is escaped`() throws {
        let body = try systemOne(asking(.choice("q\"1\"", "Line\nbreak", options: [.init("é\\")]), about: .string("“🙂”\u{1}")))
        let json = try parsed(body)
        #expect(json["state"] == .string("“🙂”\u{1}"))
        #expect(json["questions"]?["q\"1\""]?["instructions"] == .string("Line\nbreak"))
        #expect(json["questions"]?["q\"1\""]?["criteria"]?["é\\"] == .null)
    }

    // MARK: - OpenAI

    @Test func `OpenAI gets arrays, in order`() throws {
        #expect(try openAI(request) == #"{"model":"m","input":[{"type":"message","role":"user","content":["#
            + #"{"type":"input_json","data":{"body":"Help!","subject":"Payouts"}}]}],"questions":["#
            + #"{"type":"choice","name":"team","instructions":"Which team?","choices":["#
            + #"{"value":"technical","description":"Bugs"},{"value":"billing","description":"Payments"},{"value":"a/b"}]},"#
            + #"{"type":"predicate","name":"urgent","instructions":"Is it urgent?"},"#
            + #"{"type":"score","name":"anger","instructions":"How angry?","#
            + #""levels":[{"label":"Calm"},{"label":"Annoyed"},{"label":"Furious"}]}]}"#)
    }

    /// The spelling is the one Goodall found to give the same answers as System One's members.
    @Test(arguments: [
        ("Blocked", "Can wait", "Urgent?\n\nTrue: Blocked\nFalse: Can wait"),
        ("Blocked", nil, "Urgent?\n\nTrue: Blocked"),
        (nil, "Can wait", "Urgent?\n\nFalse: Can wait"),
        (nil, nil, "Urgent?"),
    ] as [(String?, String?, String)])
    func `OpenAI gets what yes and no mean in the instructions`(yes: String?, no: String?, expected: String) throws {
        let body = try parsed(openAI(asking(.predicate("q", "Urgent?", whenTrue: yes, whenFalse: no))))
        #expect(body["questions"]?.arrayValue?.first?["instructions"] == .string(expected))
    }

    @Test func `OpenAI takes text, an object or a list of objects`() throws {
        let question = LLM.Question.predicate("q", "?")
        #expect(try parsed(openAI(asking(question)))["input"] == .string("s"))
        let list = JSONValue.array([.object(["a": .integer(1)])])
        let input = try parsed(openAI(asking(question, about: list)))["input"]
        #expect(input?.arrayValue?.first?["content"]?.arrayValue?.first?["data"] == list)
        #expect(throws: Never.self) { try openAI(asking(question, about: .array([]))) }
    }

    @Test(arguments: [.null, .bool(true), .integer(1), .array([.string("a")]), .array([.object([:]), .array([])])] as [JSONValue])
    func `OpenAI can't take any other state`(state: JSONValue) throws {
        let error = #expect(throws: LLM.APIError.self) { try openAI(asking(.predicate("q", "?"), about: state)) }
        #expect(error?.kind == .unsupported)
    }
}
