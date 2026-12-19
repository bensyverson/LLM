//
//  PhaseTests.swift
//  LLMTests
//
//  OpenAI labels text as commentary or the final answer. The label has to reach
//  callers, and go back unchanged.
//

import Foundation
@testable import LLM
import Testing

@Suite("Text phases")
struct PhaseTests {
    private let ok = HTTPReply(status: 200, headers: [:])

    private func response(_ blocks: [LLM.Block]) -> LLM.Response {
        LLM.Response(message: LLM.Message(role: .assistant, content: blocks), stopReason: .endTurn, usage: LLM.Usage(), model: "m")
    }

    private func phases(_ blocks: [LLM.Block]) -> [LLM.Phase?] {
        blocks.compactMap { block -> LLM.Phase?? in
            if case let .text(_, phase) = block {
                .some(phase)
            } else {
                nil
            }
        }
    }

    @Test(arguments: [
        ("responses_gpt-6.3-astra_turn1.json", LLM.Phase.commentary), ("responses_gpt-6.3-astra_turn2.json", .finalAnswer),
    ])
    func `recorded replies keep their phase`(name: String, phase: LLM.Phase) throws {
        let response = try ResponsesCoder.response(from: Data(recording(name).utf8), reply: ok)
        #expect(phases(response.message.content) == [phase])
    }

    @Test(arguments: [
        ("responses_gpt-6.3-astra_turn1_stream.txt", LLM.Phase.commentary), ("responses_gpt-5.5_turn2_stream.txt", .finalAnswer),
    ])
    func `every streamed text delta carries its phase`(name: String, phase: LLM.Phase) throws {
        var stream = ResponsesStream(reply: ok)
        var seen: [LLM.Phase?] = []
        for line in try recording(name).split(separator: "\n") where line.hasPrefix("data: ") {
            for case let .text(_, phase) in try stream.receive(String(line.dropFirst(6))) {
                seen.append(phase)
            }
        }
        #expect(seen.count > 1)
        #expect(seen.allSatisfy { $0 == phase })
    }

    @Test func `phases are sent back, and split messages where they change`() throws {
        let request = LLM.Request(model: "gpt-6.2-sol", messages: [LLM.Message(role: .assistant, content: [
            .text("a", phase: .commentary), .text("b", phase: .commentary),
            .text("c", phase: LLM.Phase(rawValue: "future")), .text("d"),
        ])])
        let body = try JSONDecoder().decode(JSONValue.self, from: ResponsesCoder.body(for: request, streaming: false))
        #expect(try body["input"] == parsed("""
        [{"role":"assistant","phase":"commentary","content":[{"type":"output_text","text":"a"},{"type":"output_text","text":"b"}]},
         {"role":"assistant","phase":"future","content":[{"type":"output_text","text":"c"}]},
         {"role":"assistant","content":[{"type":"output_text","text":"d"}]}]
        """))
    }

    @Test func `the user's text has no phase on the wire`() throws {
        let request = LLM.Request(model: "gpt-6.2-sol", messages: [.user([.text("a", phase: .commentary)])])
        let body = try JSONDecoder().decode(JSONValue.self, from: ResponsesCoder.body(for: request, streaming: false))
        #expect(try body["input"] == parsed(#"[{"role":"user","content":[{"type":"input_text","text":"a"}]}]"#))
    }

    @Test func `the final answer leaves out only commentary`() {
        let mixed = response([.text("Checking. ", phase: .commentary), .text("18C", phase: .finalAnswer), .text(", rain")])
        #expect(mixed.text == "Checking. 18C, rain")
        #expect(mixed.finalAnswer == "18C, rain")
        #expect(response([.text("Hi")]).finalAnswer == "Hi")
        #expect(response([.text("Checking.", phase: .commentary)]).finalAnswer == nil)
    }

    @Test func `phases survive storage, and text stored without one still loads`() throws {
        let blocks: [LLM.Block] = [.text("a", phase: .commentary), .text("b")]
        #expect(try JSONDecoder().decode([LLM.Block].self, from: JSONEncoder().encode(blocks)) == blocks)
        #expect(try JSONDecoder().decode(LLM.Block.self, from: Data(#"{"type":"text","text":"b"}"#.utf8)) == .text("b"))
    }
}
