//
//  ResponsesDecodingTests.swift
//  LLMTests
//
//  Recorded and hand-written Responses replies, whole and streamed.
//

import Foundation
@testable import LLM
import Testing

@Suite("Responses replies")
struct ResponsesDecodingTests {
    private let ok = HTTPReply(status: 200, headers: ["x-request-id": "req_1"])

    private func decode(_ text: String) throws -> LLM.Response {
        try ResponsesCoder.response(from: Data(text.utf8), reply: ok)
    }

    private func reply(status: String = "completed", extra: String = "", output: String) -> String {
        #"{"id":"resp_1","model":"m","status":"\#(status)"\#(extra),"output":[\#(output)],"usage":{"input_tokens":100,"input_tokens_details":{"cached_tokens":60,"cache_write_tokens":10},"output_tokens":50,"output_tokens_details":{"reasoning_tokens":30},"total_tokens":150}}"#
    }

    /// Runs the `data:` payloads of a recorded stream through the collector.
    private func collect(_ recording: String) throws -> (events: [LLM.Event], response: LLM.Response) {
        var stream = ResponsesStream(reply: ok)
        var events: [LLM.Event] = []
        for line in recording.split(separator: "\n") where line.hasPrefix("data: ") {
            events += try stream.receive(String(line.dropFirst(6)))
        }
        return try (events, #require(stream.response))
    }

    private func data(_ json: String) -> String {
        "data: \(json)\n"
    }

    // MARK: - Whole replies

    @Test func `recorded reasoning and tool call`() throws {
        let response = try decode(recording("responses_gpt-5.5_turn1.json"))
        #expect(response.toolCalls.map(\.function.name) == ["get_weather"])
        #expect(response.toolCalls.first?.id.hasPrefix("call_") == true)
        #expect(response.text == nil)
        #expect(response.reasoning?.isEmpty == false)
        #expect(response.stopReason == .toolUse)
        #expect(response.model == "gpt-5.5-2026-04-23")
        #expect(response.requestID == "req_1")
        #expect(response.usage.reasoningTokens > 0)
    }

    @Test func `recorded text before a tool call`() throws {
        let response = try decode(recording("responses_gpt-6.3-astra_turn1.json"))
        #expect(response.text?.isEmpty == false)
        #expect(response.toolCalls.count == 1)
        #expect(response.stopReason == .toolUse)
    }

    @Test func `recorded final answer`() throws {
        let response = try decode(recording("responses_gpt-5.5_turn2.json"))
        #expect(response.text?.isEmpty == false)
        #expect(response.stopReason == .endTurn)
    }

    @Test func `cached input is counted separately`() throws {
        let usage = try decode(reply(output: "")).usage
        #expect(usage == LLM.Usage(
            inputTokens: 30, outputTokens: 50, cacheReadTokens: 60, cacheWriteTokens: 10, reasoningTokens: 30,
        ))
        #expect(usage.totalInputTokens == 100)
    }

    @Test func `hitting the limit is reported`() throws {
        let response = try decode(reply(
            status: "incomplete", extra: #","incomplete_details":{"reason":"max_output_tokens"}"#, output: "",
        ))
        #expect(response.stopReason == .maxTokens)
    }

    @Test func `a refusal is returned, explained and kept for replay`() throws {
        let response = try decode(reply(
            output: #"{"type":"message","role":"assistant","content":[{"type":"refusal","refusal":"I can't help."}]}"#,
        ))
        #expect(response.stopReason == .refusal)
        #expect(response.text == nil)
        #expect(response.warnings.contains { $0.contains("I can't help.") })
        #expect(try response.message.content == [.opaque(LLM.Opaque(wire: .responses, json: parsed(
            #"{"type":"message","role":"assistant","content":[{"type":"refusal","refusal":"I can't help."}]}"#,
        )))])
    }

    @Test func `an unknown item is kept as it came`() throws {
        let item = #"{"type":"hologram","id":"h1"}"#
        let response = try decode(reply(output: item))
        #expect(try response.message.content == [.opaque(LLM.Opaque(wire: .responses, json: parsed(item)))])
    }

    @Test func `a failed reply throws the provider's message`() {
        #expect {
            try decode(#"{"id":"r","status":"failed","error":{"code":"server_error","message":"Boom"},"output":[]}"#)
        } throws: { error in
            let error = error as? LLM.APIError
            return error?.kind == .server && error?.message == "Boom" && error?.providerCode == "server_error" && error?.status == nil
        }
    }

    @Test(arguments: ["{}", "<html>", "[]"])
    func `a body that isn't a response is malformed`(body: String) {
        #expect { try decode(body) } throws: { ($0 as? LLM.APIError)?.kind == .malformedResponse }
    }

    // MARK: - Streams

    @Test(arguments: [
        "responses_gpt-5.5_turn1_stream.txt", "responses_gpt-5.5_turn2_stream.txt",
        "responses_gpt-6.3-astra_turn1_stream.txt", "responses_gpt-6.3-astra_turn2_stream.txt",
    ])
    func `a collected stream equals the whole reply and its deltas add up`(name: String) throws {
        let text = try recording(name)
        let (events, response) = try collect(text)

        let last = try #require(text.split(separator: "\n").last { $0.hasPrefix("data: ") })
        let whole = try #require(parsed(String(last.dropFirst(6)))["response"])
        #expect(try response == ResponsesCoder.response(from: JSONEncoder().encode(whole), reply: ok))

        var texts = "", thoughts = "", arguments: [Int: String] = [:], names: [Int: String] = [:]
        for event in events {
            switch event {
            case let .text(delta, _): texts += delta
            case let .reasoning(delta): thoughts += delta
            case let .toolCall(delta):
                arguments[delta.index, default: ""] += delta.argumentsFragment
                if let name = delta.name {
                    names[delta.index] = name
                }
            case .audio: Issue.record("These replies have no audio")
            case .completed: Issue.record("The collector leaves completion to its caller")
            }
        }
        #expect(texts == response.text ?? "")
        #expect(thoughts == response.reasoning ?? "")
        #expect(arguments.sorted { $0.key < $1.key }.map(\.value) == response.toolCalls.map(\.function.arguments))
        #expect(names.sorted { $0.key < $1.key }.map(\.value) == response.toolCalls.map(\.function.name))
    }

    /// OpenAI sends provisional encrypted content first; only the finished item is right.
    @Test func `reasoning is replayed from the finished item`() throws {
        let finished = #"{"type":"reasoning","id":"rs","summary":[],"encrypted_content":"final"}"#
        let (_, response) = try collect(
            data(#"{"type":"response.output_item.added","output_index":0,"item":{"type":"reasoning","id":"rs","summary":[],"encrypted_content":"draft"}}"#)
                + data(#"{"type":"response.output_item.done","output_index":0,"item":\#(finished)}"#)
                + data(#"{"type":"response.completed","response":\#(reply(output: ""))}"#),
        )
        #expect(try response.message.content == [
            .reasoning(text: "", replay: LLM.Opaque(wire: .responses, json: parsed(finished))),
        ])
    }

    @Test func `separate summaries are set apart the same way in both modes`() throws {
        let item = #"{"type":"reasoning","summary":[{"type":"summary_text","text":"A"},{"type":"summary_text","text":"B"}]}"#
        let second = #"{"type":"reasoning","summary":[{"type":"summary_text","text":"C"}]}"#
        func delta(_ text: String, _ output: Int, _ summary: Int) -> String {
            data(#"{"type":"response.reasoning_summary_text.delta","output_index":\#(output),"summary_index":\#(summary),"delta":"\#(text)"}"#)
        }
        let (events, response) = try collect(
            delta("A", 0, 0) + delta("B", 0, 1) + delta("C", 1, 0)
                + data(#"{"type":"response.completed","response":\#(reply(output: "\(item),\(second)"))}"#),
        )
        #expect(events == [.reasoning("A"), .reasoning("\n\nB"), .reasoning("\n\nC")])
        #expect(response.reasoning == "A\n\nB\n\nC")
    }

    @Test func `two tool calls are numbered from zero`() throws {
        func added(_ output: Int, _ id: String) -> String {
            data(#"{"type":"response.output_item.added","output_index":\#(output),"item":{"type":"function_call","call_id":"\#(id)","name":"f","arguments":""}}"#)
        }
        func arguments(_ output: Int, _ text: String) -> String {
            data(#"{"type":"response.function_call_arguments.delta","output_index":\#(output),"delta":"\#(text)"}"#)
        }
        var stream = ResponsesStream(reply: ok)
        var events: [LLM.Event] = []
        for line in (added(1, "a") + added(2, "b") + arguments(2, "2") + arguments(1, "1")).split(separator: "\n") {
            events += try stream.receive(String(line.dropFirst(6)))
        }
        #expect(events == [
            .toolCall(LLM.ToolCallDelta(index: 0, id: "a", name: "f", argumentsFragment: "")),
            .toolCall(LLM.ToolCallDelta(index: 1, id: "b", name: "f", argumentsFragment: "")),
            .toolCall(LLM.ToolCallDelta(index: 1, id: nil, name: nil, argumentsFragment: "2")),
            .toolCall(LLM.ToolCallDelta(index: 0, id: nil, name: nil, argumentsFragment: "1")),
        ])
    }

    @Test(arguments: [
        #"{"type":"error","code":"rate_limit_exceeded","message":"Slow down"}"#,
        #"{"type":"error","error":{"type":"rate_limit_exceeded","message":"Slow down"}}"#,
        #"{"type":"response.failed","response":{"status":"failed","error":{"code":"rate_limit_exceeded","message":"Slow down"},"output":[]}}"#,
    ])
    func `a mid-stream error throws`(event: String) {
        #expect { try collect(data(event)) } throws: { error in
            let error = error as? LLM.APIError
            return error?.kind == .rateLimited && error?.message == "Slow down" && error?.isRetryable == true
        }
    }

    @Test func `an unreadable event warns once and the rest goes on`() throws {
        let (_, response) = try collect(
            data("{oops") + data("{oops") + data(#"{"type":"response.completed","response":\#(reply(output: ""))}"#),
        )
        #expect(response.warnings.count == 1)
    }

    // MARK: - HTTP errors

    @Test(arguments: [
        (400, "invalid_request_error", LLM.APIError.Kind.invalidRequest), (400, "context_length_exceeded", .contextLength),
        (401, "invalid_api_key", .unauthorized), (403, "x", .unauthorized), (404, "model_not_found", .notFound),
        (429, "x", .rateLimited), (500, "x", .server), (503, "x", .overloaded), (529, "x", .overloaded), (418, "x", .unknown),
    ])
    func `HTTP errors are classified and keep the provider's words`(status: Int, code: String, kind: LLM.APIError.Kind) {
        let reply = HTTPReply(status: status, headers: ["Retry-After": "7", "X-Request-ID": "req_9"])
        let body = #"{"error":{"code":"\#(code)","message":"Use /v1/responses"}}"#
        let error = LLM.APIError(reply: reply, body: Data(body.utf8))
        #expect(error.kind == kind)
        #expect(error.status == status)
        #expect(error.message == "Use /v1/responses")
        #expect(error.providerCode == code)
        #expect(error.retryAfter == .seconds(7))
        #expect(error.requestID == "req_9")
        #expect(error.body == body)
    }

    @Test func `an error page without JSON still says something`() {
        let error = LLM.APIError(reply: HTTPReply(status: 502, headers: [:]), body: Data("<html>Bad gateway".utf8))
        #expect(error.kind == .server)
        #expect(error.message == "<html>Bad gateway")
    }
}
