//
//  ChatDecodingTests.swift
//  LLMTests
//
//  Recorded and hand-written Chat Completions replies, whole and streamed.
//

import Foundation
@testable import LLM
import Testing

@Suite("Chat Completions replies")
struct ChatDecodingTests {
    private static let models = ["anthropic_claude-sonnet-5.5", "google_gemini-4-argon", "mistral-5-flash", "qwen4-35b-a3b"]
    private let ok = HTTPReply(status: 200, headers: ["x-request-id": "req_1"])

    private func decode(_ text: String) throws -> LLM.Response {
        try StandardChat.response(from: Data(text.utf8), reply: ok)
    }

    private func reply(_ message: String, finish: String = "stop") -> String {
        #"{"id":"g1","model":"m","choices":[{"index":0,"message":\#(message),"finish_reason":"\#(finish)"}],"usage":{"prompt_tokens":100,"completion_tokens":50,"prompt_tokens_details":{"cached_tokens":60,"cache_write_tokens":10},"completion_tokens_details":{"reasoning_tokens":20}}}"#
    }

    private func collect(_ payloads: [String]) throws -> (events: [LLM.Event], response: LLM.Response?) {
        var stream = ChatStream(reply: ok)
        var events: [LLM.Event] = []
        for payload in payloads {
            events += try stream.receive(payload)
        }
        #expect(stream.response == nil, "Usage can follow the last delta, so only the end of the stream completes it")
        try stream.close()
        return (events, stream.response)
    }

    private func chunk(_ delta: String, finish: String? = nil) -> String {
        #"{"model":"m","choices":[{"index":0,"delta":\#(delta),"finish_reason":\#(finish.map { "\"\($0)\"" } ?? "null")}]}"#
    }

    private func payloads(_ name: String) throws -> [String] {
        try recording(name).split(separator: "\n").filter { $0.hasPrefix("data: {") }.map { String($0.dropFirst(6)) }
    }

    // MARK: - Whole replies

    @Test(arguments: models)
    func `a recorded tool turn`(model: String) throws {
        let response = try decode(recording("chat_\(model)_turn1.json"))
        #expect(response.stopReason == .toolUse)
        #expect(try response.toolCalls.map { try parsed($0.function.arguments) } == [parsed(#"{"city":"Paris"}"#)])
        #expect(response.toolCalls.first?.id.isEmpty == false)
        #expect(response.reasoning?.isEmpty == false)
        #expect(response.usage.reasoningTokens > 0)
        #expect(response.usage.inputTokens > 0)
        #expect(!response.model.isEmpty)
    }

    /// Reasoning, signatures and all, must reach the next turn as it came.
    @Test(arguments: models)
    func `a recorded turn is replayed as it came`(model: String) throws {
        let text = try recording("chat_\(model)_turn1.json")
        let original = try #require(parsed(text)["choices"]?.arrayValue?.first?["message"])
        let coder: any WireCoder.Type = if model.contains("_") {
            OpenRouterChat.self
        } else if model.hasPrefix("mistral") {
            MistralChat.self
        } else {
            StandardChat.self
        }
        let request = try LLM.Request(model: "m", messages: [decode(text).message])
        let sent = try #require(
            JSONDecoder().decode(JSONValue.self, from: coder.body(for: request, streaming: false))["messages"]?.arrayValue?.first,
        )
        for field in ["content", "reasoning_content", "reasoning_details"] {
            #expect(sent[field] == original[field], "\(field)")
        }
        let calls = try #require(original["tool_calls"]?.arrayValue).map { call -> JSONValue in
            var members = call.objectValue ?? [:]
            members["index"] = nil // only meaningful in a stream
            return .object(members)
        }
        #expect(sent["tool_calls"] == .array(calls))
    }

    @Test func `usage keeps cached input apart`() throws {
        let usage = try decode(reply(#"{"content":"Hi"}"#)).usage
        #expect(usage == LLM.Usage(
            inputTokens: 30, outputTokens: 50, cacheReadTokens: 60, cacheWriteTokens: 10, reasoningTokens: 20,
        ))
    }

    @Test(arguments: [
        ("stop", "end_turn"), ("length", "max_tokens"), ("model_length", "max_tokens"), ("tool_calls", "tool_use"),
        ("content_filter", "refusal"), ("something_new", "something_new"),
    ])
    func `stop reasons`(finish: String, expected: String) throws {
        #expect(try decode(reply(#"{"content":""}"#, finish: finish)).stopReason.rawValue == expected)
    }

    /// Some local servers say "stop" even when the model called a tool.
    @Test func `a call counts as tool use whatever the server says, unless it was cut off`() throws {
        let message = #"{"content":null,"tool_calls":[{"id":"1","function":{"name":"f","arguments":"{}"}}]}"#
        #expect(try decode(reply(message)).stopReason == .toolUse)
        #expect(try decode(reply(message, finish: "length")).stopReason == .maxTokens)
    }

    @Test func `a refusal is returned, not shown as the answer`() throws {
        let response = try decode(reply(#"{"content":null,"refusal":"Not this."}"#))
        #expect(response.stopReason == .refusal)
        #expect(response.text == nil)
        #expect(response.warnings == ["The model refused: Not this."])
    }

    @Test func `arguments sent as an object and unknown content are kept`() throws {
        let response = try decode(reply(
            #"{"content":[{"type":"hologram","x":1},{"type":"text","text":"Hi"}],"tool_calls":[{"id":"1","function":{"name":"f","arguments":{"a":1}}}]}"#,
        ))
        #expect(try response.message.content.first == .opaque(LLM.Opaque(wire: .chatCompletions, json: parsed(#"{"type":"hologram","x":1}"#))))
        #expect(response.text == "Hi")
        #expect(response.toolCalls.first?.function.arguments == #"{"a":1}"#)
    }

    @Test func `the body's own id stands in for a missing header`() throws {
        let response = try StandardChat.response(
            from: Data(reply(#"{"content":"Hi"}"#).utf8), reply: HTTPReply(status: 200, headers: [:]),
        )
        #expect(response.requestID == "g1")
    }

    @Test(arguments: ["{}", "<html>", #"{"choices":[]}"#])
    func `a body that isn't a completion is malformed`(body: String) {
        #expect { try decode(body) } throws: { ($0 as? LLM.APIError)?.kind == .malformedResponse }
    }

    /// OpenRouter reports upstream failures inside a 200, at either level, with an HTTP status as the code.
    @Test(arguments: [
        #"{"error":{"code":429,"message":"Slow down"}}"#,
        #"{"choices":[{"finish_reason":"error","message":{"content":""},"error":{"code":429,"message":"Slow down"}}]}"#,
    ])
    func `errors inside a successful reply throw`(body: String) {
        #expect { try decode(body) } throws: { error in
            let error = error as? LLM.APIError
            return error?.kind == .rateLimited && error?.message == "Slow down" && error?.isRetryable == true
        }
    }

    // MARK: - Streams

    @Test(arguments: models.flatMap { ["chat_\($0)_turn1_stream.txt", "chat_\($0)_turn2_stream.txt"] })
    func `recorded deltas add up to the collected response`(name: String) throws {
        let (events, collected) = try collect(payloads(name))
        let response = try #require(collected)
        var texts = "", thoughts = "", arguments = "", names: [String] = [], ids: [String] = [], order: [String] = []
        for event in events {
            switch event {
            case let .text(delta, _): texts += delta; order.append("text")
            case let .reasoning(delta): thoughts += delta; order.append("reasoning")
            case let .toolCall(delta):
                #expect(delta.index == 0)
                arguments += delta.argumentsFragment
                names += [delta.name].compactMap(\.self)
                ids += [delta.id].compactMap(\.self)
            case .audio: Issue.record("These replies have no audio")
            case .completed: Issue.record("The collector leaves completion to its caller")
            }
        }
        #expect(texts == response.text ?? "")
        #expect(thoughts == response.reasoning ?? "")
        #expect(names == response.toolCalls.map(\.function.name))
        #expect(ids == response.toolCalls.map(\.id))
        #expect(arguments == response.toolCalls.first?.function.arguments ?? "")
        #expect(response.usage.outputTokens > 0)
        #expect(response.warnings == [])
        #expect(response.stopReason == (name.contains("turn1") ? .toolUse : .endTurn))
        if name.contains("turn1") {
            #expect(order.first == "reasoning", "Thinking streams before the answer, not with it")
        }
    }

    /// Claude's signature comes last, in a piece of its own, and belongs to the thought before it.
    @Test func `a thought streamed in pieces is put back together`() throws {
        let response = try #require(collect(payloads("chat_anthropic_claude-sonnet-5.5_turn1_stream.txt")).response)
        guard case let .reasoning(text, replay) = response.message.content.first else {
            Issue.record("No reasoning")
            return
        }
        let details = try #require(replay?.json["reasoning_details"]?.arrayValue)
        #expect(details.count == 1)
        #expect(details.first?["text"]?.stringValue == text)
        #expect(details.first?["signature"]?.stringValue?.isEmpty == false)
        #expect(details.first?["type"] == .string("reasoning.text"))
    }

    @Test func `separate thoughts and encrypted ones stay apart`() throws {
        let (_, response) = try collect([
            chunk(#"{"reasoning":"A","reasoning_details":[{"type":"reasoning.summary","summary":"A","index":0}]}"#),
            chunk(#"{"reasoning":"B","reasoning_details":[{"type":"reasoning.summary","summary":"B","index":1}]}"#),
            chunk(#"{"reasoning_details":[{"type":"reasoning.encrypted","data":"x","index":1},{"type":"reasoning.encrypted","data":"y","index":1}]}"#),
            chunk(#"{"content":"Hi"}"#, finish: "stop"),
        ])
        guard case let .reasoning(_, replay) = response?.message.content.first else {
            Issue.record("No reasoning")
            return
        }
        #expect(try replay?.json == parsed("""
        {"reasoning_details":[{"type":"reasoning.summary","summary":"A","index":0},{"type":"reasoning.summary","summary":"B","index":1},
         {"type":"reasoning.encrypted","data":"x","index":1},{"type":"reasoning.encrypted","data":"y","index":1}]}
        """))
    }

    @Test(arguments: ["reasoning", "reasoning_content"])
    func `thinking streams under either name`(field: String) throws {
        let (events, response) = try collect([
            chunk(#"{"\#(field)":"Hm"}"#), chunk(#"{"\#(field)":"m"}"#), chunk(#"{"content":"Hi"}"#, finish: "stop"),
        ])
        #expect(events == [.reasoning("Hm"), .reasoning("m"), .text("Hi")])
        #expect(try response?.message.content == [
            .reasoning(text: "Hmm", replay: LLM.Opaque(wire: .chatCompletions, json: parsed(#"{"\#(field)":"Hmm"}"#))), .text("Hi"),
        ])
    }

    /// Mistral's answer can move from parts to plain text partway through, and think again after speaking.
    @Test func `content parts and plain text join up in order`() throws {
        func thinking(_ text: String) -> String {
            #"{"content":[{"type":"thinking","thinking":[{"type":"text","text":"\#(text)"}]}]}"#
        }
        let (events, response) = try collect([
            chunk(thinking("A")), chunk(thinking("B")), chunk(#"{"content":[{"type":"text","text":"1"}]}"#), chunk(#"{"content":"2"}"#),
            chunk(thinking("C"), finish: "stop"),
        ])
        #expect(events == [.reasoning("A"), .reasoning("B"), .text("1"), .text("2"), .reasoning("\n\nC")])
        #expect(response?.text == "12")
        #expect(response?.reasoning == "AB\n\nC")
        #expect(response?.message.content.count == 3)
    }

    /// Seen in the wild: no index at all, every call numbered 0, or the id and name repeated on each piece.
    @Test(arguments: [#""index":0,"#, ""])
    func `calls are told apart by id when the numbering doesn't help`(index: String) throws {
        func piece(_ id: String, _ arguments: String) -> String {
            chunk(#"{"tool_calls":[{\#(index)"id":"\#(id)","function":{"name":"f","arguments":"\#(arguments)"}}]}"#)
        }
        let (events, response) = try collect([piece("a", "{"), piece("a", "}"), piece("b", "{}"), chunk("{}", finish: "tool_calls")])
        #expect(response?.toolCalls.map(\.id) == ["a", "b"])
        #expect(response?.toolCalls.map(\.function.arguments) == ["{}", "{}"])
        #expect(response?.toolCalls.map(\.function.name) == ["f", "f"])
        #expect(events == [
            .toolCall(LLM.ToolCallDelta(index: 0, id: "a", name: "f", argumentsFragment: "{")),
            .toolCall(LLM.ToolCallDelta(index: 0, id: nil, name: nil, argumentsFragment: "}")),
            .toolCall(LLM.ToolCallDelta(index: 1, id: "b", name: "f", argumentsFragment: "{}")),
        ])
    }

    @Test func `a stream that breaks off before the model stopped has no response`() throws {
        #expect(try collect([chunk(#"{"content":"Hi"}"#)]).response == nil)
    }

    @Test func `a mid-stream error throws, and unreadable chunks only warn`() throws {
        #expect { try collect([chunk(#"{"content":"H"}"#), #"{"error":{"code":502,"message":"Upstream died"},"choices":[]}"#]) } throws: {
            ($0 as? LLM.APIError)?.kind == .server
        }
        let (_, response) = try collect(["{oops", chunk(#"{"content":"Hi"}"#, finish: "stop")])
        #expect(response?.text == "Hi")
        #expect(response?.warnings.count == 1)
    }

    /// Several chunks can share one event (seen on OpenRouter).
    @Test func `chunks bundled into one event are all read`() throws {
        let (_, response) = try collect([chunk(#"{"content":"a"}"#) + "\n" + chunk(#"{"content":"b"}"#, finish: "stop")])
        #expect(response?.text == "ab")
    }
}
