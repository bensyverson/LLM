//
//  MessagesDecodingTests.swift
//  LLMTests
//
//  Recorded and hand-written Messages replies, whole and streamed.
//

import Foundation
@testable import LLM
import Testing

@Suite("Messages replies")
struct MessagesDecodingTests {
    private let ok = HTTPReply(status: 200, headers: ["request-id": "req_1"])

    private func decode(_ text: String) throws -> LLM.Response {
        try MessagesCoder.response(from: Data(text.utf8), reply: ok)
    }

    private func reply(_ content: String, stop: String = "end_turn", extra: String = "") -> String {
        #"{"type":"message","model":"m","content":[\#(content)],"stop_reason":"\#(stop)"\#(extra),"usage":{"input_tokens":30,"cache_creation_input_tokens":10,"cache_read_input_tokens":60,"output_tokens":50,"output_tokens_details":{"thinking_tokens":20}}}"#
    }

    private func collect(_ payloads: [String]) throws -> (events: [LLM.Event], response: LLM.Response?) {
        var stream = MessagesStream(reply: ok)
        var events: [LLM.Event] = []
        for payload in payloads {
            events += try stream.receive(payload)
        }
        return (events, stream.response)
    }

    private func payloads(_ name: String) throws -> [String] {
        try recording(name).split(separator: "\n").filter { $0.hasPrefix("data: ") }.map { String($0.dropFirst(6)) }
    }

    // MARK: - Whole replies

    @Test(arguments: ["claude-opus-5-5", "claude-sonnet-5-5"])
    func `a recorded tool turn`(model: String) throws {
        let response = try decode(recording("messages_\(model)_turn1.json"))
        #expect(response.model == model)
        #expect(response.stopReason == .toolUse)
        #expect(response.toolCalls.map(\.function.arguments) == [#"{"city":"Paris"}"#])
        #expect(response.text?.isEmpty == false)
        #expect(response.reasoning?.isEmpty == false)
        #expect(response.requestID == "req_1")
        #expect(response.usage.reasoningTokens > 0)
    }

    /// Anthropic ties thinking to the exact history before it, so what comes back must go out again unchanged.
    @Test(arguments: ["claude-opus-5-5", "claude-sonnet-5-5"])
    func `a recorded turn is replayed as it came`(model: String) throws {
        let text = try recording("messages_\(model)_turn1.json")
        let request = try LLM.Request(model: model, messages: [decode(text).message])
        let sent = try JSONDecoder().decode(JSONValue.self, from: MessagesCoder.body(for: request, streaming: false))
        let original = try #require(parsed(text)["content"]?.arrayValue).map { block -> JSONValue in
            // "caller" only repeats the default: the model called the tool itself.
            var members = block.objectValue ?? [:]
            members["caller"] = nil
            return .object(members)
        }
        #expect(sent["messages"]?.arrayValue?.first?["content"] == .array(original))
    }

    @Test func `usage keeps cached input apart`() throws {
        let usage = try decode(reply("")).usage
        #expect(usage == LLM.Usage(
            inputTokens: 30, outputTokens: 50, cacheReadTokens: 60, cacheWriteTokens: 10, reasoningTokens: 20,
        ))
        #expect(usage.totalInputTokens == 100)
    }

    @Test(arguments: ["max_tokens", "stop_sequence", "pause_turn", "something_new"])
    func `stop reasons pass through`(reason: String) throws {
        #expect(try decode(reply("", stop: reason)).stopReason.rawValue == reason)
    }

    @Test func `a refusal is returned with its explanation`() throws {
        let response = try decode(reply(
            "", stop: "refusal", extra: #","stop_details":{"type":"refusal","category":"cyber","explanation":"Not this."}"#,
        ))
        #expect(response.stopReason == .refusal)
        #expect(response.text == nil)
        #expect(response.warnings.contains { $0.contains("Not this.") })
    }

    @Test func `redacted thinking and unknown blocks are kept as they came`() throws {
        let redacted = #"{"type":"redacted_thinking","data":"abc"}"#, unknown = #"{"type":"hologram","x":{"y":1}}"#
        #expect(try decode(reply("\(redacted),\(unknown)")).message.content == [
            .reasoning(text: "", replay: LLM.Opaque(wire: .messages, json: parsed(redacted))),
            .opaque(LLM.Opaque(wire: .messages, json: parsed(unknown))),
        ])
    }

    @Test(arguments: ["{}", "<html>"])
    func `a body that isn't a message is malformed`(body: String) {
        #expect { try decode(body) } throws: { ($0 as? LLM.APIError)?.kind == .malformedResponse }
    }

    // MARK: - Streams

    @Test(arguments: [
        "messages_claude-opus-5-5_turn1_stream.txt", "messages_claude-opus-5-5_turn2_stream.txt",
        "messages_claude-sonnet-5-5_turn1_stream.txt", "messages_claude-sonnet-5-5_turn2_stream.txt",
    ])
    func `recorded deltas add up to the collected response`(name: String) throws {
        let (events, collected) = try collect(payloads(name))
        let response = try #require(collected)
        var texts = "", thoughts = "", arguments = "", names: [String] = [], ids: [String] = []
        for event in events {
            switch event {
            case let .text(delta, _): texts += delta
            case let .reasoning(delta): thoughts += delta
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
        #expect(try arguments.isEmpty || parsed(arguments) == parsed(response.toolCalls[0].function.arguments))
        #expect(response.usage.outputTokens > 5, "The final count, not the one the stream opens with")
        #expect(response.stopReason == (name.contains("turn1") ? .toolUse : .endTurn))
    }

    /// A stream cut from a whole reply must decode to the same response.
    @Test(arguments: ["claude-opus-5-5", "claude-sonnet-5-5"])
    func `a collected stream equals the whole reply`(model: String) throws {
        let text = try recording("messages_\(model)_turn1.json")
        let whole = try parsed(text)
        func json(_ value: [String: JSONValue]) throws -> String {
            try String(decoding: JSONEncoder().encode(JSONValue.object(value)), as: UTF8.self)
        }
        func halves(_ text: String) -> [String] {
            let middle = text.index(text.startIndex, offsetBy: text.count / 2)
            return [String(text[..<middle]), String(text[middle...])]
        }

        var opening = whole.objectValue ?? [:]
        opening["content"] = .array([])
        opening["stop_reason"] = .null
        opening["usage"] = .object(["input_tokens": .integer(1), "output_tokens": .integer(1)])
        var events = try [json(["type": .string("message_start"), "message": .object(opening)]), #"{"type":"ping"}"#]
        for (index, block) in (whole["content"]?.arrayValue ?? []).enumerated() {
            var start = block.objectValue ?? [:]
            var deltas: [[String: JSONValue]] = []
            func cut(_ field: String, _ type: String, as name: String) {
                guard let text = block[field]?.stringValue else { return }
                start[field] = .string("")
                deltas += halves(text).map { ["type": .string(type), name: .string($0)] }
            }
            cut("text", "text_delta", as: "text")
            cut("thinking", "thinking_delta", as: "thinking")
            if let signature = block["signature"] {
                start["signature"] = .string("")
                deltas.append(["type": .string("signature_delta"), "signature": signature])
            }
            if let input = block["input"]?.objectValue {
                start["input"] = .object([:])
                deltas += try halves(json(input)).map { ["type": .string("input_json_delta"), "partial_json": .string($0)] }
            }
            try events.append(json(["type": .string("content_block_start"), "index": .integer(index), "content_block": .object(start)]))
            for delta in deltas {
                try events.append(json(["type": .string("content_block_delta"), "index": .integer(index), "delta": .object(delta)]))
            }
            events.append(#"{"type":"content_block_stop","index":\#(index)}"#)
        }
        try events.append(json([
            "type": .string("message_delta"), "delta": .object(["stop_reason": #require(whole["stop_reason"])]),
            "usage": #require(whole["usage"]),
        ]))
        events.append(#"{"type":"message_stop"}"#)

        #expect(try collect(events).response == decode(text))
    }

    private func start(_ index: Int, _ block: String) -> String {
        #"{"type":"content_block_start","index":\#(index),"content_block":\#(block)}"#
    }

    private func delta(_ index: Int, _ delta: String) -> String {
        #"{"type":"content_block_delta","index":\#(index),"delta":\#(delta)}"#
    }

    private let opening = #"{"type":"message_start","message":{"model":"m","usage":{"input_tokens":1}}}"#
    private let ending = [#"{"type":"message_delta","delta":{"stop_reason":"max_tokens"},"usage":{"output_tokens":9}}"#, #"{"type":"message_stop"}"#]

    @Test func `separate thoughts are set apart and only client tools are announced`() throws {
        let (events, response) = try collect([
            opening,
            start(0, #"{"type":"thinking","thinking":""}"#), delta(0, #"{"type":"thinking_delta","thinking":"A"}"#),
            start(1, #"{"type":"server_tool_use","id":"s","name":"web_search","input":{}}"#),
            delta(1, #"{"type":"input_json_delta","partial_json":"{\"q\":1}"}"#),
            start(2, #"{"type":"thinking","thinking":""}"#), delta(2, #"{"type":"thinking_delta","thinking":"B"}"#),
            start(3, #"{"type":"tool_use","id":"t","name":"f","input":{}}"#),
        ] + ending)
        #expect(events == [
            .reasoning("A"), .reasoning("\n\nB"),
            .toolCall(LLM.ToolCallDelta(index: 0, id: "t", name: "f", argumentsFragment: "")),
        ])
        #expect(response?.reasoning == "A\n\nB")
        #expect(response?.toolCalls.first?.function.arguments == "{}")
        #expect(try response?.message.content[1] == .opaque(LLM.Opaque(wire: .messages, json: parsed(
            #"{"type":"server_tool_use","id":"s","name":"web_search","input":{"q":1}}"#,
        ))))
    }

    /// The reply stopped partway through a call. Callers see `.maxTokens` and the fragment, not a made-up input.
    @Test func `a cut-off tool call keeps its fragment`() throws {
        let (_, response) = try collect([
            opening, start(0, #"{"type":"tool_use","id":"t","name":"f","input":{}}"#),
            delta(0, #"{"type":"input_json_delta","partial_json":"{\"city\":\"Par"}"#),
        ] + ending)
        #expect(response?.stopReason == .maxTokens)
        #expect(response?.toolCalls.first?.function.arguments == #"{"city":"Par"#)
    }

    @Test func `a mid-stream error throws`() {
        #expect {
            try collect([opening, #"{"type":"error","error":{"type":"overloaded_error","message":"Overloaded"}}"#])
        } throws: { error in
            let error = error as? LLM.APIError
            return error?.kind == .overloaded && error?.message == "Overloaded" && error?.isRetryable == true
        }
    }

    @Test func `unreadable events and unknown deltas warn and the rest goes on`() throws {
        let (_, response) = try collect([
            opening, "{oops", start(0, #"{"type":"text","text":""}"#), delta(0, #"{"type":"scent_delta","scent":"x"}"#),
            delta(0, #"{"type":"text_delta","text":"Hi"}"#),
        ] + ending)
        #expect(response?.text == "Hi")
        #expect(response?.warnings.count == 2)
    }

    @Test func `an overlong prompt is recognized`() {
        let body = #"{"type":"error","error":{"type":"invalid_request_error","message":"prompt is too long: 1 > 0"},"request_id":"r"}"#
        #expect(LLM.APIError(reply: HTTPReply(status: 400, headers: [:]), body: Data(body.utf8)).kind == .contextLength)
    }

    // MARK: - Through the client

    @Test(arguments: [false, true])
    func `a request reaches Anthropic and its reply comes back`(streaming: Bool) async throws {
        let name = "messages_claude-opus-5-5_turn1" + (streaming ? "_stream.txt" : ".json")
        let transport = try FakeTransport(.init(body: recording(name)))
        let llm = LLM(provider: .anthropic(apiKey: "test"))
        await llm.use(transport)
        let request = LLM.Request(model: "claude-opus-5-5", user: "Hi")
        let response = streaming
            ? try await llm.stream(request, through: MessagesCoder.self) { _ in }
            : try await llm.send(request, through: MessagesCoder.self)
        #expect(response.toolCalls.count == 1)
        #expect(transport.requests.first?.url?.absoluteString == "https://api.anthropic.com/v1/messages")
        #expect(transport.requests.first?.value(forHTTPHeaderField: "x-api-key") == "test")
        #expect(transport.requests.first?.value(forHTTPHeaderField: "anthropic-version") != nil)
    }
}
