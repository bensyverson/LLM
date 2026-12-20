//
//  WireProbes.swift
//  LLMTests
//
//  Reproductions from the review of Wires/ and Core/.
//

import Foundation
@testable import LLM
import Testing

@Suite("Wire review probes")
struct WireProbes {
    private let ok = HTTPReply(status: 200, headers: [:])

    private func run<S: ReplyStream>(_: S.Type, _ payloads: [String]) throws -> (events: [LLM.Event], response: LLM.Response?) {
        var stream = S(reply: ok)
        var events: [LLM.Event] = []
        for payload in payloads {
            if payload == "[DONE]" {
                stream.receiveDone()
            } else {
                events += try stream.receive(payload)
            }
        }
        if stream.response == nil {
            try stream.close()
        }
        return (events, stream.response)
    }

    private func chunk(_ delta: String, finish: String = "null", index: Int = 0) -> String {
        #"{"model":"m","choices":[{"index":\#(index),"delta":\#(delta),"finish_reason":\#(finish)}]}"#
    }

    private func chat(_ message: String, finish: String = #""stop""#) throws -> LLM.Response {
        try StandardChat.response(
            from: Data(#"{"model":"m","choices":[{"index":0,"message":\#(message),"finish_reason":\#(finish)}]}"#.utf8), reply: ok,
        )
    }

    private func responses(_ body: String) throws -> LLM.Response {
        try ResponsesCoder.response(from: Data(body.utf8), reply: ok)
    }

    private func sent(_ coder: any WireCoder.Type, _ messages: [LLM.Message]) throws -> JSONValue {
        try JSONDecoder().decode(JSONValue.self, from: coder.body(for: LLM.Request(model: "m", messages: messages), streaming: false))
    }

    // MARK: - Chat Completions

    /// Two calls without ids, unnumbered or all numbered 0.
    @Test(arguments: ["", #""index":0,"#, #""index":0,"id":"","#], ["f", "g"])
    func `calls without ids stay apart`(prefix: String, second: String) throws {
        let pieces = #"{\#(prefix)"function":{"name":"f","arguments":"{\"a\":1}"}},{\#(prefix)"function":{"name":"\#(second)","arguments":"{\"a\":2}"}}"#
        let whole = try chat(#"{"content":null,"tool_calls":[\#(pieces)]}"#)
        let streamed = try #require(run(ChatStream.self, [chunk(#"{"tool_calls":[\#(pieces)]}"#, finish: #""tool_calls""#)]).response)
        #expect(whole.toolCalls.count == 2)
        #expect(streamed.toolCalls == whole.toolCalls)
    }

    /// The name repeated on every piece, without ids, is still one call.
    @Test func `a repeated name doesn't split a call`() throws {
        func piece(_ arguments: String) -> String {
            chunk(#"{"tool_calls":[{"index":0,"function":{"name":"f","arguments":"\#(arguments)"}}]}"#)
        }
        let response = try run(ChatStream.self, [piece(#"{\"a\":"#), piece("1}"), piece(""), chunk("{}", finish: #""tool_calls""#)]).response
        #expect(response?.toolCalls.map(\.function.arguments) == [#"{"a":1}"#])
    }

    @Test func `an id made up anew for each piece doesn't split a call`() throws {
        let response = try run(ChatStream.self, [
            chunk(#"{"tool_calls":[{"index":0,"id":"a","function":{"name":"f","arguments":"{"}}]}"#),
            chunk(#"{"tool_calls":[{"index":0,"id":"b","function":{"arguments":"}"}}]}"#, finish: #""tool_calls""#),
        ]).response
        #expect(response?.toolCalls.map(\.id) == ["a"])
        #expect(response?.toolCalls.map(\.function.arguments) == ["{}"])
    }

    @Test func `interleaved numbered calls`() throws {
        let response = try run(ChatStream.self, [
            chunk(#"{"tool_calls":[{"index":0,"id":"a","function":{"name":"f","arguments":""}},{"index":1,"id":"b","function":{"name":"f","arguments":""}}]}"#),
            chunk(#"{"tool_calls":[{"index":1,"function":{"arguments":"2"}}]}"#),
            chunk(#"{"tool_calls":[{"index":0,"function":{"arguments":"1"}}]}"#, finish: #""tool_calls""#),
        ]).response
        #expect(response?.toolCalls.map(\.function.arguments) == ["1", "2"])
    }

    /// `extraBody["n"] = 2`: the whole reply gives the first choice.
    @Test func `alternative answers aren't mixed`() throws {
        let response = try run(ChatStream.self, [
            chunk(#"{"content":"Yes"}"#), chunk(#"{"content":"No"}"#, index: 1), chunk(#"{"content":"."}"#),
            chunk("{}", finish: #""stop""#), chunk("{}", finish: #""length""#, index: 1),
        ]).response
        #expect(response?.text == "Yes.")
        #expect(response?.stopReason == .endTurn)
    }

    @Test func `an empty finish reason isn't one`() throws {
        #expect(try run(ChatStream.self, [chunk(#"{"content":"Once upon"}"#, finish: #""""#)]).response == nil)
        #expect(try chat(#"{"content":"Hi"}"#, finish: #""""#).stopReason == .endTurn)
        let done = try run(ChatStream.self, [chunk(#"{"content":"Hi"}"#, finish: #""stop""#), chunk("{}", finish: #""""#)])
        #expect(done.response?.stopReason == .endTurn)
    }

    /// Mistral documents this reason, and gives no error beside it.
    @Test func `a reply that failed throws`() {
        #expect { try chat(#"{"content":"Hal"}"#, finish: #""error""#) } throws: { ($0 as? LLM.APIError)?.kind == .server }
        #expect { try run(ChatStream.self, [chunk(#"{"content":"Hal"}"#, finish: #""error""#)]) } throws: {
            ($0 as? LLM.APIError)?.kind == .server
        }
    }

    /// [DONE] completes a reply, because OpenAI's audio streams never give a reason. Anywhere else it may hide a cut.
    @Test func `DONE without a finish reason is remarked on`() throws {
        let response = try run(ChatStream.self, [chunk(#"{"content":"Once upon"}"#), "[DONE]"]).response
        #expect(response?.text == "Once upon")
        #expect(response?.warnings.count == 1)
        let finished = try run(ChatStream.self, [chunk(#"{"content":"Hi"}"#, finish: #""stop""#), "[DONE]"]).response
        #expect(finished?.warnings == [])
        let spoken = try run(ChatStream.self, [chunk(#"{"audio":{"data":"AAA=","transcript":"Hi"}}"#), "[DONE]"]).response
        #expect(spoken?.audio != nil)
        #expect(spoken?.warnings == [])
    }

    @Test func `two signed thoughts at one index`() throws {
        func detail(_ rest: String) -> String {
            chunk(#"{"reasoning_details":[{"type":"reasoning.text","index":0,\#(rest)}]}"#)
        }
        let response = try run(ChatStream.self, [
            detail(#""text":"A""#), detail(#""signature":"sA""#), detail(#""text":"B""#), detail(#""signature":"sB""#),
            chunk(#"{"content":"Hi"}"#, finish: #""stop""#),
        ]).response
        guard case let .reasoning(_, replay) = response?.message.content.first else { Issue.record("none"); return }
        // Open finding, if a server ever numbers them so.
        withKnownIssue("job mQ3pTG") { #expect(replay?.json["reasoning_details"]?.arrayValue?.count == 2) }
    }

    /// Open finding: nothing records which provider a replay came from.
    @Test func `signed reasoning stays with the provider that made it`() throws {
        let details = try LLM.Opaque(wire: .chatCompletions, json: parsed(#"{"reasoning_details":[{"type":"reasoning.encrypted","data":"x"}]}"#))
        let fromOpenRouter = LLM.Message(role: .assistant, content: [.reasoning(text: "A", replay: details), .text("Hi")])
        let local = try #require(sent(StandardChat.self, [fromOpenRouter])["messages"]?.arrayValue?.first)
        withKnownIssue("job WU14Wu") { #expect(local["reasoning_details"] == nil) }

        let part = try LLM.Opaque(wire: .chatCompletions, json: parsed(#"{"type":"reference","reference_ids":[1]}"#))
        let fromMistral = LLM.Message(role: .assistant, content: [.text("Hi"), .opaque(part)])
        let openAI = try #require(sent(OpenAIChat.self, [fromMistral])["messages"]?.arrayValue?.first)
        withKnownIssue("job WU14Wu") { #expect(openAI["content"] == .string("Hi")) }
    }

    /// Open findings.
    @Test func `what the model sent is kept or remarked on`() throws {
        let response = try chat(#"{"content":"Here","images":[{"type":"image_url","image_url":{"url":"data:image/png;base64,AA=="}}]}"#)
        withKnownIssue("job ucmful") { #expect(response.message.content.count > 1 || !response.warnings.isEmpty) }
        let refusal = try chat(#"{"content":null,"refusal":"No."}"#)
        let history = try sent(OpenAIChat.self, [.user("a"), refusal.message, .user("b")])["messages"]?.arrayValue
        withKnownIssue("job ucmful") { #expect(history?.count == 3) }
    }

    // MARK: - Responses

    private func body(_ status: String, _ rest: String = "") -> String {
        #"{"model":"m","status":"\#(status)"\#(rest),"output":[{"type":"message","content":[{"type":"output_text","text":"Once upon"}]}]}"#
    }

    @Test func `an unfinished Responses reply isn't complete`() throws {
        #expect(try responses(body("incomplete")).stopReason != .endTurn)
        #expect(try responses(body("incomplete", #","incomplete_details":null"#)).stopReason != .endTurn)
        #expect(try responses(body("completed")).stopReason == .endTurn)
    }

    @Test(arguments: ["failed", "cancelled"])
    func `a failed Responses reply without an explanation throws`(status: String) {
        #expect(throws: LLM.APIError.self) { try responses(body(status, #","error":null"#)) }
        if status == "failed" {
            #expect { try run(ResponsesStream.self, [#"{"type":"response.failed","response":{"output":[]}}"#]) } throws: {
                ($0 as? LLM.APIError)?.kind == .server
            }
        }
    }

    @Test func `a filtered Responses reply is a refusal, as on Chat Completions`() throws {
        #expect(try responses(body("incomplete", #","incomplete_details":{"reason":"content_filter"}"#)).stopReason == .refusal)
    }

    /// One item's event was unreadable, but the final event has every item.
    @Test func `items missing from the stream come from the final event`() throws {
        let call = #"{"type":"function_call","call_id":"c","name":"f","arguments":"{}"}"#
        let text = #"{"type":"message","content":[{"type":"output_text","text":"Hi"}]}"#
        let (_, response) = try run(ResponsesStream.self, [
            #"{"type":"response.output_item.done","output_index":0,"item":\#(text)}"#, "{oops",
            #"{"type":"response.completed","response":{"model":"m","status":"completed","output":[\#(text),\#(call)]}}"#,
        ])
        #expect(response?.text == "Hi")
        #expect(response?.toolCalls.count == 1)
    }

    // MARK: - Messages

    private func event(_ type: String, _ rest: String) -> String {
        #"{"type":"\#(type)",\#(rest)}"#
    }

    @Test func `null counts don't erase the opening ones`() throws {
        let response = try run(MessagesStream.self, [
            event("message_start", #""message":{"model":"m","usage":{"input_tokens":7,"cache_read_input_tokens":5}}"#),
            event("message_delta", #""delta":{"stop_reason":"end_turn"},"usage":{"input_tokens":null,"cache_read_input_tokens":null,"output_tokens":3}"#),
            #"{"type":"message_stop"}"#,
        ]).response
        #expect(response?.usage == LLM.Usage(inputTokens: 7, outputTokens: 3, cacheReadTokens: 5))
    }

    /// Anthropic takes base64 only for PDFs.
    @Test func `a plain text document goes as text`() throws {
        let text = try sent(MessagesCoder.self, [.user([.document(data: Data("Héllo".utf8), mediaType: "text/plain", title: "a.txt")])])
        #expect(try text["messages"]?.arrayValue?.first?["content"]?.arrayValue?.first == parsed(
            #"{"type":"document","title":"a.txt","source":{"type":"text","media_type":"text/plain","data":"Héllo"}}"#,
        ))
        let pdf = try sent(MessagesCoder.self, [.user([.document(data: Data([1]), mediaType: "application/pdf", title: nil)])])
        #expect(pdf["messages"]?.arrayValue?.first?["content"]?.arrayValue?.first?["source"]?["type"] == .string("base64"))
    }

    /// The tool gets the text as it arrived. Replay is an open finding: JSONValue holds whole numbers beyond Int as doubles.
    @Test func `large numbers in tool calls are exact`() throws {
        let input = #"{"z": 1.0, "id": 12345678901234567890}"#
        let streamed = try run(MessagesStream.self, [
            event("message_start", #""message":{"model":"m"}"#),
            event("content_block_start", #""index":0,"content_block":{"type":"tool_use","id":"t","name":"f","input":{}}"#),
            event("content_block_delta", #""index":0,"delta":{"type":"input_json_delta","partial_json":"{\"z\": 1.0, \"id\": "}"#),
            event("content_block_delta", #""index":0,"delta":{"type":"input_json_delta","partial_json":"12345678901234567890}"}"#),
            #"{"type":"message_stop"}"#,
        ]).response
        #expect(streamed?.toolCalls.first?.function.arguments == input)
        let call = LLM.OpenAICompatibleAPI.ToolCall(id: "t", function: LLM.OpenAICompatibleAPI.FunctionCall(name: "f", arguments: input))
        let body = try MessagesCoder.body(
            for: LLM.Request(model: "m", messages: [LLM.Message(role: .assistant, content: [.toolCall(call)])]), streaming: false,
        )
        withKnownIssue("job zdreSg") { #expect(String(decoding: body, as: UTF8.self).contains("12345678901234567890")) }
    }

    /// Anthropic refuses an empty signature, which would block the conversation from then on.
    @Test(arguments: ["", #","signature":"""#])
    func `thinking cut off before its signature isn't sent back`(signature: String) throws {
        let response = try #require(run(MessagesStream.self, [
            event("message_start", #""message":{"model":"m"}"#),
            event("content_block_start", #""index":0,"content_block":{"type":"redacted_thinking","data":"x"}"#),
            event("content_block_start", #""index":1,"content_block":{"type":"thinking","thinking":"","signature":"s"}"#),
            event("content_block_start", #""index":2,"content_block":{"type":"thinking","thinking":""\#(signature)}"#),
            event("content_block_delta", #""index":2,"delta":{"type":"thinking_delta","thinking":"Hm"}"#),
            event("message_delta", #""delta":{"stop_reason":"max_tokens"}"#), #"{"type":"message_stop"}"#,
        ]).response)
        #expect(response.reasoning == "Hm")
        #expect(response.message.content.last == .reasoning(text: "Hm", replay: nil))
        let content = try sent(MessagesCoder.self, [response.message])["messages"]?.arrayValue?.first?["content"]
        #expect(try content == parsed(#"[{"type":"redacted_thinking","data":"x"},{"type":"thinking","thinking":"","signature":"s"}]"#))
    }

    // MARK: - Stored history

    @Test func `blocks survive storage`() throws {
        let blocks: [LLM.Block] = try [
            .text(""), .text("a", phase: .commentary), .image(data: Data(), mediaType: "image/png"),
            .document(data: Data([1]), mediaType: "application/pdf", title: nil), .audio(data: Data([1]), format: .wav),
            .toolCall(LLM.OpenAICompatibleAPI.ToolCall(id: "", function: LLM.OpenAICompatibleAPI.FunctionCall(name: "f", arguments: ""))),
            .toolResult(LLM.ToolResult(id: "", content: [], isError: true)),
            .reasoning(text: "", replay: nil),
            .reasoning(text: "", replay: LLM.Opaque(wire: .messages, json: parsed(#"{"a":null,"b":[],"c":{},"d":"\u0000é"}"#))),
            .opaque(LLM.Opaque(wire: .responses, json: .null)),
        ]
        let response = LLM.Response(message: LLM.Message(role: .assistant, content: blocks), stopReason: LLM.StopReason(rawValue: "new"), usage: LLM.Usage(), model: "m")
        #expect(try JSONDecoder().decode(LLM.Response.self, from: JSONEncoder().encode(response)) == response)
        let request = LLM.Request(model: "m", messages: [response.message], caching: .automatic(ttl: .oneHour), extraBody: ["a": .null])
        #expect(try JSONDecoder().decode(LLM.Request.self, from: JSONEncoder().encode(request)) == request)
    }

    /// Open finding: one unfamiliar block makes the whole stored history unreadable.
    @Test func `a block from a future version doesn't cost the history`() {
        let stored = #"[{"role":"user","content":[{"type":"text","text":"Hi"},{"type":"video","data":"AA=="}]}]"#
        withKnownIssue("job bOZiHJ") {
            let messages = try JSONDecoder().decode([LLM.Message].self, from: Data(stored.utf8))
            #expect(messages.count == 1)
        }
    }
}
