//
//  MessagesBodyTests.swift
//  LLMTests
//
//  What a neutral request looks like on Anthropic's Messages API.
//

import Foundation
@testable import LLM
import Testing

@Suite("Messages request bodies")
struct MessagesBodyTests {
    private static let weather = LLM.OpenAICompatibleAPI.ToolDefinition(
        function: LLM.OpenAICompatibleAPI.FunctionDefinition(
            name: "get_weather",
            description: "Look up the weather",
            parameters: .object(properties: ["city": .string()], required: ["city"]),
        ),
    )

    private func call(_ arguments: String) -> LLM.Block {
        .toolCall(LLM.OpenAICompatibleAPI.ToolCall(
            id: "toolu_1", function: LLM.OpenAICompatibleAPI.FunctionCall(name: "get_weather", arguments: arguments),
        ))
    }

    private func body(_ request: LLM.Request, streaming: Bool = false) throws -> JSONValue {
        try JSONDecoder().decode(JSONValue.self, from: MessagesCoder.body(for: request, streaming: streaming))
    }

    private func messages(_ messages: LLM.Message...) throws -> JSONValue? {
        try body(LLM.Request(model: "claude-opus-5-5", messages: messages))["messages"]
    }

    @Test func `a minimal request caches and asks for readable thinking`() throws {
        #expect(try body(LLM.Request(model: "claude-opus-5-5", system: "Be brief.", user: "Hi")) == parsed("""
        {"model":"claude-opus-5-5","max_tokens":64000,"cache_control":{"type":"ephemeral"},
         "system":[{"type":"text","text":"Be brief.","cache_control":{"type":"ephemeral"}}],
         "thinking":{"type":"adaptive","display":"summarized"},
         "messages":[{"role":"user","content":[{"type":"text","text":"Hi"}]}]}
        """))
    }

    @Test func `every setting is sent as asked`() throws {
        var request = LLM.Request(model: "claude-opus-5-5", system: "Be brief.", user: "Hi")
        request.tools = [Self.weather]
        request.toolChoice = .auto
        request.parallelToolCalls = false
        request.effort = .xhigh
        request.reasoningDisplay = .omitted
        request.maxOutputTokens = 500
        request.temperature = 0.5
        request.topP = 0.9
        request.stopSequences = ["END"]
        request.caching = .off
        request.extraBody = ["metadata": .object(["user_id": .string("u")])]
        #expect(try body(request, streaming: true) == parsed("""
        {"model":"claude-opus-5-5","max_tokens":500,"system":[{"type":"text","text":"Be brief."}],"stream":true,
         "thinking":{"type":"adaptive","display":"omitted"},"output_config":{"effort":"xhigh"},
         "temperature":0.5,"top_p":0.9,"stop_sequences":["END"],"metadata":{"user_id":"u"},
         "tool_choice":{"type":"auto","disable_parallel_tool_use":true},
         "tools":[{"name":"get_weather","description":"Look up the weather",
                   "input_schema":{"type":"object","required":["city"],"properties":{"city":{"type":"string"}}}}],
         "messages":[{"role":"user","content":[{"type":"text","text":"Hi"}]}]}
        """))
    }

    @Test func `a longer cache lifetime applies to both breakpoints`() throws {
        var request = LLM.Request(model: "claude-opus-5-5", system: "S", user: "Hi")
        request.caching = .automatic(ttl: .oneHour)
        let expected = try parsed(#"{"type":"ephemeral","ttl":"1h"}"#)
        let sent = try body(request)
        #expect(sent["cache_control"] == expected)
        #expect(sent["system"]?.arrayValue?.first?["cache_control"] == expected)
    }

    @Test(arguments: [
        (LLM.OpenAICompatibleAPI.ToolChoice.auto, #"{"type":"auto"}"#), (.required, #"{"type":"any"}"#),
        (.none, #"{"type":"none"}"#), (.tool(name: "f"), #"{"type":"tool","name":"f"}"#),
    ])
    func `tool choices`(choice: LLM.OpenAICompatibleAPI.ToolChoice, expected: String) throws {
        var request = LLM.Request(model: "claude-opus-5-5", user: "Hi")
        request.toolChoice = choice
        #expect(try body(request)["tool_choice"] == parsed(expected))
    }

    @Test func `one call at a time needs no tool choice from the caller`() throws {
        var request = LLM.Request(model: "claude-opus-5-5", user: "Hi")
        request.tools = [Self.weather]
        request.parallelToolCalls = false
        #expect(try body(request)["tool_choice"] == parsed(#"{"type":"auto","disable_parallel_tool_use":true}"#))
    }

    /// Thinking counts towards the limit, so current models need room. Older and unknown ones may not allow as much.
    @Test(arguments: [
        ("claude-sonnet-5-5", 64000), ("claude-fable-5-2", 64000), ("claude-opus-4-7", 128_000),
        ("claude-3-7-sonnet-20250219", 16384), ("kimi-k3", 16384),
    ])
    func `the output limit when the caller names none`(model: String, limit: Int) throws {
        #expect(try body(LLM.Request(model: model, user: "Hi"))["max_tokens"] == .integer(limit))
    }

    // MARK: - Thinking by model

    private func thinking(_ model: String, _ effort: LLM.Effort?) throws -> (thinking: JSONValue?, effort: JSONValue?) {
        var request = LLM.Request(model: model, user: "Hi")
        request.effort = effort
        let sent = try body(request)
        return (sent["thinking"], sent["output_config"])
    }

    /// These think only when asked, and naming no effort leaves that to the provider.
    @Test(arguments: ["claude-opus-4-6", "claude-sonnet-4-6", "claude-opus-4-7", "claude-opus-4-8"])
    func `models that don't think by default aren't made to`(model: String) throws {
        #expect(try thinking(model, nil).thinking == nil)
        #expect(try thinking(model, .high).thinking == parsed(#"{"type":"adaptive","display":"summarized"}"#))
        #expect(try thinking(model, .high).effort == parsed(#"{"effort":"high"}"#))
    }

    @Test(arguments: ["claude-haiku-4-5", "claude-3-7-sonnet-20250219", "kimi-k3"])
    func `older and other models are sent only what was asked`(model: String) throws {
        #expect(try thinking(model, nil) == (nil, nil))
        #expect(try thinking(model, .low) == (nil, parsed(#"{"effort":"low"}"#)))
    }

    @Test func `no effort means thinking is turned off`() throws {
        #expect(try thinking("claude-haiku-5-5", LLM.Effort.none) == (parsed(#"{"type":"disabled"}"#), nil))
    }

    // MARK: - History

    @Test func `media and tool results`() throws {
        #expect(try messages(
            .user([
                .image(data: Data([1, 2]), mediaType: "image/png"),
                .document(data: Data([3]), mediaType: "application/pdf", title: "a.pdf"),
            ]),
            .toolResults([
                LLM.ToolResult(id: "1", content: [.text("18C"), .image(data: Data([1]), mediaType: "image/png")]),
                LLM.ToolResult(id: "2", content: [.text("Boom")], isError: true),
            ]),
        ) == parsed("""
        [{"role":"user","content":[
           {"type":"image","source":{"type":"base64","media_type":"image/png","data":"AQI="}},
           {"type":"document","title":"a.pdf","source":{"type":"base64","media_type":"application/pdf","data":"Aw=="}}]},
         {"role":"user","content":[
           {"type":"tool_result","tool_use_id":"1","content":[
             {"type":"text","text":"18C"},{"type":"image","source":{"type":"base64","media_type":"image/png","data":"AQ=="}}]},
           {"type":"tool_result","tool_use_id":"2","is_error":true,"content":[{"type":"text","text":"Boom"}]}]}]
        """))
    }

    @Test func `blocks from elsewhere and empty text are dropped, with any message they leave empty`() throws {
        let foreign = LLM.Opaque(wire: .responses, json: .object(["type": .string("reasoning")]))
        #expect(try messages(
            LLM.Message(role: .assistant, content: [.reasoning(text: "Hmm", replay: foreign), .text("Hi", phase: .commentary), .text("")]),
            LLM.Message(role: .assistant, content: [.opaque(foreign), .reasoning(text: "Hmm", replay: nil)]),
        ) == parsed(#"[{"role":"assistant","content":[{"type":"text","text":"Hi"}]}]"#))
    }

    @Test func `a call without arguments sends an empty object`() throws {
        #expect(try messages(LLM.Message(role: .assistant, content: [call("")])) == parsed(
            #"[{"role":"assistant","content":[{"type":"tool_use","id":"toolu_1","name":"get_weather","input":{}}]}]"#,
        ))
    }

    @Test(arguments: [#"{"city":"Par"#, "[1]"])
    func `arguments that aren't an object are refused before sending`(arguments: String) {
        #expect {
            try messages(LLM.Message(role: .assistant, content: [call(arguments)]))
        } throws: { error in
            let error = error as? LLM.APIError
            return error?.kind == .invalidRequest && error?.status == nil && error?.message.contains("get_weather") == true
        }
    }

    /// The documented way out when Anthropic rejects thinking because the history was edited.
    @Test func `reasoning can be dropped from a history`() {
        let history: [LLM.Message] = [
            .user("Hi"),
            LLM.Message(role: .assistant, content: [.reasoning(text: "Hmm", replay: nil), .text("Hello")]),
            LLM.Message(role: .assistant, content: [.reasoning(text: "Hmm", replay: nil)]),
        ]
        #expect(history.droppingReasoning() == [.user("Hi"), LLM.Message(role: .assistant, content: [.text("Hello")])])
    }
}
