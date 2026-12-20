//
//  ChatBodyTests.swift
//  LLMTests
//
//  What a neutral request looks like on Chat Completions, in each provider's dialect.
//

import Foundation
@testable import LLM
import Testing

@Suite("Chat Completions request bodies")
struct ChatBodyTests {
    private static let weather = LLM.OpenAICompatibleAPI.ToolDefinition(
        function: LLM.OpenAICompatibleAPI.FunctionDefinition(
            name: "get_weather",
            description: "Look up the weather",
            parameters: .object(properties: ["city": .string()], required: ["city"]),
        ),
    )

    private func body(
        _ request: LLM.Request, _ coder: any WireCoder.Type = StandardChat.self, streaming: Bool = false,
    ) throws -> JSONValue {
        try JSONDecoder().decode(JSONValue.self, from: coder.body(for: request, streaming: streaming))
    }

    private func messages(_ coder: any WireCoder.Type = StandardChat.self, _ messages: LLM.Message...) throws -> JSONValue? {
        try body(LLM.Request(model: "m", messages: messages), coder)["messages"]
    }

    private func call(_ arguments: String, id: String = "c1") -> LLM.Block {
        .toolCall(LLM.OpenAICompatibleAPI.ToolCall(
            id: id, function: LLM.OpenAICompatibleAPI.FunctionCall(name: "f", arguments: arguments),
        ))
    }

    private func replay(_ json: String) throws -> LLM.Opaque {
        try LLM.Opaque(wire: .chatCompletions, json: parsed(json))
    }

    // MARK: - Settings

    @Test func `a minimal request sends nothing that wasn't asked for`() throws {
        #expect(try body(LLM.Request(model: "m", system: "Be brief.", user: "Hi")) == parsed(
            #"{"model":"m","messages":[{"role":"system","content":"Be brief."},{"role":"user","content":"Hi"}]}"#,
        ))
    }

    @Test func `every setting is sent as asked, and streams report usage`() throws {
        var request = LLM.Request(model: "m", user: "Hi")
        request.tools = [Self.weather]
        request.toolChoice = .tool(name: "get_weather")
        request.parallelToolCalls = false
        request.effort = .high
        request.maxOutputTokens = 500
        request.temperature = 0.5
        request.topP = 0.9
        request.stopSequences = ["END"]
        request.extraBody = ["seed": .integer(1)]
        #expect(try body(request, streaming: true) == parsed("""
        {"model":"m","messages":[{"role":"user","content":"Hi"}],"reasoning_effort":"high","max_tokens":500,
         "temperature":0.5,"top_p":0.9,"stop":["END"],"seed":1,"parallel_tool_calls":false,
         "stream":true,"stream_options":{"include_usage":true},
         "tool_choice":{"type":"function","function":{"name":"get_weather"}},
         "tools":[{"type":"function","function":{"name":"get_weather","description":"Look up the weather",
           "parameters":{"type":"object","required":["city"],"properties":{"city":{"type":"string"}}}}}]}
        """))
    }

    @Test(arguments: [
        (LLM.OpenAICompatibleAPI.ToolChoice.auto, "auto"), (.required, "required"), (.none, "none"),
    ])
    func `tool choices`(choice: LLM.OpenAICompatibleAPI.ToolChoice, expected: String) throws {
        var request = LLM.Request(model: "m", user: "Hi")
        request.toolChoice = choice
        #expect(try body(request)["tool_choice"] == .string(expected))
    }

    @Test func `OpenRouter takes effort in an object, OpenAI its own name for the limit`() throws {
        var request = LLM.Request(model: "google/gemini-4-argon", user: "Hi")
        request.effort = .low
        request.maxOutputTokens = 9
        let router = try body(request, OpenRouterChat.self)
        #expect(try router["reasoning"] == parsed(#"{"effort":"low"}"#))
        #expect(router["reasoning_effort"] == nil)
        #expect(router["max_tokens"] == .integer(9))
        #expect(router["cache_control"] == nil, "Only Claude needs to be asked to cache")
        let openAI = try body(request, OpenAIChat.self)
        #expect(openAI["reasoning_effort"] == .string("low"))
        #expect(openAI["max_completion_tokens"] == .integer(9))
        #expect(openAI["max_tokens"] == nil)
    }

    /// Without this, Claude through OpenRouter caches nothing (observed).
    @Test func `Claude on OpenRouter is asked to cache`() throws {
        var request = LLM.Request(model: "anthropic/claude-sonnet-5.5", system: "S", user: "Hi")
        request.caching = .automatic(ttl: .oneHour)
        let expected = try parsed(#"{"type":"ephemeral","ttl":"1h"}"#)
        let sent = try body(request, OpenRouterChat.self)
        #expect(sent["cache_control"] == expected)
        #expect(sent["messages"]?.arrayValue?.first == .object([
            "role": .string("system"),
            "content": .array([.object(["type": .string("text"), "text": .string("S"), "cache_control": expected])]),
        ]))
        request.caching = .off
        #expect(try body(request, OpenRouterChat.self)["cache_control"] == nil)
        #expect(try body(request, OpenRouterChat.self)["messages"]?.arrayValue?.first?["content"] == .string("S"))
    }

    // MARK: - History

    @Test func `tool results become messages of their own, and the rest of the turn keeps its place`() throws {
        #expect(try messages(
            StandardChat.self,
            LLM.Message(role: .assistant, content: [.text("Let me look."), call(#"{"a":1}"#), call("", id: "c2")]),
            .user([
                .toolResult(LLM.ToolResult(id: "c1", content: [.text("18"), .text("C")])),
                .toolResult(LLM.ToolResult(id: "c2", content: [], isError: true)),
                .text("Well?"),
            ]),
        ) == parsed("""
        [{"role":"assistant","content":"Let me look.","tool_calls":[
           {"id":"c1","type":"function","function":{"name":"f","arguments":"{\\"a\\":1}"}},
           {"id":"c2","type":"function","function":{"name":"f","arguments":"{}"}}]},
         {"role":"tool","tool_call_id":"c1","content":"18C"},
         {"role":"tool","tool_call_id":"c2","content":""},
         {"role":"user","content":"Well?"}]
        """))
    }

    /// Accepted by OpenRouter, Mistral and the owner's local server (observed), though Mistral names PDFs differently.
    @Test func `media goes as parts, in tool results too`() throws {
        let image = LLM.Block.image(data: Data([1, 2]), mediaType: "image/png")
        let pdf = LLM.Block.document(data: Data([3]), mediaType: "application/pdf", title: "a.pdf")
        let history: [LLM.Message] = [
            .user([.text("See"), image, pdf]), .toolResults([LLM.ToolResult(id: "1", content: [.text("Here"), image])]),
        ]
        func expected(_ document: String) throws -> JSONValue {
            try parsed("""
            [{"role":"user","content":[{"type":"text","text":"See"},
               {"type":"image_url","image_url":{"url":"data:image/png;base64,AQI="}},\(document)]},
             {"role":"tool","tool_call_id":"1","content":[{"type":"text","text":"Here"},
               {"type":"image_url","image_url":{"url":"data:image/png;base64,AQI="}}]}]
            """)
        }
        #expect(try messages(StandardChat.self, history[0], history[1]) == expected(
            #"{"type":"file","file":{"filename":"a.pdf","file_data":"data:application/pdf;base64,Aw=="}}"#,
        ))
        #expect(try messages(MistralChat.self, history[0], history[1]) == expected(
            #"{"type":"document_url","document_name":"a.pdf","document_url":"data:application/pdf;base64,Aw=="}"#,
        ))
    }

    // MARK: - Replaying reasoning

    @Test func `reasoning goes back in the field it came from`() throws {
        let turn = try LLM.Message(role: .assistant, content: [
            .reasoning(text: "Hmm", replay: replay(#"{"reasoning_content":"Hmm"}"#)), .text("Hi"),
        ])
        #expect(try messages(StandardChat.self, turn) == parsed(#"[{"role":"assistant","content":"Hi","reasoning_content":"Hmm"}]"#))
    }

    @Test func `Mistral's thinking goes back among the content, in order`() throws {
        let part = #"{"type":"thinking","thinking":[{"type":"text","text":"Hmm"}]}"#
        let turn = try LLM.Message(role: .assistant, content: [.reasoning(text: "Hmm", replay: replay(part)), .text("Hi"), call("{}")])
        #expect(try messages(MistralChat.self, turn) == parsed("""
        [{"role":"assistant","content":[\(part),{"type":"text","text":"Hi"}],
          "tool_calls":[{"id":"c1","type":"function","function":{"name":"f","arguments":"{}"}}]}]
        """))
    }

    /// All of these share an API format, but each provider refuses or ignores the others' fields.
    @Test(arguments: [
        ("StandardChat", ["reasoning_content", "reasoning_details"]), ("OpenRouterChat", ["reasoning_details"]),
        ("MistralChat", ["thinking"]), ("OpenAIChat", []),
    ])
    func `another provider's reasoning is left out`(dialect: String, kept: [String]) throws {
        let coders: [String: any WireCoder.Type] = [
            "StandardChat": StandardChat.self, "OpenRouterChat": OpenRouterChat.self,
            "MistralChat": MistralChat.self, "OpenAIChat": OpenAIChat.self,
        ]
        let sources = [
            "reasoning_content": #"{"reasoning_content":"A"}"#, "reasoning_details": #"{"reasoning_details":[{"type":"x"}]}"#,
            "thinking": #"{"type":"thinking","thinking":[]}"#,
        ]
        for (name, json) in sources {
            let turn = try LLM.Message(role: .assistant, content: [.reasoning(text: "A", replay: replay(json)), .text("Hi")])
            let sent = try messages(#require(coders[dialect]), turn)
            let plain = try parsed(#"[{"role":"assistant","content":"Hi"}]"#)
            #expect((sent != plain) == kept.contains(name), "\(name) on \(dialect)")
        }
    }

    @Test func `turns with nothing left to send are dropped`() throws {
        let foreign = LLM.Opaque(wire: .messages, json: .object(["type": .string("thinking")]))
        #expect(try messages(
            StandardChat.self,
            LLM.Message(role: .assistant, content: [.reasoning(text: "Hmm", replay: foreign), .opaque(foreign), .text("")]),
            LLM.Message(role: .assistant, content: [.reasoning(text: "Hmm", replay: replay(#"{"reasoning_content":"Hmm"}"#))]),
            LLM.Message(role: .assistant, content: [.reasoning(text: "Hmm", replay: foreign), call("{}")]),
        ) == parsed(
            #"[{"role":"assistant","content":null,"tool_calls":[{"id":"c1","type":"function","function":{"name":"f","arguments":"{}"}}]}]"#,
        ))
    }
}
