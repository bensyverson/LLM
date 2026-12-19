//
//  ResponsesBodyTests.swift
//  LLMTests
//
//  What a neutral request looks like on OpenAI's Responses API.
//

import Foundation
@testable import LLM
import Testing

@Suite("Responses request bodies")
struct ResponsesBodyTests {
    private static let weather = LLM.OpenAICompatibleAPI.ToolDefinition(
        function: LLM.OpenAICompatibleAPI.FunctionDefinition(
            name: "get_weather",
            description: "Look up the weather",
            parameters: .object(properties: ["city": .string()], required: ["city"]),
        ),
    )

    private static let call = LLM.OpenAICompatibleAPI.ToolCall(
        id: "call_1",
        function: LLM.OpenAICompatibleAPI.FunctionCall(name: "get_weather", arguments: #"{"city":"Paris"}"#),
    )

    private func body(_ request: LLM.Request, streaming: Bool = false) throws -> JSONValue {
        try JSONDecoder().decode(JSONValue.self, from: ResponsesCoder.body(for: request, streaming: streaming))
    }

    private func input(_ blocks: [LLM.Block], role: LLM.Message.Role = .user) throws -> JSONValue? {
        try body(LLM.Request(model: "gpt-6.2-sol", messages: [LLM.Message(role: role, content: blocks)]))["input"]
    }

    @Test func `a minimal request asks for reasoning it can replay and a readable summary`() throws {
        let request = LLM.Request(model: "gpt-6.2-sol", user: "Hi")
        #expect(try body(request) == parsed("""
        {"model":"gpt-6.2-sol","store":false,"include":["reasoning.encrypted_content"],
         "reasoning":{"summary":"auto"},
         "input":[{"role":"user","content":[{"type":"input_text","text":"Hi"}]}]}
        """))
    }

    @Test func `every setting is sent as asked`() throws {
        var request = LLM.Request(model: "gpt-6.2-sol", system: "Be brief.", user: "Hi")
        request.tools = [Self.weather]
        request.toolChoice = .tool(name: "get_weather")
        request.parallelToolCalls = false
        request.effort = .max
        request.reasoningDisplay = .omitted
        request.maxOutputTokens = 500
        request.temperature = 0.5
        request.topP = 0.9
        request.extraBody = ["service_tier": .string("flex"), "store": .bool(true)]
        #expect(try body(request, streaming: true) == parsed("""
        {"model":"gpt-6.2-sol","instructions":"Be brief.","store":true,"stream":true,"service_tier":"flex",
         "include":["reasoning.encrypted_content"],"reasoning":{"effort":"max"},
         "max_output_tokens":500,"temperature":0.5,"top_p":0.9,"parallel_tool_calls":false,
         "tool_choice":{"type":"function","name":"get_weather"},
         "tools":[{"type":"function","name":"get_weather","description":"Look up the weather","strict":false,
                   "parameters":{"type":"object","required":["city"],"properties":{"city":{"type":"string"}}}}],
         "input":[{"role":"user","content":[{"type":"input_text","text":"Hi"}]}]}
        """))
    }

    @Test(arguments: [
        (LLM.OpenAICompatibleAPI.ToolChoice.auto, "auto"), (.required, "required"), (.none, "none"),
    ])
    func `simple tool choices are strings`(choice: LLM.OpenAICompatibleAPI.ToolChoice, expected: String) throws {
        var request = LLM.Request(model: "gpt-6.2-sol", user: "Hi")
        request.toolChoice = choice
        #expect(try body(request)["tool_choice"] == .string(expected))
    }

    @Test func `images and documents become input parts`() throws {
        let blocks: [LLM.Block] = [
            .image(data: Data([1, 2]), mediaType: "image/png"),
            .document(data: Data([3]), mediaType: "application/pdf", title: "a.pdf"),
            .document(data: Data([3]), mediaType: "application/pdf", title: nil),
        ]
        #expect(try input(blocks) == parsed("""
        [{"role":"user","content":[
          {"type":"input_image","image_url":"data:image/png;base64,AQI="},
          {"type":"input_file","filename":"a.pdf","file_data":"data:application/pdf;base64,Aw=="},
          {"type":"input_file","filename":"document.pdf","file_data":"data:application/pdf;base64,Aw=="}]}]
        """))
    }

    @Test func `a tool turn keeps its order and replays reasoning untouched`() throws {
        let item = try parsed(#"{"type":"reasoning","id":"rs_1","summary":[],"encrypted_content":"abc","future":{"x":1}}"#)
        let blocks: [LLM.Block] = [
            .reasoning(text: "", replay: LLM.Opaque(wire: .responses, json: item)),
            .text("Checking "), .text("now."),
            .toolCall(Self.call),
        ]
        #expect(try input(blocks, role: .assistant) == .array([item] + [
            parsed("""
            {"role":"assistant","content":[{"type":"output_text","text":"Checking "},{"type":"output_text","text":"now."}]}
            """),
            parsed(#"{"type":"function_call","call_id":"call_1","name":"get_weather","arguments":"{\"city\":\"Paris\"}"}"#),
        ]))
    }

    @Test func `reasoning from elsewhere is dropped and other unknown blocks too`() throws {
        let foreign = LLM.Opaque(wire: .messages, json: .object(["type": .string("thinking")]))
        let blocks: [LLM.Block] = [
            .reasoning(text: "Hmm", replay: foreign), .reasoning(text: "Hmm", replay: nil), .opaque(foreign), .text("Hi"),
        ]
        #expect(try input(blocks, role: .assistant) == parsed(
            #"[{"role":"assistant","content":[{"type":"output_text","text":"Hi"}]}]"#,
        ))
    }

    @Test func `tool results are strings unless they hold media`() throws {
        let message = LLM.Message.toolResults([
            LLM.ToolResult(id: "call_1", content: [.text("18C"), .text(", rain")]),
            LLM.ToolResult(id: "call_2", content: [.text("Map:"), .image(data: Data([1]), mediaType: "image/png")]),
        ])
        #expect(try input(message.content) == parsed("""
        [{"type":"function_call_output","call_id":"call_1","output":"18C, rain"},
         {"type":"function_call_output","call_id":"call_2","output":[
           {"type":"input_text","text":"Map:"},{"type":"input_image","image_url":"data:image/png;base64,AQ=="}]}]
        """))
    }

    @Test func `stop sequences are refused before sending`() {
        var request = LLM.Request(model: "gpt-6.2-sol", user: "Hi")
        request.stopSequences = ["END"]
        #expect {
            _ = try ResponsesCoder.body(for: request, streaming: false)
        } throws: { ($0 as? LLM.APIError)?.kind == .unsupported }
    }

    @Test func `blocks survive storage`() throws {
        let opaque = LLM.Opaque(wire: .responses, json: .object(["type": .string("x")]))
        let message = LLM.Message(role: .assistant, content: [
            .text("a"), .image(data: Data([1]), mediaType: "image/png"),
            .document(data: Data([2]), mediaType: "application/pdf", title: nil),
            .toolCall(Self.call), .toolResult(LLM.ToolResult(id: "1", content: [.text("r")], isError: true)),
            .reasoning(text: "t", replay: opaque), .reasoning(text: "t", replay: nil), .opaque(opaque),
        ])
        let data = try JSONEncoder().encode(message)
        #expect(try JSONDecoder().decode(LLM.Message.self, from: data) == message)
    }
}
