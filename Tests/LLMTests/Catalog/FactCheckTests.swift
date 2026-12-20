//
//  FactCheckTests.swift
//  LLMTests
//
//  Requests that the facts they carry rule out fail before anything is sent.
//

import Foundation
@testable import LLM
import Testing

@Suite("Checking requests against facts")
struct FactCheckTests {
    private static let image = LLM.Block.image(data: Data(), mediaType: "image/png")
    private static let pdf = LLM.Block.document(data: Data(), mediaType: "application/pdf", title: nil)
    private static let tool = LLM.OpenAICompatibleAPI.ToolDefinition(
        function: .init(name: "f", description: "d", parameters: .object(properties: [:], required: [])),
    )

    struct Case: CustomTestStringConvertible {
        var testDescription: String
        var request = LLM.Request(model: "m", user: "Hi")
        var message: String?

        init(_ name: String, _ message: String?, _ change: (inout LLM.Request) -> Void) {
            testDescription = name
            self.message = message
            change(&request)
        }
    }

    private static let cases = [
        Case("effort", "m accepts effort low, high or max, not medium.") {
            $0.effort = .medium
            $0.facts = LLM.ModelFacts(efforts: [.low, .high, .max])
        },
        Case("one effort", "m accepts effort none, not low.") { $0.effort = .low; $0.facts = LLM.ModelFacts(efforts: [.none]) },
        Case("no efforts", "m doesn't accept an effort.") { $0.effort = LLM.Effort.none; $0.facts = LLM.ModelFacts(efforts: []) },
        Case("image", "m doesn't accept images.") {
            $0.messages = [.user([image])]
            $0.facts = LLM.ModelFacts(imageInput: false)
        },
        Case("image in a tool result", "m doesn't accept images.") {
            $0.messages.append(.toolResults([LLM.ToolResult(id: "1", content: [image])]))
            $0.facts = LLM.ModelFacts(imageInput: false)
        },
        Case("pdf", "m doesn't accept documents.") { $0.messages = [.user([pdf])]; $0.facts = LLM.ModelFacts(pdfInput: false) },
        Case("tools", "m doesn't accept tools.") { $0.tools = [tool]; $0.facts = LLM.ModelFacts(tools: false) },
        Case("any tool", "m can't be made to call a tool.") {
            $0.tools = [tool]; $0.toolChoice = .required; $0.facts = LLM.ModelFacts(forcedToolChoice: false)
        },
        Case("named tool", "m can't be made to call a tool.") {
            $0.tools = [tool]; $0.toolChoice = .tool(name: "f"); $0.facts = LLM.ModelFacts(forcedToolChoice: false)
        },
        Case("temperature", "m doesn't accept temperature or topP.") { $0.temperature = 1; $0.facts = LLM.ModelFacts(sampling: false) },
        Case("topP", "m doesn't accept temperature or topP.") { $0.topP = 1; $0.facts = LLM.ModelFacts(sampling: false) },

        Case("accepted effort", nil) { $0.effort = .low; $0.facts = LLM.ModelFacts(efforts: [.low]) },
        Case("no effort asked for", nil) { $0.facts = LLM.ModelFacts(efforts: []) },
        Case("tool choice auto", nil) { $0.tools = [tool]; $0.toolChoice = .auto; $0.facts = LLM.ModelFacts(forcedToolChoice: false) },
        Case("nothing known", nil) {
            $0.messages = [.user([image, pdf])]; $0.tools = [tool]; $0.toolChoice = .required
            $0.effort = .max; $0.temperature = 1; $0.facts = LLM.ModelFacts()
        },
        // Providers differ in what they do with these, and some accept more than they list.
        Case("sizes", nil) { $0.maxOutputTokens = 100; $0.facts = LLM.ModelFacts(contextWindow: 1, maxOutputTokens: 10) },
        Case("text alone", nil) { $0.facts = LLM.ModelFacts(imageInput: false, pdfInput: false, tools: false, forcedToolChoice: false, sampling: false) },
    ]

    @Test(arguments: cases)
    func `a request is refused only for what its facts rule out`(_ example: Case) async throws {
        let body = #"data: {"choices":[{"delta":{"content":"H"},"finish_reason":"stop"}]}"# + "\n\ndata: [DONE]\n\n"
        let transport = FakeTransport(.init(body: body))
        let llm = LLM(provider: .lmStudio)
        await llm.use(transport)
        do {
            _ = try await llm.send(example.request)
            #expect(example.message == nil)
            #expect(transport.requests.count == 1, "Nothing but the request itself is sent, and never a catalog lookup")
        } catch let error as LLM.APIError {
            #expect(error == LLM.APIError(kind: .unsupported, message: example.message ?? "nothing"))
            #expect(transport.requests.isEmpty)
        }
        if example.message == nil {
            #expect(try !LLM.body(for: example.request, provider: .lmStudio).isEmpty)
        } else {
            #expect(throws: LLM.APIError.self) { try LLM.body(for: example.request, provider: .lmStudio) }
        }
    }

    @Test func `facts aren't sent`() throws {
        var request = LLM.Request(model: "m", user: "Hi")
        let plain = try LLM.body(for: request, provider: .lmStudio)
        request.facts = LLM.ModelFacts(efforts: [.low], contextWindow: 5, maxOutputTokens: 6)
        #expect(try LLM.body(for: request, provider: .lmStudio) == plain)
    }

    @Test func `Anthropic's required limit comes from the facts, unless the caller set one`() throws {
        func limit(_ request: LLM.Request) throws -> JSONValue? {
            try JSONDecoder().decode(JSONValue.self, from: LLM.body(for: request, provider: .anthropic(apiKey: "k")))["max_tokens"]
        }
        var request = LLM.Request(model: "claude-opus-5-5", user: "Hi", facts: LLM.ModelFacts(maxOutputTokens: 128_000))
        #expect(try limit(request) == .integer(128_000))
        request.maxOutputTokens = 9
        #expect(try limit(request) == .integer(9))
    }
}
