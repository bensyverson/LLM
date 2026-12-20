//
//  ResponsesRerouteTests.swift
//  LLMTests
//
//  Old callers with tools on a modern OpenAI model are sent through the Responses API,
//  and can't tell except that it works.
//

import Foundation
@testable import LLM
import Testing

@Suite("Old API through Responses")
struct ResponsesRerouteTests {
    private typealias API = LLM.OpenAICompatibleAPI

    private static let weather = API.ToolDefinition(function: API.FunctionDefinition(
        name: "get_weather", description: "Look up the weather",
        parameters: .object(properties: ["city": .string()], required: ["city"]),
    ))

    private func conversation(
        _ model: String? = nil,
        inference: LLM.InferenceType = .reasoning,
        tools: Bool = true,
    ) -> LLM.Conversation {
        LLM.Conversation(
            systemPrompt: "Be brief.",
            configuration: LLM.ConversationConfiguration(
                modelType: .flagship, inference: inference,
                model: model.map { API.ModelName(rawValue: $0) },
                tools: tools ? [Self.weather] : nil,
            ),
        ).addingUserMessage("Weather in Paris?")
    }

    private func llm(_ transport: FakeTransport, provider: LLM.Provider = .openAI(apiKey: "test")) async -> LLM {
        let llm = LLM(provider: provider)
        await llm.use(transport)
        return llm
    }

    private func canned(_ name: String) throws -> FakeTransport.Canned {
        try FakeTransport.Canned(body: recording(name))
    }

    private func collect(_ stream: AsyncThrowingStream<LLM.StreamEvent, Error>) async throws
        -> (text: String, thinking: String, tools: Int, completed: LLM.ConversationResponse?)
    {
        var text = "", thinking = "", tools = 0
        var completed: LLM.ConversationResponse?
        for try await event in stream {
            switch event {
            case let .textDelta(delta): text += delta
            case let .thinkingDelta(delta): thinking += delta
            case .toolCallDelta: tools += 1
            case let .completed(response): completed = response
            }
        }
        return (text, thinking, tools, completed)
    }

    // MARK: - Which requests move

    @Test(arguments: [
        ("gpt-5.5", true), ("gpt-6.2-sol", true), ("ft:gpt-6-luna:acme::abc", true),
        ("gpt-4o", false), ("gpt-4.1", false), ("o3", false), ("gpt-audio-1.5", false),
    ])
    func `only modern models with tools move`(model: String, moves: Bool) {
        let openAI = LLM.Provider.openAI(apiKey: "test")
        #expect(conversation(model).original.request(for: openAI).needsResponses(from: openAI) == moves)
        #expect(!conversation(model, tools: false).original.request(for: openAI).needsResponses(from: openAI))
        #expect(!conversation(model).original.request(for: .lmStudio).needsResponses(from: .lmStudio))
    }

    // MARK: - Whole replies

    @Test func `a two turn tool loop`() async throws {
        let transport = try FakeTransport(canned("responses_gpt-5.5_turn1.json"), canned("responses_gpt-5.5_turn2.json"))
        let llm = await llm(transport)

        let first = try await llm.original.chat(conversation: conversation())
        let call = try #require(first.toolCalls.first)
        #expect(call.function.name == "get_weather")
        #expect(first.text == nil)
        #expect(first.thinking?.isEmpty == false)
        #expect(first.conversation.messages.last?.tool_calls == first.toolCalls)
        #expect(first.rawResponse.choices?.first?.finish_reason == "tool_calls")
        #expect(first.rawResponse.choices?.first?.message.tool_calls == first.toolCalls)
        #expect(first.rawResponse.object == .chatCompletion)
        #expect(first.rawResponse.usage.prompt_tokens == 89)
        #expect(first.rawResponse.usage.total_tokens == first.rawResponse.usage.completion_tokens.map { $0 + 89 })

        let second = try await llm.original.chat(conversation: first.conversation.addingToolResultMessage(toolCallId: call.id, content: "18C, rain"))
        #expect(second.text?.isEmpty == false)
        #expect(second.rawResponse.choices?.first?.finish_reason == "stop")

        #expect(transport.requests.allSatisfy { $0.url?.absoluteString == "https://api.openai.com/v1/responses" })
        #expect(transport.requests.first?.value(forHTTPHeaderField: "Authorization") == "Bearer test")
        let bodies = try transport.bodies()
        #expect(bodies[0]["instructions"] == .string("Be brief."))
        #expect(bodies[0]["reasoning"] == .object(["effort": .string("high"), "summary": .string("auto")]))
        #expect(bodies[0]["max_output_tokens"] == nil)
        #expect(bodies[0]["stream"] == nil)
        let arguments = try #require(String(data: JSONEncoder().encode(call.function.arguments), encoding: .utf8))
        #expect(try bodies[1]["input"] == parsed("""
        [{"role":"user","content":[{"type":"input_text","text":"Weather in Paris?"}]},
         {"type":"function_call","call_id":"\(call.id)","name":"get_weather","arguments":\(arguments)},
         {"type":"function_call_output","call_id":"\(call.id)","output":"18C, rain"}]
        """))
    }

    /// Summaries can need organization verification, so callers who didn't ask to reason don't request them.
    @Test func `direct inference asks for no summary`() async throws {
        let transport = try FakeTransport(canned("responses_gpt-5.5_turn2.json"))
        _ = try await llm(transport).original.chat(conversation: conversation(inference: .direct))
        #expect(try transport.bodies()[0]["reasoning"] == nil)
    }

    @Test func `a system message later in the history keeps its place`() async throws {
        let transport = try FakeTransport(canned("responses_gpt-5.5_turn2.json"))
        var history = conversation()
        history.messages.append(API.ChatMessage(content: "Use Celsius.", role: .system))
        _ = try await llm(transport).original.chat(conversation: history)
        #expect(try transport.bodies()[0]["input"] == parsed("""
        [{"role":"user","content":[{"type":"input_text","text":"Weather in Paris?"}]},
         {"role":"system","content":"Use Celsius."}]
        """))
    }

    /// Chat Completions answers with empty text here, and callers rely on getting a response.
    @Test func `running out of tokens while reasoning returns empty text`() async throws {
        let body = #"{"model":"m","status":"incomplete","incomplete_details":{"reason":"max_output_tokens"},"output":[{"type":"reasoning","summary":[]}]}"#
        let response = try await llm(FakeTransport(.init(body: body))).original.chat(conversation: conversation())
        #expect(response.text == "")
        #expect(response.rawResponse.choices?.first?.finish_reason == "length")
    }

    @Test func `a refusal throws as it always has`() async {
        let body = #"{"model":"m","status":"completed","output":[{"type":"message","content":[{"type":"refusal","refusal":"No."}]}]}"#
        await #expect {
            _ = try await llm(FakeTransport(.init(body: body))).original.chat(conversation: conversation())
        } throws: { error in
            guard case LLM.LLMError.parseResponse = error else { return false }
            return true
        }
    }

    // MARK: - Streams

    @Test func `a streamed reply yields thinking, tool calls and the final response`() async throws {
        let transport = try FakeTransport(canned("responses_gpt-5.5_turn1_stream.txt"), canned("responses_gpt-5.5_turn2_stream.txt"))
        let llm = await llm(transport)
        let first = try await collect(llm.original.streamChat(conversation: conversation()))
        let completed = try #require(first.completed)
        #expect(!first.thinking.isEmpty)
        #expect(first.thinking == completed.thinking)
        #expect(first.tools > 1)
        #expect(completed.toolCalls.count == 1)
        #expect(completed.rawResponse.usage.prompt_tokens == 89)

        let next = completed.conversation.addingToolResultMessage(toolCallId: completed.toolCalls[0].id, content: "18C, rain")
        let second = try await collect(llm.original.streamChat(conversation: next))
        #expect(!second.text.isEmpty)
        #expect(second.text == second.completed?.text)
        #expect(second.completed?.conversation.messages.last?.textContent == second.text)
        #expect(try transport.bodies().allSatisfy { $0["stream"] == .bool(true) })
    }

    // MARK: - Errors keep their old types

    @Test(arguments: [false, true])
    func `an HTTP error is a bad response code`(streaming: Bool) async {
        let transport = FakeTransport(.init(status: 400, body: #"{"error":{"message":"Nope"}}"#))
        await #expect {
            let llm = await llm(transport)
            if streaming {
                _ = try await collect(llm.original.streamChat(conversation: conversation()))
            } else {
                _ = try await llm.original.chat(conversation: conversation())
            }
        } throws: { error in
            guard case API.OpenAIError.badResponseCode(400) = error else { return false }
            return true
        }
    }

    @Test func `an error inside a reply is a provider error`() async {
        let transport = FakeTransport(.init(body: #"{"status":"failed","error":{"code":"server_error","message":"Boom"}}"#))
        await #expect {
            _ = try await llm(transport).original.chat(conversation: conversation())
        } throws: { error in
            guard case API.OpenAIError.providerError(code: "server_error", message: "Boom") = error else { return false }
            return true
        }
    }

    @Test(arguments: [false, true])
    func `a network failure is passed on`(streaming: Bool) async {
        let transport = FakeTransport(.init(body: "", failure: URLError(.networkConnectionLost)))
        await #expect {
            let llm = await llm(transport)
            if streaming {
                _ = try await collect(llm.original.streamChat(conversation: conversation()))
            } else {
                _ = try await llm.original.chat(conversation: conversation())
            }
        } throws: { ($0 as? URLError)?.code == .networkConnectionLost }
    }

    @Test func `a stream that stops early throws instead of looking complete`() async {
        let transport = FakeTransport(.init(body: #"data: {"type":"response.created","response":{}}"# + "\n\n"))
        await #expect(throws: API.OpenAIError.self) {
            _ = try await collect(llm(transport).original.streamChat(conversation: conversation()))
        }
    }

    @Test func `rate limits adapt from the reply's headers`() async throws {
        var reply = try canned("responses_gpt-5.5_turn2.json")
        reply.headers = ["x-ratelimit-limit-requests": "777", "x-ratelimit-limit-tokens": "888888"]
        let llm = await llm(FakeTransport(reply))
        _ = try await llm.original.chat(conversation: conversation())
        #expect(await llm.chatRateLimiter.maxRequests == 777)
    }
}
