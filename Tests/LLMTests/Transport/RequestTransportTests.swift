//
//  RequestTransportTests.swift
//  LLMTests
//
//  Non-streaming behaviour from request to response, through the LLM actor.
//

#if !canImport(FoundationNetworking)
    import Foundation
    @testable import LLM
    import Testing

    @Suite("Requests end to end")
    struct RequestTransportTests {
        private static let conversation = LLM.Conversation(systemPrompt: "S").addingUserMessage("Hello")
        private static let oneShot = LLM.ChatConfiguration(systemPrompt: "S", user: "U", modelType: .fast, inference: .direct)

        private func reply(to body: String) async throws -> LLM.ConversationResponse {
            let server = StubServer(body: body)
            return try await LLM(provider: .other(server.url, apiKey: nil)).original.chat(conversation: Self.conversation)
        }

        @Test func `recorded Mistral reply separates thinking from text`() async throws {
            let response = try await reply(to: fixture("recorded/mistral-large-4_whole.json"))
            #expect(response.text == "17 × 23 = **391**")
            #expect(response.thinking?.hasPrefix("The user is asking for the product") == true)
            #expect(response.conversation.messages.last?.textContent == response.text)
        }

        @Test func `all text blocks are joined`() async throws {
            let body = """
            {"id":"m","model":"claude","usage":{"input_tokens":1,"output_tokens":1},"content":[
            {"type":"text","text":"One. "},{"type":"server_tool_use","id":"s","name":"web_search","input":{"q":"x"}},
            {"type":"web_search_tool_result","tool_use_id":"s","content":[{"type":"web_search_result","url":"u"}]},
            {"type":"text","text":"Two."}]}
            """
            let server = StubServer(body: body)
            let llm = LLM(provider: .anthropic(apiKey: "test", baseURL: server.url))

            let response = try await llm.original.chat(conversation: Self.conversation)
            #expect(response.text == "One. Two.")
            #expect(response.rawResponse.content?.map(\.type) == [.text, .unknown, .unknown, .text])

            let text: String = try await llm.original.chat(configuration: Self.oneShot)
            #expect(text == "One. Two.")
        }

        @Test func `a reply without usage or with an unfamiliar object type decodes`() async throws {
            let body = #"{"object":"chat.completion.v2","model":"m","choices":[{"index":0,"message":{"role":"assistant","content":"Hi"}}]}"#
            let response = try await reply(to: body)
            #expect(response.text == "Hi")
            #expect(response.rawResponse.object == nil)
            #expect(response.rawResponse.usage.total_tokens == nil)
        }

        @Test func `an error inside a successful response is thrown`() async throws {
            do {
                _ = try await reply(to: #"{"error":{"code":"quota","message":"Out of credit"}}"#)
                Issue.record("Expected an error")
            } catch let LLM.OpenAICompatibleAPI.OpenAIError.providerError(code, message) {
                #expect(code == "quota")
                #expect(message == "Out of credit")
            }
        }

        /// Tolerant decoding must not turn an unrelated body into an empty reply.
        @Test func `a body that is not a completion is an error`() async throws {
            let server = StubServer(body: #"{"detail":"nope"}"#)
            let llm = LLM(provider: .other(server.url, apiKey: nil))
            await #expect(throws: (any Error).self) {
                let _: LLM.OpenAICompatibleAPI.ChatCompletionResponse = try await llm.original.chat(configuration: Self.oneShot)
            }
        }

        @Test func `the timeout reaches every kind of request`() async {
            let server = StubServer(body: "{}")
            let llm = LLM(provider: .other(server.url, apiKey: nil), timeout: 7)
            _ = try? await llm.original.chat(conversation: Self.conversation)
            _ = try? await llm.embedding(input: "x")
            _ = try? await record(llm.original.streamChat(conversation: Self.conversation))
            #expect(server.requests.map(\.timeoutInterval) == [7, 7, 7])
        }
    }
#endif
