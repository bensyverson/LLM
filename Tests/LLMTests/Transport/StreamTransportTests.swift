//
//  StreamTransportTests.swift
//  LLMTests
//
//  Streaming behaviour from request to final event, through the LLM actor.
//

#if !canImport(FoundationNetworking)
    import Foundation
    @testable import LLM
    import Testing

    @Suite("Streaming end to end")
    struct StreamTransportTests {
        private static let conversation = LLM.Conversation(systemPrompt: "S").addingUserMessage("What is 17*23?")

        private func stream(from server: StubServer) async -> AsyncThrowingStream<LLM.StreamEvent, Error> {
            await LLM(provider: .other(server.url, apiKey: nil)).original.streamChat(conversation: Self.conversation)
        }

        private func chunk(_ delta: String) -> String {
            #"data: {"id":"1","model":"m","choices":[{"index":0,"delta":\#(delta)}]}"# + "\n\n"
        }

        // MARK: - Mistral

        @Test func `recorded Mistral stream that switches from arrays to strings keeps all text`() async throws {
            let server = try StubServer(body: fixture("recorded/mistral-5-flash_stream.txt"))
            let result = try await record(stream(from: server))

            #expect(result.text == "17 × 23 = **391**.")
            #expect(result.thinking.hasPrefix("Vibe will respond with simple arithmetic"))
            #expect(result.thinking.hasSuffix("sum391). Respond."))
            #expect(result.completed?.text == result.text)
            #expect(result.completed?.thinking == result.thinking)
            #expect(result.completed?.warnings == [])
        }

        @Test func `recorded Mistral flagship stream yields text and thinking`() async throws {
            let server = try StubServer(body: fixture("recorded/mistral-large-4_stream.txt"))
            let result = try await record(stream(from: server))

            #expect(result.text.contains("391"))
            #expect(!result.thinking.isEmpty)
            #expect(result.completed?.text == result.text)
            #expect(result.completed?.conversation.messages.last?.textContent == result.text)
        }

        @Test func `parts within one chunk are emitted in order`() async throws {
            let delta = #"{"content":[{"type":"thinking","thinking":[{"type":"text","text":"Hmm"}]},{"type":"text","text":"Hi"}]}"#
            let result = try await record(stream(from: StubServer(chunks: [chunk(delta), "data: [DONE]\n\n"])))
            #expect(result.events == ["thinking", "text", "completed"])
        }

        @Test func `one chunk over several data lines is read by either API`() async throws {
            let split = "data: {\"choices\":[{\"index\":0,\ndata: \"delta\":{\"content\":\"Hi\"},\"finish_reason\":\"stop\"}]}\n\n"
            let result = try await record(stream(from: StubServer(chunks: [split, "data: [DONE]\n\n"])))
            #expect(result.text == "Hi")
            #expect(result.completed?.warnings == [])

            let server = StubServer(chunks: [split, "data: [DONE]\n\n"])
            let response = try await LLM(provider: .other(server.url, apiKey: nil)).send(.init(model: "m", user: "Hi"))
            #expect(response.text == "Hi")
            #expect(response.warnings == [])
        }

        // MARK: - Images

        @Test func `streaming says so when images became text, as a whole reply does`() async throws {
            var conversation = LLM.Conversation(systemPrompt: "S").addingUserMessage([
                .text("What is this?"), .image(data: Data([0xFF, 0xD8]), mediaType: "image/jpeg"),
            ])
            conversation.configuration.model = .gpt35turbo
            let server = StubServer(chunks: [chunk(#"{"content":"A cat"}"#), "data: [DONE]\n\n"])
            let result = try await record(
                LLM(provider: .other(server.url, apiKey: nil)).original.streamChat(conversation: conversation),
            )
            #expect(result.completed?.warnings == [
                "Images were converted to text descriptions because gpt-3.5-turbo does not support vision.",
            ])
        }

        // MARK: - Unknown shapes

        @Test func `an unrecognized content part warns and keeps the rest`() async throws {
            let delta = #"{"content":[{"type":"hologram","x":1},{"type":"text","text":"Hi"}]}"#
            let result = try await record(stream(from: StubServer(chunks: [chunk(delta), chunk(delta), "data: [DONE]\n\n"])))
            #expect(result.text == "HiHi")
            #expect(result.completed?.warnings.count == 1, "Repeated shapes warn once")
            #expect(result.completed?.warnings.first?.contains("hologram") == true)
        }

        @Test func `one malformed field does not discard the others`() async throws {
            let delta = #"{"content":"Hi","reasoning_content":{"odd":true}}"#
            let result = try await record(stream(from: StubServer(chunks: [chunk(delta)])))
            #expect(result.text == "Hi")
            #expect(result.completed?.warnings.first?.contains("reasoning_content") == true)
        }

        @Test func `a chunk that is not JSON warns and the stream goes on`() async throws {
            let result = try await record(stream(from: StubServer(chunks: ["data: {oops\n\n", chunk(#"{"content":"Hi"}"#), "data: [DONE]\n\n"])))
            #expect(result.text == "Hi")
            #expect(result.completed?.warnings.count == 1)
        }

        // MARK: - Errors

        @Test func `a mid-stream error from an OpenAI compatible provider is thrown`() async throws {
            let error = #"data: {"id":"1","error":{"code":502,"message":"Upstream died"},"choices":[{"index":0,"delta":{"content":""},"finish_reason":"error"}]}"#
            let server = StubServer(chunks: [chunk(#"{"content":"Par"}"#), error + "\n\n"])
            do {
                _ = try await record(stream(from: server))
                Issue.record("Expected the stream to throw")
            } catch let LLM.OpenAICompatibleAPI.OpenAIError.providerError(code, message) {
                #expect(code == "502")
                #expect(message == "Upstream died")
            }
        }

        @Test func `a mid-stream Anthropic error is thrown`() async throws {
            let server = StubServer(chunks: [
                "event: content_block_delta\n",
                #"data: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"Par"}}"# + "\n\n",
                "event: error\n",
                #"data: {"type":"error","error":{"type":"overloaded_error","message":"Overloaded"}}"# + "\n\n",
            ])
            let llm = LLM(provider: .anthropic(apiKey: "test", baseURL: server.url))
            do {
                _ = try await record(llm.original.streamChat(conversation: Self.conversation))
                Issue.record("Expected the stream to throw")
            } catch let LLM.OpenAICompatibleAPI.OpenAIError.providerError(code, message) {
                #expect(code == "overloaded_error")
                #expect(message == "Overloaded")
            }
        }

        // MARK: - Delivery and cancellation

        /// Foundation's `AsyncBytes.lines` drops blank lines, which are what separate
        /// events, so OpenAI-style streams used to arrive all at once at the end.
        @Test func `an event is delivered while the connection is still open`() async throws {
            let server = StubServer(chunks: [chunk(#"{"content":"Hi"}"#)], finishes: false)
            let events = await stream(from: server)
            let first = try await withTimeLimit {
                var iterator = events.makeAsyncIterator()
                return try await iterator.next()
            }
            guard case let .textDelta(text) = first else {
                Issue.record("Expected a text delta, got \(String(describing: first))")
                return
            }
            #expect(text == "Hi")
        }

        @Test func `abandoning a stream cancels its request`() async throws {
            let server = StubServer(chunks: [chunk(#"{"content":"Hi"}"#)], finishes: false)
            do {
                let events = await stream(from: server)
                try await withTimeLimit {
                    for try await _ in events {
                        break
                    }
                }
            }
            try await withTimeLimit {
                while !server.wasStopped {
                    try await Task.sleep(for: .milliseconds(5))
                }
            }
            #expect(server.wasStopped)
        }
    }
#endif
