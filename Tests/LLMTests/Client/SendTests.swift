//
//  SendTests.swift
//  LLMTests
//
//  The public `send` and `stream`: which API they choose, and how they fail.
//

import Foundation
@testable import LLM
import Testing
#if canImport(FoundationNetworking)
    import FoundationNetworking
#endif

@Suite("send and stream")
struct SendTests {
    private func client(_ provider: LLM.Provider, _ transport: any Transport, limiter: LLM.RateLimiter? = nil) async -> LLM {
        let llm = LLM(provider: provider, chatLimiter: limiter)
        await llm.use(transport)
        return llm
    }

    private let server = LLM.Provider.other(URL(string: "http://example.test/")!, apiKey: nil)
    private let request = LLM.Request(model: "m", user: "Hi")
    private let hello = """
    data: {"model":"m","choices":[{"index":0,"delta":{"content":"Hello"},"finish_reason":"stop"}]}

    data: [DONE]


    """

    private func error(_ body: () async throws -> Void) async -> (any Error)? {
        do {
            try await body()
            return nil
        } catch {
            return error
        }
    }

    // MARK: - Choosing an API

    @Test(arguments: [
        (LLM.Provider.anthropic(apiKey: "k"), nil, "https://api.anthropic.com/v1/messages", "messages_claude-opus-5-5_turn1_stream.txt"),
        (.openAI(apiKey: "k"), nil, "https://api.openai.com/v1/responses", "responses_gpt-5.5_turn1_stream.txt"),
        (.openRouter(apiKey: "k"), nil, "https://openrouter.ai/api/v1/chat/completions", "chat_google_gemini-4-argon_turn1_stream.txt"),
        (.mistral(apiKey: "k"), nil, "https://api.mistral.ai/v1/chat/completions", "chat_mistral-5-flash_turn1_stream.txt"),
        (.localhost(port: 8080), nil, "http://localhost:8080/v1/chat/completions", "chat_qwen4-35b-a3b_turn1_stream.txt"),
        (.localhost(port: 8080), .responses, "http://localhost:8080/v1/responses", "responses_gpt-5.5_turn1_stream.txt"),
        (.localhost(port: 8080), .messages, "http://localhost:8080/v1/messages", "messages_claude-opus-5-5_turn1_stream.txt"),
    ] as [(LLM.Provider, LLM.Wire?, String, String)])
    func `each provider gets its own API unless told otherwise`(
        provider: LLM.Provider, wire: LLM.Wire?, url: String, fixture: String,
    ) async throws {
        let transport = try FakeTransport(.init(body: recording(fixture)))
        var request = request
        request.wire = wire
        let response = try await client(provider, transport).send(request)
        #expect(response.toolCalls.count == 1)
        #expect(transport.requests.first?.url?.absoluteString == url)
        #expect(try transport.bodies().first?["stream"] == .bool(true), "Data has to keep arriving while the model thinks")
        let version = transport.requests.first?.value(forHTTPHeaderField: "anthropic-version")
        #expect(version == (url.hasSuffix("messages") ? "2023-06-01" : nil))
    }

    @Test func `each provider's dialect is used`() throws {
        var request = request
        request.effort = .low
        request.wire = .chatCompletions
        request.maxOutputTokens = 5
        for (provider, field) in [
            (LLM.Provider.openRouter(apiKey: "k"), "reasoning"), (.mistral(apiKey: "k"), "reasoning_effort"),
            (.openAI(apiKey: "k"), "max_completion_tokens"), (server, "reasoning_effort"),
        ] {
            #expect(try JSONDecoder().decode(JSONValue.self, from: LLM.body(for: request, provider: provider))[field] != nil)
        }
    }

    // MARK: - Events

    @Test func `a stream ends with the complete response`() async throws {
        var events: [LLM.Event] = []
        for try await event in await client(server, FakeTransport(.init(body: hello))).stream(request) {
            events.append(event)
        }
        #expect(events.count == 2)
        #expect(events.first == .text("Hello"))
        guard case let .completed(response) = events.last else {
            Issue.record("Not completed")
            return
        }
        #expect(response.text == "Hello")
        #expect(response.stopReason == .endTurn)
    }

    // MARK: - Failures

    @Test func `a provider's refusal of the request keeps its own words`() async {
        let transport = FakeTransport(.init(status: 400, body: #"{"error":{"message":"Unknown model m"}}"#))
        let error = await error { _ = try await client(server, transport).send(request) } as? LLM.APIError
        #expect(error?.kind == .invalidRequest)
        #expect(error?.message == "Unknown model m")
    }

    @Test(arguments: [false, true])
    func `network failures are APIErrors`(midStream: Bool) async {
        let failure = URLError(.networkConnectionLost)
        let transport: any Transport = midStream
            ? FakeTransport(.init(body: #"data: {"choices":[{"delta":{"content":"H"}}]}"# + "\n\n", failure: failure))
            : FakeTransport()
        let llm = await client(server, transport)
        let sending = await error { _ = try await llm.send(request) } as? LLM.APIError
        #expect(sending?.kind == .transport)
        #expect(sending?.isRetryable == true)
        #expect(sending?.message.isEmpty == false)
    }

    @Test func `a stream passes failures on`() async {
        let llm = await client(server, FakeTransport())
        let error = await error { for try await _ in llm.stream(request) {} } as? LLM.APIError
        #expect(error?.kind == .transport)
    }

    @Test func `a reply that breaks off isn't passed off as complete`() async {
        let transport = FakeTransport(.init(body: #"data: {"choices":[{"delta":{"content":"H"}}]}"# + "\n\n"))
        let error = await error { _ = try await client(server, transport).send(request) } as? LLM.APIError
        #expect(error?.kind == .transport)
    }

    @Test func `a value JSON can't hold is an invalid request`() async {
        var request = request
        request.temperature = .nan
        let transport = FakeTransport()
        let error = await error { _ = try await client(server, transport).send(request) } as? LLM.APIError
        #expect(error?.kind == .invalidRequest)
        #expect(transport.requests.isEmpty)
    }

    // MARK: - Cancellation

    @Test(.timeLimit(.minutes(1))) func `cancelling a send surfaces as cancellation`() async {
        let transport = HangingTransport()
        let llm = await client(server, transport)
        let task = Task { try await llm.send(request) }
        await transport.started.wait()
        task.cancel()
        let error = await error { _ = try await task.value }
        #expect(error is CancellationError)
        await transport.stopped.wait()
    }

    @Test(.timeLimit(.minutes(1))) func `dropping a stream cancels the request`() async throws {
        let transport = HangingTransport()
        let llm = await client(server, transport)
        for try await _ in llm.stream(request) {
            break
        }
        await transport.stopped.wait()
    }

    // MARK: - Rate limits

    @Test(.timeLimit(.minutes(1))) func `a request waits for the rate limiter`() async throws {
        let limiter = LLM.RateLimiter(maxRequests: 1, interval: 600)
        let transport = FakeTransport(.init(body: hello), .init(body: hello))
        let llm = await client(server, transport, limiter: limiter)
        _ = try await llm.send(request)
        let second = Task { try await llm.send(request) }
        try await Task.sleep(for: .milliseconds(200))
        #expect(transport.requests.count == 1)
        second.cancel()
        #expect(await error { _ = try await second.value } is CancellationError)
    }
}

/// Sends one delta and then nothing, until it is cancelled.
private final class HangingTransport: Transport {
    let started = Signal()
    let stopped = Signal()

    func data(for _: URLRequest) async throws -> (HTTPReply, Data) {
        throw URLError(.unsupportedURL)
    }

    func lines(for _: URLRequest) async throws -> (HTTPReply, AsyncThrowingStream<String, any Error>) {
        let (stream, continuation) = AsyncThrowingStream.makeStream(of: String.self)
        continuation.onTermination = { _ in self.stopped.fire() }
        continuation.yield(#"data: {"choices":[{"delta":{"content":"H"}}]}"#)
        continuation.yield("")
        started.fire()
        return (HTTPReply(status: 200, headers: [:]), stream)
    }
}

/// Something that happens once and can be waited for, before or after.
private struct Signal {
    private let stream: AsyncStream<Void>
    private let continuation: AsyncStream<Void>.Continuation

    init() {
        (stream, continuation) = AsyncStream.makeStream()
    }

    func fire() {
        continuation.finish()
    }

    func wait() async {
        for await _ in stream {}
    }
}
