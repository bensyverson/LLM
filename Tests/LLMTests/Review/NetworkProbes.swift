//
//  NetworkProbes.swift
//  LLMTests
//
//  A reviewer's probes of how requests travel, fail, stop and get throttled.
//  They use plain sockets, so the same ones run on macOS and Linux.
//

import Foundation
@testable import LLM
import Synchronization
import Testing
#if canImport(FoundationNetworking)
    import FoundationNetworking
#endif
#if canImport(Glibc)
    import Glibc
#else
    import Darwin
#endif

// MARK: - A server

/// Answers real connections on this machine with whatever a probe writes.
private final class ProbeServer: Sendable {
    /// One accepted connection.
    struct Connection {
        let socket: Int32

        /// Returns false once the other side has gone.
        @discardableResult
        func write(_ text: String) -> Bool {
            let bytes = Array(text.utf8)
            #if canImport(Glibc)
                let flags = Int32(MSG_NOSIGNAL)
            #else
                let flags: Int32 = 0
            #endif
            return send(socket, bytes, bytes.count, flags) == bytes.count
        }

        /// Blocks until the other side closes, for at most `seconds`.
        func waitForClose(seconds: Int) -> Bool {
            var limit = timeval(tv_sec: .init(seconds), tv_usec: 0)
            setsockopt(socket, SOL_SOCKET, SO_RCVTIMEO, &limit, socklen_t(MemoryLayout<timeval>.size))
            var byte: UInt8 = 0
            return recv(socket, &byte, 1, 0) == 0
        }
    }

    let port: Int
    private let received = Mutex<[String]>([])
    private let state = State()

    /// What the listening thread shares with the server, and may outlive it with.
    private final class State: Sendable {
        let isStopping = Atomic(false)
        let closed = DispatchSemaphore(value: 0)
    }

    var url: URL {
        URL(string: "http://127.0.0.1:\(port)/")!
    }

    /// The requests so far, headers and body.
    var requests: [String] {
        received.withLock { $0 }
    }

    init(_ answer: @escaping @Sendable (Connection) -> Void) {
        let descriptor = Self.makeSocket()
        var address = Self.address(port: 0)
        var size = socklen_t(MemoryLayout<sockaddr_in>.size)
        withUnsafeMutablePointer(to: &address) { pointer in
            pointer.withMemoryRebound(to: sockaddr.self, capacity: 1) { generic in
                precondition(bind(descriptor, generic, size) == 0)
                precondition(listen(descriptor, 128) == 0)
                precondition(getsockname(descriptor, generic, &size) == 0)
            }
        }
        port = Int(UInt16(bigEndian: address.sin_port))
        Thread.detachNewThread { [weak self, state] in
            // Only this thread closes the listener. Closed from another one, its number could already
            // belong to another test's server, whose connections this loop would then take.
            defer {
                close(descriptor)
                state.closed.signal()
            }
            while true {
                let socket = accept(descriptor, nil, nil)
                guard socket >= 0 else { return }
                guard !state.isStopping.load(ordering: .acquiring) else {
                    close(socket)
                    return
                }
                #if !canImport(Glibc)
                    var on: Int32 = 1
                    setsockopt(socket, SOL_SOCKET, SO_NOSIGPIPE, &on, socklen_t(MemoryLayout<Int32>.size))
                #endif
                Thread.detachNewThread { [weak self] in
                    if let request = Self.read(socket) {
                        self?.received.withLock { $0.append(request) }
                        answer(Connection(socket: socket))
                    }
                    close(socket)
                }
            }
        }
    }

    deinit {
        stop()
    }

    /// Stops answering, and returns once the port is free.
    ///
    /// Call this at the end of a test, in a `defer`. Otherwise Swift may release the server as soon as its
    /// address has been read, before anything has connected.
    func stop() {
        guard !state.isStopping.exchange(true, ordering: .acquiringAndReleasing) else { return }
        // A connection of our own wakes the thread on every platform, which shutting the socket down doesn't.
        let waker = Self.makeSocket()
        var address = Self.address(port: in_port_t(port).bigEndian)
        withUnsafePointer(to: &address) { pointer in
            pointer.withMemoryRebound(to: sockaddr.self, capacity: 1) { generic in
                _ = connect(waker, generic, socklen_t(MemoryLayout<sockaddr_in>.size))
            }
        }
        state.closed.wait()
        close(waker)
    }

    private static func makeSocket() -> Int32 {
        #if canImport(Glibc)
            socket(AF_INET, Int32(SOCK_STREAM.rawValue), 0)
        #else
            socket(AF_INET, SOCK_STREAM, 0)
        #endif
    }

    private static func address(port: in_port_t) -> sockaddr_in {
        var address = sockaddr_in()
        address.sin_family = sa_family_t(AF_INET)
        address.sin_addr.s_addr = inet_addr("127.0.0.1")
        address.sin_port = port
        return address
    }

    private static func read(_ socket: Int32) -> String? {
        var bytes: [UInt8] = []
        var buffer = [UInt8](repeating: 0, count: 65536)
        while true {
            let count = recv(socket, &buffer, buffer.count, 0)
            guard count > 0 else { return nil }
            bytes += buffer[..<count]
            let text = String(decoding: bytes, as: UTF8.self)
            guard let end = text.range(of: "\r\n\r\n") else { continue }
            let length = text[..<end.lowerBound].split(separator: "\r\n")
                .first { $0.lowercased().hasPrefix("content-length:") }
                .flatMap { Int($0.dropFirst(15).trimmingCharacters(in: .whitespaces)) } ?? 0
            if text[end.upperBound...].utf8.count >= length {
                return text
            }
        }
    }
}

private let head = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n"

private func chunk(_ text: String, finish: String? = nil) -> String {
    let reason = finish.map { #","finish_reason":"\#($0)""# } ?? ""
    return #"data: {"model":"m","choices":[{"index":0,"delta":{"content":"\#(text)"}\#(reason)}]}"# + "\n\n"
}

private struct TooSlow: Error {}

private func limited<T: Sendable>(_ limit: Duration = .seconds(10), _ work: @escaping @Sendable () async throws -> T) async throws -> T {
    try await withThrowingTaskGroup(of: T.self) { group in
        group.addTask { try await work() }
        group.addTask {
            try await Task.sleep(for: limit)
            throw TooSlow()
        }
        defer { group.cancelAll() }
        guard let first = try await group.next() else { throw TooSlow() }
        return first
    }
}

private func failure(_ work: () async throws -> some Any) async -> (any Error)? {
    do {
        _ = try await work()
        return nil
    } catch {
        return error
    }
}

private let hello = LLM.Request(model: "m", user: "Hi")

private func fake(_ replies: FakeTransport.Canned..., provider: LLM.Provider = .other(URL(string: "http://x.test/")!, apiKey: nil)) async -> LLM {
    let llm = LLM(provider: provider)
    await llm.use(QueueTransport(replies))
    return llm
}

private final class QueueTransport: Transport {
    private let replies: Mutex<[FakeTransport.Canned]>

    init(_ replies: [FakeTransport.Canned]) {
        self.replies = Mutex(replies)
    }

    func data(for request: URLRequest) async throws -> (HTTPReply, Data) {
        try await FakeTransport(next()).data(for: request)
    }

    func lines(for request: URLRequest) async throws -> (HTTPReply, AsyncThrowingStream<String, any Error>) {
        try await FakeTransport(next()).lines(for: request)
    }

    private func next() -> FakeTransport.Canned {
        replies.withLock { $0.removeFirst() }
    }
}

/// One way of reaching the network, in either API, whole or streamed.
private enum Call: CaseIterable {
    case send, models, chat, streamConversation, embedding

    var streams: Bool {
        self == .send || self == .streamConversation
    }

    /// A successful reply's body.
    var reply: String {
        switch self {
        case .send, .streamConversation: chunk("x", finish: "stop") + "data: [DONE]\n\n"
        case .models: #"{"data":[{"id":"m"}]}"#
        case .chat: #"{"choices":[{"index":0,"message":{"role":"assistant","content":"x"},"finish_reason":"stop"}]}"#
        case .embedding: #"{"object":"list","model":"m","data":[{"object":"embedding","index":0,"embedding":[1]}],"usage":{"prompt_tokens":1,"total_tokens":1}}"#
        }
    }

    func run(_ llm: LLM) async throws {
        switch self {
        case .send: _ = try await llm.send(hello)
        case .models: _ = try await llm.models()
        case .chat: _ = try await llm.original.startConversation(systemPrompt: "", userMessage: "Hi")
        case .streamConversation: for try await _ in await llm.original.streamConversation(systemPrompt: "", userMessage: "Hi") {}
        case .embedding: _ = try await llm.embedding(input: "x")
        }
    }
}

// MARK: - Failures

@Suite("Review: failures", .timeLimit(.minutes(1)))
struct FailureProbes {
    @Test func `Retry-After can be a date`() async {
        let formatter = DateFormatter()
        formatter.locale = Locale(identifier: "en_US_POSIX")
        formatter.timeZone = TimeZone(identifier: "GMT")
        formatter.dateFormat = "EEE, dd MMM yyyy HH:mm:ss 'GMT'"
        let date = formatter.string(from: Date().addingTimeInterval(30))
        let llm = await fake(.init(status: 429, headers: ["Retry-After": date], body: "{}"))
        let error = await failure { try await llm.send(hello) } as? LLM.APIError
        #expect(error?.retryAfter.map { $0 > .seconds(20) && $0 <= .seconds(30) } == true, "\(String(describing: error?.retryAfter))")
    }

    @Test(arguments: ["nan", "inf", "1e300"]) func `an absurd Retry-After doesn't crash`(value: String) async {
        await #expect(processExitsWith: .success) { [value] in
            _ = LLM.APIError(reply: HTTPReply(status: 429, headers: ["retry-after": value]), body: Data())
        }
    }

    @Test func `a refusal whose body breaks off is still a refusal`() async {
        let llm = await fake(.init(status: 401, body: #"{"error":{"message":"Bad key"}}"#, failure: URLError(.networkConnectionLost)))
        let error = await failure { try await llm.send(hello) } as? LLM.APIError
        #expect(error?.status == 401)
        #expect(error?.kind == .unauthorized)
        #expect(error?.message == "Bad key")
        #expect(error?.isRetryable == false)
    }

    @Test func `cancelling while an error body arrives is cancellation`() async throws {
        let server = ProbeServer { connection in
            connection.write("HTTP/1.1 500 Oops\r\nConnection: close\r\n\r\n{\"error\":\n")
            _ = connection.waitForClose(seconds: 8)
        }
        defer { server.stop() }
        let task = Task { try await LLM(provider: .other(server.url, apiKey: nil)).send(hello) }
        try await Task.sleep(for: .milliseconds(500))
        task.cancel()
        let error = await failure { try await task.value }
        #expect(error is CancellationError, "\(String(describing: error))")
    }

    @Test(arguments: [
        #"{"error":"Unexpected endpoint or method. (POST /v1/chat/completions)"}"#,
        "{\n  \"error\": {\"message\": \"Unexpected endpoint\"}\n}\n",
    ]) func `an error sent with status 200 instead of a stream is reported`(body: String) async {
        let llm = await fake(.init(headers: ["content-type": "application/json"], body: body))
        let error = await failure { try await llm.send(hello) } as? LLM.APIError
        #expect(error?.message.hasPrefix("Unexpected endpoint") == true, "\(error?.message ?? "none")")
        #expect(error?.isRetryable == false)
    }

    @Test func `a conversation too long is recognized inside a stream`() async {
        let text = "This endpoint's maximum context length is 8192 tokens. However, you requested about 9000 tokens"
        let llm = await fake(.init(body: #"data: {"error":{"code":400,"message":"\#(text)"}}"# + "\n\n"))
        let error = await failure { try await llm.send(hello) } as? LLM.APIError
        #expect(error?.kind == .contextLength)
    }

    @Test func `an unfamiliar code doesn't hide a familiar type`() async {
        let llm = await fake(.init(body: #"data: {"error":{"code":"engine_hiccup","type":"server_error","message":"Try again"}}"# + "\n\n"))
        let error = await failure { try await llm.send(hello) } as? LLM.APIError
        #expect(error?.kind == .server)
        #expect(error?.providerCode == "engine_hiccup")
    }

    @Test func `a familiar code still comes before the type`() {
        let body = #"{"error":{"code":"context_length_exceeded","type":"invalid_request_error","message":"Too long"}}"#
        #expect(LLM.APIError(reply: HTTPReply(status: 400, headers: [:]), body: Data(body.utf8)).kind == .contextLength)
        let odd = #"{"error":{"code":"odd","type":"rate_limit_error","message":"Slow down"}}"#
        let error = LLM.APIError(reply: HTTPReply(status: 400, headers: [:]), body: Data(odd.utf8))
        #expect(error.kind == .rateLimited)
        #expect(error.providerCode == "odd")
    }

    @Test func `a request timeout can be retried`() {
        #expect(LLM.APIError(reply: HTTPReply(status: 408, headers: [:]), body: Data()).isRetryable)
    }

    @Test func `an ordinary rate limit can be retried, and says when`() {
        let error = LLM.APIError(reply: HTTPReply(status: 429, headers: ["retry-after": "1.5"]), body: Data(#"{"error":{"code":"rate_limit_exceeded","message":"Slow"}}"#.utf8))
        #expect(error.isRetryable)
        #expect(error.retryAfter == .seconds(1.5))
    }

    @Test func `a web page instead of a stream isn't a network failure`() async {
        let llm = await fake(.init(body: "<html>\n\n<p>Sign in</p></html>"))
        let error = await failure { try await llm.send(hello) } as? LLM.APIError
        #expect(error?.kind == .malformedResponse)
        #expect(error?.body?.contains("Sign in") == true)
    }

    @Test func `running out of credit can't be fixed by retrying`() {
        let body = #"{"error":{"message":"You exceeded your current quota","type":"insufficient_quota","param":null,"code":"insufficient_quota"}}"#
        #expect(!LLM.APIError(reply: HTTPReply(status: 429, headers: [:]), body: Data(body.utf8)).isRetryable)
    }

    @Test(arguments: Call.allCases, [false, true]) fileprivate func `white space around a key is ignored`(call: Call, anthropic: Bool) async {
        let server = ProbeServer { $0.write("HTTP/1.1 401 No\r\nContent-Length: 0\r\nConnection: close\r\n\r\n") }
        defer { server.stop() }
        let key = " sk-secret\r\n"
        let llm = LLM(provider: anthropic ? .anthropic(apiKey: key, baseURL: server.url) : .other(server.url, apiKey: key))
        let error = await failure { try await call.run(llm) }
        #expect("\(String(describing: error))".contains("401"))
        let header = anthropic ? "x-api-key: sk-secret\r\n" : "authorization: bearer sk-secret\r\n"
        #expect(server.requests.first?.lowercased().contains(header) == true, "\(server.requests)")
    }

    @Test(arguments: Call.allCases, ["sk-\nsecret", "sk-\u{1}secret", "sk-\r\nX-Evil: secret"])
    fileprivate func `a key that can't be sent stays out of the error`(call: Call, key: String) async {
        let server = ProbeServer { $0.write("HTTP/1.1 401 No\r\nContent-Length: 0\r\nConnection: close\r\n\r\n") }
        defer { server.stop() }
        let error = await failure { try await call.run(LLM(provider: .other(server.url, apiKey: key))) }
        #expect(error != nil)
        #expect(!"\(String(describing: error))".contains("secret"), "\(String(describing: error))")
    }

    @Test func `the original embedding call says why it failed`() async {
        let server = ProbeServer {
            let body = #"{"error":{"message":"Bad key"}}"#
            $0.write("HTTP/1.1 401 No\r\nContent-Length: \(body.utf8.count)\r\nConnection: close\r\n\r\n\(body)")
        }
        defer { server.stop() }
        let error = await failure { try await LLM(provider: .other(server.url, apiKey: "k")).embedding(input: "x") }
        guard case .badResponseCode(401) = error as? LLM.OpenAICompatibleAPI.OpenAIError else {
            Issue.record("\(String(describing: error))")
            return
        }
    }

    @Test func `a refused lookup is reported with its status`() async {
        let server = ProbeServer {
            $0.write("HTTP/1.1 401 No\r\nWWW-Authenticate: Bearer\r\nContent-Length: 7\r\nConnection: close\r\n\r\nBad key")
        }
        defer { server.stop() }
        let error = await failure { try await LLM(provider: .other(server.url, apiKey: "k")).models() } as? LLM.APIError
        #expect(error?.status == 401)
        #expect(error?.message == "Bad key")
    }
}

// MARK: - Streams

@Suite("Review: streams", .timeLimit(.minutes(3)))
struct StreamProbes {
    @Test(.disabled("job Fiq8pN: the first event is lost")) func `a byte order mark doesn't swallow the first event`() async throws {
        let llm = await fake(.init(body: "\u{FEFF}" + chunk("Hello ") + chunk("there", finish: "stop") + "data: [DONE]\n\n"))
        #expect(try await llm.send(hello).text == "Hello there")
    }

    @Test func `the new API reports a reply that breaks off`() async {
        let server = ProbeServer { $0.write(head + chunk("The answer is not")) }
        defer { server.stop() }
        let error = await failure { try await LLM(provider: .other(server.url, apiKey: nil)).send(hello) } as? LLM.APIError
        #expect(error?.kind == .transport)
    }

    /// What the original API says about a reply, and the warnings it came with.
    private func original(_ events: String, anthropic: Bool) async throws -> (text: String?, warnings: [String])? {
        let server = ProbeServer { $0.write(head + events) }
        defer { server.stop() }
        let llm = LLM(provider: anthropic ? .anthropic(apiKey: "k", baseURL: server.url) : .other(server.url, apiKey: nil))
        var result: (String?, [String])?
        for try await event in await llm.original.streamConversation(systemPrompt: "", userMessage: "Hi") {
            if case let .completed(response) = event {
                result = (response.text, response.warnings)
            }
        }
        return result
    }

    private static let anthropicStart = #"data: {"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}"# + "\n\n"
        + #"data: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"The answer is not"}}"# + "\n\n"

    @Test(arguments: [false, true]) func `the original API warns about a reply that breaks off`(anthropic: Bool) async throws {
        let result = try await original(anthropic ? Self.anthropicStart : chunk("The answer is not"), anthropic: anthropic)
        #expect(result?.text == "The answer is not")
        #expect(result?.warnings.count == 1)
        #expect(result?.warnings.first?.contains("may be incomplete") == true)
    }

    private static let finished: [(String, Bool)] = [
        (chunk("The answer is not", finish: "stop"), false),
        (chunk("The answer is not") + "data: [DONE]\n\n", false),
        (chunk("The answer is not") + "data: [DONE]", false),
        (anthropicStart + #"data: {"type":"message_delta","delta":{"stop_reason":"end_turn"}}"# + "\n\n", true),
        (anthropicStart + #"data: {"type":"message_stop"}"# + "\n\n", true),
    ]

    @Test(arguments: finished) func `the original API doesn't warn about a reply that ends`(events: String, anthropic: Bool) async throws {
        let result = try await original(events, anthropic: anthropic)
        #expect(result?.text == "The answer is not")
        #expect(result?.warnings == [])
    }

    @Test(.disabled("job Fiq8pN: an object split over several data lines is lost")) func `odd but legal framing is read`() async throws {
        let body = ": ping\r\n\r\nid: 1\r\nretry: 5\r\nevent:message\r\ndata:{\"model\":\"m\",\r\ndata:\"choices\":[{\"index\":0,\r\n"
            + "data:\"delta\":{\"content\":\"a\"}}]}\r\n\r\n" + chunk("b", finish: "stop").replacingOccurrences(of: "\n", with: "\r\n")
            + "data:[DONE]"
        let server = ProbeServer { $0.write(head + body) }
        defer { server.stop() }
        let response = try await LLM(provider: .other(server.url, apiKey: nil)).send(hello)
        #expect(response.text == "ab", "\(response.warnings)")
    }

    @Test(arguments: Call.allCases) fileprivate func `data that keeps arriving outlasts the timeout`(call: Call) async throws {
        let server = ProbeServer { connection in
            connection.write(call.streams ? head : "HTTP/1.1 200 OK\r\nConnection: close\r\n\r\n")
            for _ in 0 ..< 13 {
                // Without a line break, so that the bytes count and not the lines.
                connection.write(call.streams ? ":" : " ")
                Thread.sleep(forTimeInterval: 0.1)
            }
            connection.write((call.streams ? "\n" : "") + call.reply)
        }
        defer { server.stop() }
        try await call.run(LLM(provider: .other(server.url, apiKey: nil), timeout: 1))
    }

    @Test(arguments: Call.allCases, [false, true]) fileprivate func `silence ends a call`(call: Call, begun: Bool) async {
        let server = ProbeServer { connection in
            if begun {
                connection.write(call.streams ? head + chunk("x") : "HTTP/1.1 200 OK\r\nConnection: close\r\n\r\n{")
            }
            _ = connection.waitForClose(seconds: 20)
        }
        defer { server.stop() }
        let start = ContinuousClock.now
        let error = await failure { try await limited { try await call.run(LLM(provider: .other(server.url, apiKey: nil), timeout: 0.3)) } }
        #expect(error != nil)
        #expect(!(error is TooSlow))
        #expect(start.duration(to: .now) >= .seconds(0.25))
        if let error = error as? LLM.APIError {
            #expect(error.kind == .transport)
        }
        if call == .chat || call == .embedding {
            #expect((error as? URLError)?.code == .timedOut, "\(String(describing: error))")
        }
    }

    @Test func `a server that isn't there fails at once`() async {
        let server = ProbeServer { _ in }
        defer { server.stop() }
        let url = server.url
        server.stop()
        for call in Call.allCases {
            let error = await failure { try await limited { try await call.run(LLM(provider: .other(url, apiKey: nil), timeout: 1000)) } }
            #expect(error != nil)
            #expect(!(error is TooSlow), "\(call)")
            if call == .chat || call == .embedding {
                #expect((error as? URLError)?.code == .cannotConnectToHost, "\(String(describing: error))")
            }
        }
    }

    @Test func `streams waiting for a free connection don't time out`() async {
        let server = ProbeServer { connection in
            connection.write(head)
            for _ in 0 ..< 12 {
                connection.write(chunk("."))
                Thread.sleep(forTimeInterval: 0.1)
            }
            connection.write(chunk("", finish: "stop") + "data: [DONE]\n\n")
        }
        defer { server.stop() }
        let llm = LLM(provider: .other(server.url, apiKey: nil), timeout: 1)
        let failures = await withTaskGroup(of: String?.self) { group in
            for _ in 0 ..< 10 {
                group.addTask { await failure { try await llm.send(hello) }.map { "\($0)" } }
            }
            return await group.reduce(into: [String]()) { $0 += [$1].compactMap(\.self) }
        }
        #expect(failures == [])
    }

    #if canImport(AsyncHTTPClient)
        /// No reply begins until every request has arrived, so a limit on connections would stop them all.
        @Test(arguments: [false, true]) func `many streams run at once`(original: Bool) async {
            let arrived = Mutex(0)
            let server = ProbeServer { connection in
                arrived.withLock { $0 += 1 }
                while arrived.withLock({ $0 }) < 30 {
                    Thread.sleep(forTimeInterval: 0.01)
                }
                connection.write(head + Call.send.reply)
            }
            defer { server.stop() }
            let llm = LLM(provider: .other(server.url, apiKey: nil), timeout: 5)
            let failures = await withTaskGroup(of: String?.self) { group in
                for _ in 0 ..< 30 {
                    group.addTask { await failure { try await (original ? Call.streamConversation : .send).run(llm) }.map { "\($0)" } }
                }
                return await group.reduce(into: [String]()) { $0 += [$1].compactMap(\.self) }
            }
            arrived.withLock { $0 = 30 }
            #expect(failures == [])
        }
    #endif

    /// Nine is one more than the connections AsyncHTTPClient opens to one host by default.
    @Test(.enabled(if: ProcessInfo.processInfo.environment["LLM_SLOW_PROBES"] == "1"))
    func `a ninth stream waits for long ones to finish`() async {
        let server = ProbeServer { connection in
            connection.write(head)
            for _ in 0 ..< 100 {
                connection.write(chunk("."))
                Thread.sleep(forTimeInterval: 1)
            }
            connection.write(chunk("", finish: "stop") + "data: [DONE]\n\n")
        }
        defer { server.stop() }
        let llm = LLM(provider: .other(server.url, apiKey: nil), timeout: 1000)
        let failures = await withTaskGroup(of: String?.self) { group in
            for _ in 0 ..< 9 {
                group.addTask {
                    await failure {
                        for try await event in llm.stream(hello) {
                            // The ninth has its turn once its first piece arrives; the rest is the same wait again.
                            if case .text = event, server.requests.count > 8 {
                                break
                            }
                        }
                    }.map { "\($0)" }
                }
            }
            return await group.reduce(into: [String]()) { $0 += [$1].compactMap(\.self) }
        }
        #expect(failures == [])
    }

    @Test func `an endless timeout is accepted`() async {
        await #expect(processExitsWith: .success) {
            let server = ProbeServer { $0.write("HTTP/1.1 200 OK\r\nConnection: close\r\n\r\n{\"data\":[{\"id\":\"m\"}]}") }
            defer { server.stop() }
            let models = try await LLM(provider: .other(server.url, apiKey: nil), timeout: .infinity).models()
            precondition(models.count == 1)
        }
    }

    /// Foundation's own limit is 60 seconds, and that of AsyncHTTPClient's shared client is 90.
    @Test(.enabled(if: ProcessInfo.processInfo.environment["LLM_SLOW_PROBES"] == "1"), arguments: Call.allCases, [false, true])
    fileprivate func `a timeout longer than the system's own is honored`(call: Call, begun: Bool) async throws {
        let server = ProbeServer { connection in
            let start = call.streams ? head + ": hello\n" : "HTTP/1.1 200 OK\r\nConnection: close\r\n\r\n "
            if begun {
                connection.write(start)
            }
            Thread.sleep(forTimeInterval: 95)
            connection.write((begun ? "" : start) + call.reply)
        }
        defer { server.stop() }
        try await call.run(LLM(provider: .other(server.url, apiKey: nil), timeout: 110))
    }
}

// MARK: - Stopping

@Suite("Review: stopping", .timeLimit(.minutes(1)))
struct StoppingProbes {
    @Test(arguments: [false, true]) func `cancelling closes the connection`(streaming: Bool) async throws {
        let closed = Mutex(false)
        let server = ProbeServer { connection in
            if streaming {
                connection.write(head + chunk("a"))
            }
            let result = connection.waitForClose(seconds: 8)
            closed.withLock { $0 = result }
        }
        defer { server.stop() }
        let llm = LLM(provider: .other(server.url, apiKey: nil))
        let task = Task {
            if streaming {
                _ = try await llm.send(hello)
            } else {
                _ = try await llm.models()
            }
        }
        while server.requests.isEmpty {
            try await Task.sleep(for: .milliseconds(5))
        }
        try await Task.sleep(for: .milliseconds(100))
        task.cancel()
        let error = await failure { try await task.value }
        #expect(error is CancellationError, "\(String(describing: error))")
        for _ in 0 ..< 400 where !closed.withLock({ $0 }) {
            try await Task.sleep(for: .milliseconds(5))
        }
        #expect(closed.withLock { $0 })
    }

    @Test func `cancelling at any moment is never a failure of the provider`() async {
        let server = ProbeServer { connection in
            connection.write(head)
            for _ in 0 ..< 10 {
                connection.write(chunk("a"))
                Thread.sleep(forTimeInterval: 0.001)
            }
            connection.write(chunk("", finish: "stop") + "data: [DONE]\n\n")
        }
        defer { server.stop() }
        let llm = LLM(provider: .other(server.url, apiKey: nil), chatLimiter: LLM.RateLimiter(maxRequests: 10000, maxTokens: 1_000_000, minDelay: 0))
        var odd: [String] = []
        var cancelled = 0, finished = 0
        for step in 0 ..< 100 {
            let task = Task { try await llm.send(hello) }
            try? await Task.sleep(for: .microseconds(step * 240))
            task.cancel()
            do {
                let text = try await task.value.text
                finished += 1
                if text != "aaaaaaaaaa" {
                    odd.append("short: \(text ?? "nil")")
                }
            } catch is CancellationError {
                cancelled += 1
            } catch {
                odd.append("\(error)")
            }
        }
        #expect(odd == [])
        #expect(cancelled > 0)
    }
}

// MARK: - Limits

@Suite("Review: limits", .timeLimit(.minutes(1)))
struct LimitProbes {
    private static let reply = chunk("x", finish: "stop") + "data: [DONE]\n\n"

    @Test(arguments: ["0", "-1"]) func `a limit that makes no sense doesn't stop the caller`(value: String) async throws {
        for header in ["x-ratelimit-limit-requests", "x-ratelimit-limit-tokens"] {
            let llm = await fake(.init(headers: [header: value], body: Self.reply), .init(body: Self.reply))
            _ = try await llm.send(hello)
            let error = await failure { try await limited(.seconds(2)) { try await llm.send(hello) } }
            #expect(error == nil, "\(header): \(value) holds back the next request")
        }
    }

    @Test func `a request larger than the limit goes out`() async throws {
        let limiter = LLM.RateLimiter(maxRequests: 10, maxTokens: 5, interval: 60)
        try await limited(.seconds(2)) { try await limiter.acquire(tokens: 5000) }
    }

    @Test func `cancelling a caller that waits its turn is quick`() async throws {
        let limiter = LLM.RateLimiter(maxRequests: 1, maxTokens: 100, interval: 60)
        try await limiter.acquire(tokens: 1)
        let llm = try LLM(provider: .other(#require(URL(string: "http://x.test/")), apiKey: nil), chatLimiter: limiter)
        let task = Task { try await llm.send(hello) }
        try await Task.sleep(for: .milliseconds(200))
        task.cancel()
        let error = await failure { try await limited(.seconds(2)) { try await task.value } }
        #expect(error is CancellationError, "\(String(describing: error))")
    }

    @Test func `callers waiting together are still limited`() async throws {
        let limiter = LLM.RateLimiter(maxRequests: 2, maxTokens: 1000, interval: 0.3)
        let clock = ContinuousClock(), start = clock.now
        let times = try await withThrowingTaskGroup(of: Duration.self) { group in
            for _ in 0 ..< 6 {
                group.addTask {
                    try await limiter.acquire(tokens: 1)
                    return start.duration(to: clock.now)
                }
            }
            return try await group.reduce(into: [Duration]()) { $0.append($1) }.sorted()
        }
        #expect(times[2] >= .seconds(0.28))
        #expect(times[4] >= .seconds(0.58), "\(times)")
    }
}

// MARK: - Redirects

@Suite("Review: redirects", .timeLimit(.minutes(1)))
struct RedirectProbes {
    @Test(arguments: Call.allCases, [false, true]) fileprivate func `a redirect to another server isn't followed`(call: Call, anthropic: Bool) async {
        let other = ProbeServer { $0.write("HTTP/1.1 400 No\r\nContent-Length: 0\r\nConnection: close\r\n\r\n") }
        defer { other.stop() }
        for (status, target) in [
            (307, other.url.absoluteString.replacingOccurrences(of: "127.0.0.1", with: "localhost") + "x"),
            (302, other.url.absoluteString + "x"),
        ] {
            let server = ProbeServer { $0.write("HTTP/1.1 \(status) Moved\r\nLocation: \(target)\r\nContent-Length: 0\r\nConnection: close\r\n\r\n") }
            defer { server.stop() }
            let llm = LLM(provider: anthropic ? .anthropic(apiKey: "sk-secret", baseURL: server.url) : .other(server.url, apiKey: "sk-secret"), timeout: 5)
            let error = await failure { try await call.run(llm) }
            #expect(other.requests == [])
            #expect("\(String(describing: error))".contains(target), "\(String(describing: error))")
            #expect("\(String(describing: error))".contains("\(status)"))
            #expect((error as? LLM.APIError)?.isRetryable != true)
        }
    }

    @Test(arguments: Call.allCases, [false, true]) fileprivate func `a redirect within the server is followed, with the key`(call: Call, anthropic: Bool) async throws {
        let replied = Mutex(false)
        let server = ProbeServer { connection in
            let isFirst = replied.withLock { replied in
                defer { replied = true }
                return !replied
            }
            connection.write(isFirst ? "HTTP/1.1 307 Moved\r\nLocation: /elsewhere\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
                : "HTTP/1.1 403 No\r\nContent-Length: 0\r\nConnection: close\r\n\r\n")
        }
        defer { server.stop() }
        let llm = LLM(provider: anthropic ? .anthropic(apiKey: "sk-secret", baseURL: server.url) : .other(server.url, apiKey: "sk-secret"), timeout: 5)
        let error = await failure { try await call.run(llm) }
        #expect("\(String(describing: error))".contains("403"))
        let requests = server.requests
        try #require(requests.count == 2)
        #expect(requests[1].hasPrefix(call == .models ? "GET /elsewhere " : "POST /elsewhere "))
        #expect(requests[1].contains("sk-secret"))
        // The body goes along too.
        #expect(requests[1].components(separatedBy: "\r\n\r\n").last == requests[0].components(separatedBy: "\r\n\r\n").last)
    }

    @Test func `endless redirects end`() async {
        let server = ProbeServer { $0.write("HTTP/1.1 307 Moved\r\nLocation: /again\r\nContent-Length: 0\r\nConnection: close\r\n\r\n") }
        defer { server.stop() }
        for call in Call.allCases {
            let error = await failure { try await limited { try await call.run(LLM(provider: .other(server.url, apiKey: nil))) } }
            #expect(error != nil)
            #expect(!(error is TooSlow))
        }
    }

    private static let moves: [(String, String, Bool)] = [
        ("https://a.test/v1", "https://a.test/v2", true), ("https://a.test/v1", "https://A.test:443/v2", true),
        ("http://a.test:8080/", "http://a.test:8080/x", true), ("http://a.test:8080/", "https://a.test:8080/x", true),
        ("http://a.test/v1", "https://a.test/v1", true), ("http://a.test/", "https://b.test/", false),
        ("http://a.test:8080/", "https://a.test/", false),
        ("https://a.test/", "https://b.test/", false), ("https://a.test/", "https://x.a.test/", false),
        ("https://a.test/", "https://a.test:8443/", false), ("https://a.test:8080/", "http://a.test:8080/", false),
        ("https://a.test/", "http://a.test/", false), ("https://a.test/", "ftp://a.test:443/", false), ("https://a.test/", "file:///etc", false),
    ]

    @Test(arguments: moves) func `only the same server may be redirected to`(from: String, to: String, allowed: Bool) throws {
        #expect(try Redirects.allow(from: #require(URL(string: from)), to: #require(URL(string: to))) == allowed)
    }
}
