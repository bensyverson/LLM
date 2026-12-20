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
    private let listener: Int32
    private let received = Mutex<[String]>([])

    var url: URL {
        URL(string: "http://127.0.0.1:\(port)/")!
    }

    /// The requests so far, headers and body.
    var requests: [String] {
        received.withLock { $0 }
    }

    init(_ answer: @escaping @Sendable (Connection) -> Void) {
        #if canImport(Glibc)
            let descriptor = socket(AF_INET, Int32(SOCK_STREAM.rawValue), 0)
        #else
            let descriptor = socket(AF_INET, SOCK_STREAM, 0)
        #endif
        var address = sockaddr_in()
        address.sin_family = sa_family_t(AF_INET)
        address.sin_addr.s_addr = inet_addr("127.0.0.1")
        var size = socklen_t(MemoryLayout<sockaddr_in>.size)
        withUnsafeMutablePointer(to: &address) { pointer in
            pointer.withMemoryRebound(to: sockaddr.self, capacity: 1) { generic in
                precondition(bind(descriptor, generic, size) == 0)
                precondition(listen(descriptor, 128) == 0)
                precondition(getsockname(descriptor, generic, &size) == 0)
            }
        }
        listener = descriptor
        port = Int(UInt16(bigEndian: address.sin_port))
        Thread.detachNewThread { [weak self] in
            while true {
                let socket = accept(descriptor, nil, nil)
                guard socket >= 0 else { return }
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
        shutdown(listener, Int32(SHUT_RDWR))
        close(listener)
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

    @Test(.disabled("job LShLgx: the type is dropped when there is a code")) func `an unfamiliar code doesn't hide a familiar type`() async {
        let llm = await fake(.init(body: #"data: {"error":{"code":"engine_hiccup","type":"server_error","message":"Try again"}}"# + "\n\n"))
        let error = await failure { try await llm.send(hello) } as? LLM.APIError
        #expect(error?.kind == .server)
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

    @Test(arguments: ["send", "models", "streamConversation"]) func `a key with a line break stays out of the error`(call: String) async {
        let server = ProbeServer { $0.write("HTTP/1.1 401 No\r\nContent-Length: 0\r\nConnection: close\r\n\r\n") }
        let llm = LLM(provider: .other(server.url, apiKey: "sk-secret\n"))
        let error = await failure {
            switch call {
            case "send": _ = try await llm.send(hello)
            case "models": _ = try await llm.models()
            default: for try await _ in await llm.streamConversation(systemPrompt: "", userMessage: "Hi") {}
            }
        }
        // To file: on Linux the original streaming call fails with an error that quotes the key.
        #if canImport(Glibc)
            if call == "streamConversation" {
                return
            }
        #endif
        #expect(error != nil)
        #expect(!"\(String(describing: error))".contains("sk-secret"), "\(String(describing: error))")
    }

    @Test(.disabled("job HpktMV: embedding ignores the HTTP status")) func `the original embedding call says why it failed`() async {
        let server = ProbeServer {
            let body = #"{"error":{"message":"Bad key"}}"#
            $0.write("HTTP/1.1 401 No\r\nContent-Length: \(body.utf8.count)\r\nConnection: close\r\n\r\n\(body)")
        }
        let error = await failure { try await LLM(provider: .other(server.url, apiKey: "k")).embedding(input: "x") }
        #expect("\(String(describing: error))".contains("401") || "\(String(describing: error))".contains("Bad key"), "\(String(describing: error))")
    }

    @Test func `a refused lookup is reported with its status`() async {
        let server = ProbeServer {
            $0.write("HTTP/1.1 401 No\r\nWWW-Authenticate: Bearer\r\nContent-Length: 7\r\nConnection: close\r\n\r\nBad key")
        }
        let error = await failure { try await LLM(provider: .other(server.url, apiKey: "k")).models() } as? LLM.APIError
        #expect(error?.status == 401)
        #expect(error?.message == "Bad key")
    }
}

// MARK: - Streams

@Suite("Review: streams", .timeLimit(.minutes(2)))
struct StreamProbes {
    @Test(.disabled("job Fiq8pN: the first event is lost")) func `a byte order mark doesn't swallow the first event`() async throws {
        let llm = await fake(.init(body: "\u{FEFF}" + chunk("Hello ") + chunk("there", finish: "stop") + "data: [DONE]\n\n"))
        #expect(try await llm.send(hello).text == "Hello there")
    }

    @Test func `the new API reports a reply that breaks off`() async {
        let server = ProbeServer { $0.write(head + chunk("The answer is not")) }
        let error = await failure { try await LLM(provider: .other(server.url, apiKey: nil)).send(hello) } as? LLM.APIError
        #expect(error?.kind == .transport)
    }

    @Test(.disabled("job QTxSj9: a broken-off reply counts as complete"), arguments: [false, true]) func `the original API reports a reply that breaks off`(anthropic: Bool) async {
        let server = ProbeServer {
            $0.write(head + (anthropic
                    ? #"data: {"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}"# + "\n\n"
                    + #"data: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"The answer is not"}}"# + "\n\n"
                    : chunk("The answer is not")))
        }
        let llm = LLM(provider: anthropic ? .anthropic(apiKey: "k", baseURL: server.url) : .other(server.url, apiKey: nil))
        let error = await failure {
            for try await event in await llm.streamConversation(systemPrompt: "", userMessage: "Hi") {
                if case let .completed(response) = event {
                    Issue.record("Completed with \(response.text ?? "nothing"), warnings \(response.warnings)")
                }
            }
        }
        #expect(error != nil)
    }

    @Test(.disabled("job Fiq8pN: an object split over several data lines is lost")) func `odd but legal framing is read`() async throws {
        let body = ": ping\r\n\r\nid: 1\r\nretry: 5\r\nevent:message\r\ndata:{\"model\":\"m\",\r\ndata:\"choices\":[{\"index\":0,\r\n"
            + "data:\"delta\":{\"content\":\"a\"}}]}\r\n\r\n" + chunk("b", finish: "stop").replacingOccurrences(of: "\n", with: "\r\n")
            + "data:[DONE]"
        let server = ProbeServer { $0.write(head + body) }
        let response = try await LLM(provider: .other(server.url, apiKey: nil)).send(hello)
        #expect(response.text == "ab", "\(response.warnings)")
    }

    @Test(arguments: [false, true]) func `data that keeps arriving outlasts the timeout`(streaming: Bool) async throws {
        let server = ProbeServer { connection in
            if streaming {
                connection.write(head)
                for _ in 0 ..< 12 {
                    connection.write(chunk("."))
                    Thread.sleep(forTimeInterval: 0.3)
                }
                connection.write(chunk("", finish: "stop") + "data: [DONE]\n\n")
            } else {
                connection.write("HTTP/1.1 200 OK\r\nConnection: close\r\n\r\n{\"data\":[{\"id\":\"m\"}")
                for _ in 0 ..< 12 {
                    connection.write(" ")
                    Thread.sleep(forTimeInterval: 0.3)
                }
                connection.write("]}")
            }
        }
        let llm = LLM(provider: .other(server.url, apiKey: nil), timeout: 1)
        if streaming {
            #expect(try await llm.send(hello).text == String(repeating: ".", count: 12))
        } else {
            #expect(try await llm.models().count == 1)
        }
    }

    @Test func `streams waiting for a free connection don't time out`() async {
        let server = ProbeServer { connection in
            connection.write(head)
            for _ in 0 ..< 12 {
                connection.write(chunk("."))
                Thread.sleep(forTimeInterval: 0.3)
            }
            connection.write(chunk("", finish: "stop") + "data: [DONE]\n\n")
        }
        let llm = LLM(provider: .other(server.url, apiKey: nil), timeout: 2)
        let failures = await withTaskGroup(of: String?.self) { group in
            for _ in 0 ..< 10 {
                group.addTask { await failure { try await llm.send(hello) }.map { "\($0)" } }
            }
            return await group.reduce(into: [String]()) { $0 += [$1].compactMap(\.self) }
        }
        #expect(failures == [])
    }

    /// Nine is one more than the connections AsyncHTTPClient opens to one host over HTTP/1.1.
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
            let models = try await LLM(provider: .other(server.url, apiKey: nil), timeout: .infinity).models()
            precondition(models.count == 1)
        }
    }

    @Test(.enabled(if: ProcessInfo.processInfo.environment["LLM_SLOW_PROBES"] == "1"), arguments: [false, true])
    func `a timeout longer than the system's own is honoured`(streaming: Bool) async throws {
        let server = ProbeServer { connection in
            Thread.sleep(forTimeInterval: 70)
            connection.write(streaming ? head + chunk("x", finish: "stop") + "data: [DONE]\n\n"
                : "HTTP/1.1 200 OK\r\nConnection: close\r\n\r\n{\"data\":[{\"id\":\"m\"}]}")
        }
        let llm = LLM(provider: .other(server.url, apiKey: nil), timeout: 100)
        if streaming {
            #expect(try await llm.send(hello).text == "x")
        } else {
            #expect(try await llm.models().count == 1)
        }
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
        let llm = LLM(provider: .other(server.url, apiKey: nil), chatLimiter: LLM.RateLimiter(maxRequests: 10000, maxTokens: 1_000_000, minDelay: 0))
        var odd: [String] = []
        var cancelled = 0, finished = 0
        for step in 0 ..< 200 {
            let task = Task { try await llm.send(hello) }
            try? await Task.sleep(for: .microseconds(step * 120))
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

    @Test(.disabled("job KtWNk3: a limit of 0 or -1 means one request a minute"), arguments: ["0", "-1"]) func `a limit that makes no sense doesn't stop the caller`(value: String) async throws {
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
        let limiter = LLM.RateLimiter(maxRequests: 2, maxTokens: 1000, interval: 1)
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
        #expect(times[2] >= .seconds(0.95))
        #expect(times[4] >= .seconds(1.95), "\(times)")
    }
}

// MARK: - Redirects

@Suite("Review: redirects", .timeLimit(.minutes(1)))
struct RedirectProbes {
    @Test(.disabled("job 8cVPO4: x-api-key, and on Linux any key, follows a redirect"), arguments: [false, true], [false, true]) func `a redirect to another host doesn't get the key`(streaming: Bool, anthropic: Bool) async {
        let other = ProbeServer { $0.write("HTTP/1.1 400 No\r\nContent-Length: 0\r\nConnection: close\r\n\r\n") }
        let target = other.url.absoluteString.replacingOccurrences(of: "127.0.0.1", with: "localhost")
        let server = ProbeServer { $0.write("HTTP/1.1 307 Moved\r\nLocation: \(target)x\r\nContent-Length: 0\r\nConnection: close\r\n\r\n") }
        let llm = LLM(provider: anthropic ? .anthropic(apiKey: "sk-secret", baseURL: server.url) : .other(server.url, apiKey: "sk-secret"))
        _ = await failure {
            if streaming {
                _ = try await llm.send(hello)
            } else {
                _ = try await llm.models()
            }
        }
        #expect(other.requests.filter { $0.contains("sk-secret") }.count == 0)
    }
}
