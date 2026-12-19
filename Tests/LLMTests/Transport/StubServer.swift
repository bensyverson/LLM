//
//  StubServer.swift
//  LLMTests
//
//  An in-process stand-in for a provider, so tests run request to response offline.
//

// Linux streams through AsyncHTTPClient, which URLProtocol can't intercept.
#if !canImport(FoundationNetworking)
    import Foundation
    @testable import LLM
    import Synchronization

    /// Answers every request to its own unique host with a canned response.
    final class StubServer: Sendable {
        struct State {
            var requests: [URLRequest] = []
            var wasStopped = false
        }

        let host = "stub-\(UUID().uuidString.lowercased()).test"
        let status: Int
        let chunks: [String]
        /// When false, the connection stays open after the last chunk.
        let finishes: Bool
        let state = Mutex(State())

        var url: URL {
            URL(string: "https://\(host)/")!
        }

        var requests: [URLRequest] {
            state.withLock { $0.requests }
        }

        var wasStopped: Bool {
            state.withLock { $0.wasStopped }
        }

        init(status: Int = 200, chunks: [String], finishes: Bool = true) {
            self.status = status
            self.chunks = chunks
            self.finishes = finishes
            StubProtocol.register(self)
        }

        convenience init(body: String) {
            self.init(chunks: [body])
        }
    }

    final class StubProtocol: URLProtocol, @unchecked Sendable {
        private static let servers = Mutex<[String: StubServer]>([:])
        private static let registration: Bool = URLProtocol.registerClass(StubProtocol.self)

        static func register(_ server: StubServer) {
            _ = registration
            servers.withLock { $0[server.host] = server }
        }

        private static func server(for request: URLRequest) -> StubServer? {
            guard let host = request.url?.host() else { return nil }
            return servers.withLock { $0[host] }
        }

        override class func canInit(with request: URLRequest) -> Bool {
            server(for: request) != nil
        }

        override class func canonicalRequest(for request: URLRequest) -> URLRequest {
            request
        }

        override func startLoading() {
            guard let server = Self.server(for: request), let url = request.url else { return }
            let received = request
            server.state.withLock { $0.requests.append(received) }
            let response = HTTPURLResponse(
                url: url,
                statusCode: server.status,
                httpVersion: "HTTP/1.1",
                headerFields: ["Content-Type": "text/event-stream"],
            )!
            client?.urlProtocol(self, didReceive: response, cacheStoragePolicy: .notAllowed)
            for chunk in server.chunks {
                client?.urlProtocol(self, didLoad: Data(chunk.utf8))
            }
            if server.finishes {
                client?.urlProtocolDidFinishLoading(self)
            }
        }

        override func stopLoading() {
            Self.server(for: request)?.state.withLock { $0.wasStopped = true }
        }
    }

    /// Thrown when an awaited condition doesn't happen in time.
    struct TimedOut: Error {}

    /// Runs `operation`, failing if it takes longer than `limit` rather than hanging the suite.
    func withTimeLimit<T: Sendable>(
        _ limit: Duration = .seconds(3),
        _ operation: @escaping @Sendable () async throws -> T,
    ) async throws -> T {
        try await withThrowingTaskGroup(of: T.self) { group in
            group.addTask { try await operation() }
            group.addTask {
                try await Task.sleep(for: limit)
                throw TimedOut()
            }
            defer { group.cancelAll() }
            guard let first = try await group.next() else { throw TimedOut() }
            return first
        }
    }

    /// Everything a stream produced, for comparison.
    struct StreamRecord {
        var events: [String] = []
        var text = ""
        var thinking = ""
        var completed: LLM.ConversationResponse?
    }

    func record(_ stream: AsyncThrowingStream<LLM.StreamEvent, Error>) async throws -> StreamRecord {
        var record = StreamRecord()
        for try await event in stream {
            switch event {
            case let .textDelta(delta):
                record.text += delta
                record.events.append("text")
            case let .thinkingDelta(delta):
                record.thinking += delta
                record.events.append("thinking")
            case .toolCallDelta:
                record.events.append("tool")
            case let .completed(response):
                record.completed = response
                record.events.append("completed")
            }
        }
        return record
    }

    func fixture(_ path: String) throws -> String {
        let url = URL(filePath: #filePath)
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .appending(path: "Fixtures/\(path)")
        return try String(contentsOf: url, encoding: .utf8)
    }
#endif
