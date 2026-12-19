//
//  FakeTransport.swift
//  LLMTests
//
//  Replays canned replies in order, and keeps what was sent. Works on every platform.
//

import Foundation
@testable import LLM
import Synchronization
#if canImport(FoundationNetworking)
    import FoundationNetworking
#endif

final class FakeTransport: Transport {
    struct Canned {
        var status = 200
        var headers: [String: String] = [:]
        var body: String
        /// Thrown after the body has been delivered, as a dropped connection would be.
        var failure: URLError?
    }

    private struct State {
        var replies: [Canned]
        var requests: [URLRequest] = []
    }

    private let state: Mutex<State>

    init(_ replies: Canned...) {
        state = Mutex(State(replies: replies))
    }

    var requests: [URLRequest] {
        state.withLock { $0.requests }
    }

    /// The JSON bodies sent so far.
    func bodies() throws -> [JSONValue] {
        try requests.map { try JSONDecoder().decode(JSONValue.self, from: $0.httpBody ?? Data()) }
    }

    private func next(_ request: URLRequest) throws -> Canned {
        try state.withLock { state in
            state.requests.append(request)
            guard !state.replies.isEmpty else { throw URLError(.resourceUnavailable) }
            return state.replies.removeFirst()
        }
    }

    func data(for request: URLRequest) async throws -> (HTTPReply, Data) {
        let canned = try next(request)
        if let failure = canned.failure {
            throw failure
        }
        return (HTTPReply(status: canned.status, headers: canned.headers), Data(canned.body.utf8))
    }

    func lines(for request: URLRequest) async throws -> (HTTPReply, AsyncThrowingStream<String, any Error>) {
        let canned = try next(request)
        let lines = AsyncThrowingStream<String, any Error> { continuation in
            for line in canned.body.split(separator: "\n", omittingEmptySubsequences: false) {
                continuation.yield(String(line))
            }
            continuation.finish(throwing: canned.failure)
        }
        return (HTTPReply(status: canned.status, headers: canned.headers), lines)
    }
}

extension LLM {
    func use(_ transport: any Transport) {
        self.transport = transport
    }
}

/// Reads a recorded provider reply.
func recording(_ name: String) throws -> String {
    let url = URL(filePath: #filePath)
        .deletingLastPathComponent()
        .deletingLastPathComponent()
        .appending(path: "Fixtures/recorded/\(name)")
    return try String(contentsOf: url, encoding: .utf8)
}

/// Parses JSON written inline in a test.
func parsed(_ text: String) throws -> JSONValue {
    try JSONDecoder().decode(JSONValue.self, from: Data(text.utf8))
}
