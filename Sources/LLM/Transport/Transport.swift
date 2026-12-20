//
//  Transport.swift
//  LLM
//
//  The one place the new core touches the network, so tests can stand in for it.
//

import Foundation
#if canImport(FoundationNetworking)
    import FoundationNetworking
#endif

/// Sends HTTP requests. Any status is a reply, not an error; only a failed exchange throws.
protocol Transport: Sendable {
    /// Sends a request and waits for the whole body.
    func data(for request: URLRequest) async throws -> (HTTPReply, Data)

    /// Sends a request and returns the body's lines as they arrive, blank ones included.
    ///
    /// Dropping the stream, or cancelling the task that reads it, cancels the request.
    func lines(for request: URLRequest) async throws -> (HTTPReply, AsyncThrowingStream<String, any Error>)
}

/// The status and headers of an HTTP response.
struct HTTPReply: Friendly {
    let status: Int
    private let headers: [String: String]

    init(status: Int, headers: [String: String]) {
        self.status = status
        self.headers = Dictionary(headers.map { ($0.key.lowercased(), $0.value) }) { first, _ in first }
    }

    init(_ response: URLResponse) throws {
        guard let http = response as? HTTPURLResponse else {
            throw LLM.OpenAICompatibleAPI.OpenAIError.badResponse(response)
        }
        var headers: [String: String] = [:]
        for (name, value) in http.allHeaderFields {
            headers["\(name)"] = "\(value)"
        }
        self.init(status: http.statusCode, headers: headers)
    }

    /// A header's value, whatever the case of its name.
    subscript(header: String) -> String? {
        headers[header.lowercased()]
    }

    var isSuccess: Bool {
        (200 ..< 300).contains(status)
    }

    var requestID: String? {
        ["x-request-id", "request-id", "x-generation-id", "mistral-correlation-id", "x-typesafe-request-id"].lazy.compactMap { self[$0] }.first
    }
}

extension AsyncThrowingStream where Element == String, Failure == any Error {
    /// Forwards lines from a sequence that can't itself be passed between tasks.
    static func forwarding(
        _ body: @escaping @Sendable (Continuation) async throws -> Void,
    ) -> Self {
        AsyncThrowingStream { continuation in
            let task = Task {
                do {
                    try await body(continuation)
                    continuation.finish()
                } catch {
                    continuation.finish(throwing: error)
                }
            }
            continuation.onTermination = { _ in task.cancel() }
        }
    }
}
