//
//  NetworkTransport.swift
//  LLM
//

import Foundation
#if canImport(FoundationNetworking)
    import FoundationNetworking
#endif
#if canImport(AsyncHTTPClient)
    import AsyncHTTPClient
    import NIOCore
    import NIOHTTP1
#endif

/// The real network: URLSession, except for streaming on Linux, where it can't stream.
struct NetworkTransport: Transport {
    func data(for request: URLRequest) async throws -> (HTTPReply, Data) {
        let (data, response) = try await URLSession.shared.data(for: request)
        return try (HTTPReply(response), data)
    }

    #if canImport(AsyncHTTPClient)
        func lines(for request: URLRequest) async throws -> (HTTPReply, AsyncThrowingStream<String, any Error>) {
            guard let url = request.url else { throw URLError(.badURL) }
            var outgoing = HTTPClientRequest(url: url.absoluteString)
            outgoing.method = HTTPMethod(rawValue: request.httpMethod ?? "GET")
            for (name, value) in request.allHTTPHeaderFields ?? [:] {
                outgoing.headers.add(name: name, value: value)
            }
            if let body = request.httpBody {
                outgoing.body = .bytes(ByteBuffer(bytes: body))
            }
            // This limit covers only the wait for the headers. After that the shared client's own
            // limit applies: 90 seconds without data, whatever the caller's timeout.
            let limit = Int64(min(max(request.timeoutInterval, 300), 86400))
            let response = try await HTTPClient.shared.execute(outgoing, timeout: .seconds(limit))
            let headers = Dictionary(response.headers.map { ($0.name, $0.value) }) { first, _ in first }
            let body = response.body
            return (
                HTTPReply(status: Int(response.status.code), headers: headers),
                .forwarding { continuation in
                    for try await line in ByteBufferLineSequence(body: body) {
                        continuation.yield(line)
                    }
                },
            )
        }
    #else
        func lines(for request: URLRequest) async throws -> (HTTPReply, AsyncThrowingStream<String, any Error>) {
            let (bytes, response) = try await URLSession.shared.bytes(for: request)
            return try (
                HTTPReply(response),
                .forwarding { continuation in
                    for try await line in LLM.OpenAICompatibleAPI.ByteLineSequence(bytes: bytes) {
                        continuation.yield(line)
                    }
                },
            )
        }
    #endif
}
