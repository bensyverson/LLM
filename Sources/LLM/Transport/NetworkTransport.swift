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
#endif

/// The real network: URLSession, or on Linux AsyncHTTPClient.
struct NetworkTransport: Transport {
    func data(for request: URLRequest) async throws -> (HTTPReply, Data) {
        let (data, response) = try await Self.reply(to: request)
        return try (HTTPReply(response), data)
    }

    /// Sends a request and waits for the whole reply.
    static func reply(to request: URLRequest) async throws -> (Data, URLResponse) {
        #if canImport(AsyncHTTPClient)
            try await LinuxClient.data(for: request)
        #else
            try await URLSession.shared.data(for: request, delegate: RedirectGuard())
        #endif
    }

    #if canImport(AsyncHTTPClient)
        func lines(for request: URLRequest) async throws -> (HTTPReply, AsyncThrowingStream<String, any Error>) {
            let response = try await LinuxClient.execute(request)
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
            let (bytes, response) = try await URLSession.shared.bytes(for: request, delegate: RedirectGuard())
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
