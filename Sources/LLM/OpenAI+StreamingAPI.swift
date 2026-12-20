//
//  OpenAI+StreamingAPI.swift
//  LLM
//
//  Created by Claude on 2026-02-22.
//

import Foundation
#if canImport(FoundationNetworking)
    import FoundationNetworking
#endif

#if !canImport(AsyncHTTPClient)
    public extension LLM.OpenAICompatibleAPI {
        /// Initiates a streaming chat completion request.
        ///
        /// The returned parser reads lines through Foundation, which drops the blank lines
        /// between events, so events without an `event:` field arrive together when the stream
        /// ends. ``LLM/LLM/streamChat(conversation:)`` delivers them as they arrive.
        ///
        /// - Parameter body: JSON-encoded request body (must have `stream: true`).
        /// - Returns: A tuple of the SSE parser for consuming streamed events,
        ///   the HTTP response (for header inspection), and the URL session.
        /// - Throws: ``OpenAIError/badResponse(_:)`` if the response isn't HTTP,
        ///   ``OpenAIError/badResponseCode(_:)`` on non-200 status codes, or
        ///   ``OpenAIError/providerError(code:message:)`` if the server redirects to another one.
        func streamingChatCompletion(
            with body: Data,
        ) async throws -> (SSEParser<AsyncLineSequence<URLSession.AsyncBytes>>, HTTPURLResponse, URLSession) {
            let (bytes, httpResponse) = try await openStream(with: body, timeout: nil)
            return (SSEParser(bytes: bytes), httpResponse, URLSession.shared)
        }
    }

    extension LLM.OpenAICompatibleAPI {
        /// Sends a streaming request and returns its raw bytes once the response begins.
        func openStream(with body: Data, timeout: TimeInterval?) async throws -> (URLSession.AsyncBytes, HTTPURLResponse) {
            let request = urlRequest(path: chatEndpoint, body: body, timeout: timeout)
            let (bytes, response) = try await URLSession.shared.bytes(for: request, delegate: RedirectGuard())

            guard let httpResponse = response as? HTTPURLResponse else {
                throw OpenAIError.badResponse(response)
            }

            guard httpResponse.statusCode == 200 else {
                // Collect error body from the byte stream
                var errorData = Data()
                for try await byte in bytes {
                    errorData.append(byte)
                }
                throw Self.failure(
                    status: httpResponse.statusCode, location: httpResponse.value(forHTTPHeaderField: "location"), body: errorData,
                )
            }

            return (bytes, httpResponse)
        }
    }
#endif
