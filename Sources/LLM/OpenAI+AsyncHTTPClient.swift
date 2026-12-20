//
//  OpenAI+AsyncHTTPClient.swift
//  LLM
//
//  Created by Claude on 2026-02-25.
//

#if canImport(AsyncHTTPClient)
    import AsyncHTTPClient
    import Foundation
    import NIOCore

    // MARK: - ByteBuffer → lines adapter

    /// An `AsyncSequence` that reads `ByteBuffer` chunks and yields individual
    /// lines (`String`), handling partial lines that span chunk boundaries.
    ///
    /// Empty lines (blank-line delimiters critical for SSE) are preserved.
    public struct ByteBufferLineSequence<Body: AsyncSequence>: AsyncSequence
        where Body.Element == ByteBuffer
    {
        public typealias Element = String

        let body: Body

        public func makeAsyncIterator() -> AsyncIterator {
            AsyncIterator(base: body.makeAsyncIterator())
        }

        public struct AsyncIterator: AsyncIteratorProtocol {
            var base: Body.AsyncIterator
            /// The start of a line whose end hasn't arrived. Bytes, because a chunk can end partway through a character.
            var buffer: [UInt8] = []
            var pendingLines: [String] = []
            var finished = false

            init(base: Body.AsyncIterator) {
                self.base = base
            }

            public mutating func next() async throws -> String? {
                while pendingLines.isEmpty, !finished {
                    guard let chunk = try await base.next() else {
                        finished = true
                        if !buffer.isEmpty {
                            takeLine() // whatever follows the last line break
                        }
                        break
                    }
                    for byte in chunk.readableBytesView {
                        if byte == UInt8(ascii: "\n") {
                            takeLine()
                        } else {
                            buffer.append(byte)
                        }
                    }
                }
                return pendingLines.isEmpty ? nil : pendingLines.removeFirst()
            }

            private mutating func takeLine() {
                if buffer.last == UInt8(ascii: "\r") {
                    buffer.removeLast()
                }
                pendingLines.append(String(decoding: buffer, as: UTF8.self))
                buffer.removeAll(keepingCapacity: true)
            }
        }
    }

    // MARK: - Linux streaming implementation

    public extension LLM.OpenAICompatibleAPI {
        /// Linux-specific streaming chat completion using AsyncHTTPClient.
        ///
        /// Builds and sends the streaming request with AsyncHTTPClient,
        /// returning an SSE parser over the response body and any rate limit info.
        ///
        /// The request fails after 300 seconds without any data.
        ///
        /// - Parameters:
        ///   - body: JSON-encoded request body (must have `stream: true`).
        ///   - provider: The provider, used for rate limit header parsing.
        /// - Returns: A tuple of the SSE parser and optional rate limit info.
        /// - Throws: ``OpenAIError/badResponseCode(_:)`` on non-200 status codes, or
        ///   ``OpenAIError/providerError(code:message:)`` if the server redirects to another one.
        func streamingChatCompletionLinux(
            with body: Data,
            provider: LLM.Provider,
        ) async throws -> (
            SSEParser<ByteBufferLineSequence<HTTPClientResponse.Body>>,
            LLM.RateLimitInfo?,
        ) {
            try await streamingChatCompletionLinux(with: body, provider: provider, timeout: 300)
        }

        internal func streamingChatCompletionLinux(
            with body: Data,
            provider: LLM.Provider,
            timeout: TimeInterval?,
        ) async throws -> (
            SSEParser<ByteBufferLineSequence<HTTPClientResponse.Body>>,
            LLM.RateLimitInfo?,
        ) {
            let response = try await LinuxClient.execute(urlRequest(path: chatEndpoint, body: body, timeout: timeout))

            guard response.status == .ok else {
                var errorData = Data()
                for try await chunk in response.body {
                    errorData.append(contentsOf: chunk.readableBytesView)
                }
                throw Self.failure(
                    status: Int(response.status.code), location: response.headers.first(name: "location"), body: errorData,
                )
            }

            // Parse rate limit headers
            let rateLimitInfo = LLM.RateLimitInfo.parse(
                headerLookup: { response.headers.first(name: $0) },
                provider: provider,
            )

            let lineSequence = ByteBufferLineSequence(body: response.body)
            let parser = SSEParser(lines: lineSequence)
            return (parser, rateLimitInfo)
        }
    }
#endif
