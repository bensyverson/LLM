//
//  LLM+Sending.swift
//  LLM
//
//  Sends neutral requests through any API format.
//

import Foundation
#if canImport(FoundationNetworking)
    import FoundationNetworking
#endif

extension LLM {
    /// Sends a request and waits for the whole reply.
    ///
    /// - Throws: ``APIError`` if the provider refuses or fails the request. Network failures
    ///   are passed on as they are.
    func send<Coder: WireCoder>(_ request: Request, through _: Coder.Type) async throws -> Response {
        let (reply, data) = try await transport.data(for: urlRequest(request, through: Coder.self, streaming: false))
        await adaptRateLimits(to: reply)
        guard reply.isSuccess else {
            throw APIError(reply: reply, body: data)
        }
        return try Coder.response(from: data, reply: reply)
    }

    /// Sends a request, passing on each delta as it arrives, and returns the complete reply.
    func stream<Coder: WireCoder>(
        _ request: Request,
        through _: Coder.Type,
        onEvent: (Event) -> Void,
    ) async throws -> Response {
        let (reply, lines) = try await transport.lines(for: urlRequest(request, through: Coder.self, streaming: true))
        await adaptRateLimits(to: reply)
        guard reply.isSuccess else {
            var body: [String] = []
            do {
                for try await line in lines {
                    body.append(line)
                }
            } catch {
                // The provider refused, even if its explanation broke off. Report that, with what did arrive.
            }
            try Task.checkCancellation()
            throw APIError(reply: reply, body: Data(body.joined(separator: "\n").utf8))
        }

        var stream = Coder.Stream(reply: reply)
        var events = OpenAICompatibleAPI.SSEParser(lines: lines, includesDone: true).makeAsyncIterator()
        var hasEvents = false
        while let event = try await events.next() {
            hasEvents = true
            if event.data == "[DONE]" {
                stream.receiveDone()
                break
            }
            for delta in try stream.receive(event.data) {
                onEvent(delta)
            }
            if let response = stream.response {
                return response
            }
        }
        // Some formats have no final event, and are complete once the stream ends.
        try stream.close()
        if let response = stream.response, !Task.isCancelled {
            return response
        }
        // A cancelled task sees the stream end normally, so tell the two apart.
        try Task.checkCancellation()
        if !hasEvents, !events.strayLines.isEmpty {
            throw APIError(insteadOfStream: Data(events.strayLines.joined(separator: "\n").utf8), reply: reply)
        }
        throw APIError(
            kind: .transport, message: "The stream ended before the response was complete.", requestID: reply.requestID,
        )
    }

    private func urlRequest(_ request: Request, through coder: (some WireCoder).Type, streaming: Bool) throws -> URLRequest {
        var urlRequest = try providerApi.urlRequest(
            path: coder.path,
            body: coder.body(for: request, streaming: streaming),
            timeout: timeout,
        )
        for (name, value) in coder.headers {
            urlRequest.setValue(value, forHTTPHeaderField: name)
        }
        return urlRequest
    }

    func adaptRateLimits(to reply: HTTPReply) async {
        if let info = RateLimitInfo.parse(headerLookup: { reply[$0] }, provider: provider) {
            await chatRateLimiter.updateLimits(maxRequests: info.requestLimit, maxTokens: info.tokenLimit)
        }
    }
}
