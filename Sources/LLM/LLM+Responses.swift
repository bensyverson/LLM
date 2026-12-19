//
//  LLM+Responses.swift
//  LLM
//
//  Sends neutral requests to OpenAI's Responses API.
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
    func sendResponses(_ request: Request) async throws -> Response {
        let (reply, data) = try await transport.data(for: responsesRequest(request, streaming: false))
        await adaptRateLimits(to: reply)
        guard reply.isSuccess else {
            throw APIError(reply: reply, body: data)
        }
        return try ResponsesCoder.response(from: data, reply: reply)
    }

    /// Sends a request, passing on each delta as it arrives, and returns the complete reply.
    func streamResponses(_ request: Request, onEvent: (Event) -> Void) async throws -> Response {
        let (reply, lines) = try await transport.lines(for: responsesRequest(request, streaming: true))
        await adaptRateLimits(to: reply)
        guard reply.isSuccess else {
            var body: [String] = []
            for try await line in lines {
                body.append(line)
            }
            throw APIError(reply: reply, body: Data(body.joined(separator: "\n").utf8))
        }

        var stream = ResponsesStream(reply: reply)
        for try await event in OpenAICompatibleAPI.SSEParser(lines: lines) {
            for delta in try stream.receive(event.data) {
                onEvent(delta)
            }
            if let response = stream.response {
                return response
            }
        }
        // A cancelled task sees the stream end normally, so tell the two apart.
        try Task.checkCancellation()
        throw APIError(
            kind: .transport, message: "The stream ended before the response was complete.", requestID: reply.requestID,
        )
    }

    private func responsesRequest(_ request: Request, streaming: Bool) throws -> URLRequest {
        try providerApi.urlRequest(
            path: ResponsesCoder.path,
            body: ResponsesCoder.body(for: request, streaming: streaming),
            timeout: timeout,
        )
    }

    private func adaptRateLimits(to reply: HTTPReply) async {
        if let info = RateLimitInfo.parse(headerLookup: { reply[$0] }, provider: provider) {
            await chatRateLimiter.updateLimits(maxRequests: info.requestLimit, maxTokens: info.tokenLimit)
        }
    }
}
