//
//  LLM+Decide.swift
//  LLM
//

import Foundation

public extension LLM {
    /// Asks a decision model typed questions about a piece of text or data.
    ///
    /// Decision models don't write a reply. They give each question a probability, one of your
    /// options, or a position on your scale.
    ///
    /// ```swift
    /// let decision = try await llm.decide(.init(
    ///     model: "typesafe/jev-1.14",
    ///     state: .string(ticket),
    ///     questions: [
    ///         .choice("team", "Which team handles this?", options: [.init("billing", "Payments"), .init("technical", "Bugs")]),
    ///         .predicate("urgent", "Does this need a reply today?"),
    ///     ]
    /// ))
    /// let team = try decision.choice("team").key
    /// let isUrgent = try decision.probability("urgent") >= 0.8
    /// ```
    ///
    /// - Throws: ``APIError`` if the request fails, or `CancellationError` if the task is cancelled.
    ///   A question the model declines to answer is not an error: see ``Answer/Value/refusal``.
    func decide(_ request: DecisionRequest) async throws -> DecisionResponse {
        try await reportingFailures {
            let coder = try provider.decisionCoder
            try request.checkNames()
            let body = try coder.body(for: request)
            // As rough as the estimate for a chat.
            try await chatRateLimiter.acquire(tokens: body.count / 2)
            let (reply, data) = try await transport.data(
                for: providerApi.urlRequest(path: coder.path, body: body, timeout: timeout),
            )
            await adaptRateLimits(to: reply)
            guard reply.isSuccess else {
                throw APIError(reply: reply, body: data)
            }
            return try coder.response(from: data, to: request, reply: reply)
        }
    }
}

private extension LLM.Provider {
    var decisionCoder: any DecisionCoder.Type {
        get throws {
            switch self {
            case .openAI: OpenAIDecisionCoder.self
            // Mistral had no decision API when this was written. Its own answer will say if that still holds.
            case .openRouter, .mistral, .lmStudio, .localhost, .other: SystemOneCoder.self
            case .anthropic: throw LLM.APIError(kind: .unsupported, message: "Anthropic has no API for decisions.")
            }
        }
    }
}
