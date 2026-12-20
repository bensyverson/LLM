//
//  DecisionCoder.swift
//  LLM
//

import Foundation

/// Translates between the neutral decision types and one API format.
protocol DecisionCoder {
    /// The endpoint, relative to the provider's base URL.
    static var path: String { get }

    /// The exact bytes to post.
    static func body(for request: LLM.DecisionRequest) throws -> Data

    /// Finds the answer to a question in a reply, or `nil` if there is none.
    static func answer(to id: String, in answers: JSONValue) -> JSONValue?

    /// Reads an answer of a kind both formats have.
    ///
    /// - Returns: `nil` if the answer lacks its value, which mustn't pass for a confident no.
    static func value(of answer: JSONValue) -> LLM.Answer.Value?
}

private extension LLM.Answer.Value {
    /// A probability is between 0 and 1. Other values aren't range-checked.
    var isInRange: Bool {
        guard case let .probability(probability) = self else { return true }
        return (0 ... 1).contains(probability)
    }
}

extension DecisionCoder {
    /// Reads a successful HTTP reply.
    static func response(
        from data: Data, to request: LLM.DecisionRequest, reply: HTTPReply,
    ) throws -> LLM.DecisionResponse {
        func malformed(_ message: String) -> LLM.APIError {
            LLM.APIError(
                kind: .malformedResponse, message: message, requestID: reply.requestID, body: String(decoding: data, as: UTF8.self),
            )
        }

        let root = (try? JSONDecoder().decode(JSONValue.self, from: data)) ?? .null
        if let reported = LLM.OpenAICompatibleAPI.ProviderErrorBody(reportedBy: root) {
            throw LLM.APIError(reported: reported, reply: reply)
        }
        // An answer that can't be read is kept as it came, so that it can't pass for a no, and the others still count.
        var unreadable: [String] = []
        let answers: [LLM.Answer] = request.questions.compactMap { question in
            guard let answer = root["answers"].flatMap({ Self.answer(to: question.id, in: $0) }) else { return nil }
            guard let value = value(of: answer), value.isInRange else {
                unreadable.append(question.id)
                return LLM.Answer(id: question.id, value: .unknown(answer))
            }
            return LLM.Answer(id: question.id, value: value)
        }
        guard answers.count > unreadable.count else {
            if let first = unreadable.first {
                throw malformed("The answer to \"\(first)\" has no usable value.")
            }
            throw malformed("The reply doesn't answer any of the questions.")
        }
        return LLM.DecisionResponse(
            answers: answers,
            model: root["model"]?.stringValue ?? "",
            usage: ResponsesCoder.usage(root["usage"]),
            requestID: reply.requestID ?? root["id"]?.stringValue,
        )
    }
}
