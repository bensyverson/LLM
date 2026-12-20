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
        let answers: [LLM.Answer] = try request.questions.compactMap { question in
            guard let answer = root["answers"].flatMap({ Self.answer(to: question.id, in: $0) }) else { return nil }
            guard let value = value(of: answer) else {
                throw malformed("The answer to \"\(question.id)\" has no value.")
            }
            return LLM.Answer(id: question.id, value: value)
        }
        guard !answers.isEmpty else {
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
