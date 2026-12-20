//
//  LLM+DecisionRequest.swift
//  LLM
//

import Foundation

public extension LLM {
    /// Something to judge, and the questions to ask about it. See ``LLM/decide(_:)``.
    struct DecisionRequest: Friendly {
        /// The exact decision model to ask. Thresholds tuned for one model don't suit another.
        public var model: OpenAICompatibleAPI.ModelName
        /// What the questions are about: a piece of text, or data.
        ///
        /// Most servers take any JSON. OpenAI takes text, an object, or an array of objects.
        /// Objects are sent with their members sorted by name.
        public var state: JSONValue
        /// The questions. Each needs its own ``Question/id``. They are sent in this order.
        public var questions: [Question]

        /// Creates a decision request.
        public init(model: OpenAICompatibleAPI.ModelName, state: JSONValue, questions: [Question]) {
            self.model = model
            self.state = state
            self.questions = questions
        }
    }
}

extension LLM.DecisionRequest {
    /// Catches what would otherwise be lost: the ids and options are the names of JSON members,
    /// and a server keeps only one of two with the same name.
    func checkNames() throws {
        guard !questions.isEmpty else {
            throw invalid("A decision needs at least one question.")
        }
        var ids: Set<String> = []
        for question in questions {
            guard ids.insert(question.id).inserted else {
                throw invalid("Two questions have the id \"\(question.id)\".")
            }
            guard case let .choice(_, options) = question.kind else { continue }
            var keys: Set<String> = []
            for option in options where !keys.insert(option.key).inserted {
                throw invalid("The question \"\(question.id)\" has two options named \"\(option.key)\".")
            }
        }
    }

    private func invalid(_ message: String) -> LLM.APIError {
        LLM.APIError(kind: .invalidRequest, message: message)
    }
}
