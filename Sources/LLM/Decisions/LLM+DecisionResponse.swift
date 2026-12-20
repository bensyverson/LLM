//
//  LLM+DecisionResponse.swift
//  LLM
//

import Foundation

public extension LLM {
    /// A decision model's answers. See ``LLM/decide(_:)``.
    struct DecisionResponse: Friendly {
        /// The answers, in the order of the questions.
        public var answers: [Answer]
        /// The model that answered, as the provider names it.
        public var model: String
        /// The tokens this request used.
        public var usage: Usage
        /// The provider's id for the request, for support and logs.
        public var requestID: String?

        /// Creates a response, for tests and previews.
        public init(answers: [Answer], model: String, usage: Usage, requestID: String? = nil) {
            self.answers = answers
            self.model = model
            self.usage = usage
            self.requestID = requestID
        }

        /// How likely a yes is, from 0 to 1.
        ///
        /// - Parameter id: The id of a ``Question/predicate(_:_:whenTrue:whenFalse:)``.
        /// - Throws: ``AnswerError`` if the model declined, the answer can't be read, or the question isn't of this kind.
        public func probability(_ id: String) throws -> Double {
            guard case let .probability(probability) = try value(id) else { throw AnswerError(id: id, reason: .differentKind) }
            return probability
        }

        /// The option that was chosen.
        ///
        /// - Parameter id: The id of a ``Question/choice(_:_:options:)``.
        /// - Throws: ``AnswerError`` if the model declined, the answer can't be read, or the question isn't of this kind.
        public func choice(_ id: String) throws -> Answer.Choice {
            guard case let .choice(choice) = try value(id) else { throw AnswerError(id: id, reason: .differentKind) }
            return choice
        }

        /// The position on the question's scale.
        ///
        /// - Parameter id: The id of a ``Question/score(_:_:levels:)``.
        /// - Throws: ``AnswerError`` if the model declined, the answer can't be read, or the question isn't of this kind.
        public func score(_ id: String) throws -> Answer.Score {
            guard case let .score(score) = try value(id) else { throw AnswerError(id: id, reason: .differentKind) }
            return score
        }

        private func value(_ id: String) throws -> Answer.Value {
            guard let answer = answers.first(where: { $0.id == id }) else { throw AnswerError(id: id, reason: .missing) }
            guard answer.value != .refusal else { throw AnswerError(id: id, reason: .refused) }
            if case .unknown = answer.value {
                throw AnswerError(id: id, reason: .unreadable)
            }
            return answer.value
        }
    }
}
