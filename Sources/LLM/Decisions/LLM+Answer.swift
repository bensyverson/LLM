//
//  LLM+Answer.swift
//  LLM
//

import Foundation

public extension LLM {
    /// A decision model's answer to one ``Question``.
    struct Answer: Friendly {
        /// What was answered.
        public enum Value: Friendly {
            /// How likely a yes is, from 0 to 1.
            case probability(Double)
            /// The option that was chosen.
            case choice(Choice)
            /// A position on the question's scale.
            case score(Score)
            /// The model declined to answer this question.
            case refusal
            /// A kind of answer the library doesn't know, or one without a usable value (or with a probability outside 0 to 1), as the provider sent it.
            case unknown(JSONValue)
        }

        /// An option, and how the model weighed the others.
        public struct Choice: Friendly {
            /// The ``Question/Option/key`` of the likeliest option.
            public var key: String
            /// How likely each option is, by key. Empty if the provider doesn't say.
            public var probabilities: [String: Double]
            /// How concentrated the probabilities are, from 0 to 1. Each server works this out in its own way.
            public var confidence: Double?

            /// Creates a choice, for tests and previews.
            public init(key: String, probabilities: [String: Double] = [:], confidence: Double? = nil) {
                self.key = key
                self.probabilities = probabilities
                self.confidence = confidence
            }
        }

        /// A position on a scale, and how the model weighed its levels.
        public struct Score: Friendly {
            /// The average of the levels, weighted by their probabilities. The first level is 0,
            /// so 1.5 is halfway between the second and the third.
            public var value: Double
            /// How likely each level is, in the question's order. Empty if the provider doesn't say.
            public var probabilities: [Double]
            /// How concentrated the probabilities are, from 0 to 1. Each server works this out in its own way.
            public var confidence: Double?

            /// Creates a score, for tests and previews.
            public init(value: Double, probabilities: [Double] = [], confidence: Double? = nil) {
                self.value = value
                self.probabilities = probabilities
                self.confidence = confidence
            }
        }

        /// The ``Question/id`` of the question this answers.
        public var id: String
        /// The answer.
        public var value: Value

        /// Creates an answer, for tests and previews.
        public init(id: String, value: Value) {
            self.id = id
            self.value = value
        }
    }

    /// Why ``DecisionResponse`` couldn't give the answer it was asked for.
    struct AnswerError: Error, Friendly {
        /// What was wrong.
        public enum Reason: String, Friendly {
            /// No question with this id was answered.
            case missing
            /// The model declined to answer this question.
            case refused
            /// The question has another kind of answer.
            case differentKind
            /// The reply's answer has no usable value, or a kind this version doesn't know. See ``Answer/Value/unknown(_:)``.
            case unreadable
        }

        /// The question's id.
        public var id: String
        /// What was wrong.
        public var reason: Reason

        /// Creates an error, for tests and previews.
        public init(id: String, reason: Reason) {
            self.id = id
            self.reason = reason
        }
    }
}

extension LLM.AnswerError: LocalizedError {
    /// A sentence naming the question.
    public var errorDescription: String? {
        switch reason {
        case .missing: "There is no answer to the question \"\(id)\"."
        case .refused: "The model declined to answer the question \"\(id)\"."
        case .differentKind: "The question \"\(id)\" has another kind of answer."
        case .unreadable: "The answer to the question \"\(id)\" can't be read: it has no usable value, or a kind this version doesn't know."
        }
    }
}
