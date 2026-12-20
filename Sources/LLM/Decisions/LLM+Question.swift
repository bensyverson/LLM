//
//  LLM+Question.swift
//  LLM
//

import Foundation

public extension LLM {
    /// A question with a fixed set of possible answers. See ``LLM/decide(_:)``.
    struct Question: Friendly {
        /// What kind of answer a question has.
        public enum Kind: Friendly {
            /// Yes or no. Use ``Question/predicate(_:_:whenTrue:whenFalse:)`` to create one.
            case predicate(instructions: String, whenTrue: String?, whenFalse: String?)
            /// One of several options. Use ``Question/choice(_:_:options:)`` to create one.
            case choice(instructions: String, options: [Option])
            /// A position on a scale. Use ``Question/score(_:_:levels:)`` to create one.
            case score(instructions: String, levels: [String])
        }

        /// One of the options of a choice.
        public struct Option: Friendly {
            /// The option's name, which is what the answer gives.
            public var key: String
            /// When to choose this option.
            public var description: String?

            /// Creates an option.
            public init(_ key: String, _ description: String? = nil) {
                self.key = key
                self.description = description
            }
        }

        /// Your own name for the question, to find its answer by.
        public var id: String
        /// What is asked, and how it can be answered.
        public var kind: Kind

        /// Creates a question.
        public init(id: String, kind: Kind) {
            self.id = id
            self.kind = kind
        }

        /// A yes-or-no question, answered with the probability of yes.
        ///
        /// Describe both answers or neither: OpenRouter refuses one without the other.
        ///
        /// - Parameters:
        ///   - id: Your own name for the question.
        ///   - instructions: The question, such as "Does this need a reply today?"
        ///   - whenTrue: What counts as a yes.
        ///   - whenFalse: What counts as a no.
        public static func predicate(
            _ id: String, _ instructions: String, whenTrue: String? = nil, whenFalse: String? = nil,
        ) -> Question {
            Question(id: id, kind: .predicate(instructions: instructions, whenTrue: whenTrue, whenFalse: whenFalse))
        }

        /// A question answered with one of several options.
        ///
        /// On a close call, the order of the options can change the answer. They are sent as you order them.
        ///
        /// - Parameters:
        ///   - id: Your own name for the question.
        ///   - instructions: The question, such as "Which team handles this?"
        ///   - options: What to choose from.
        public static func choice(_ id: String, _ instructions: String, options: [Option]) -> Question {
            Question(id: id, kind: .choice(instructions: instructions, options: options))
        }

        /// A question answered with a position on a scale.
        ///
        /// - Parameters:
        ///   - id: Your own name for the question.
        ///   - instructions: The question, such as "How frustrated is the customer?"
        ///   - levels: A description of each level, from lowest to highest.
        public static func score(_ id: String, _ instructions: String, levels: [String]) -> Question {
            Question(id: id, kind: .score(instructions: instructions, levels: levels))
        }
    }
}
