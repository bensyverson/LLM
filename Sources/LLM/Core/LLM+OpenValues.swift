//
//  LLM+OpenValues.swift
//  LLM
//
//  Open strings rather than enums, so a provider's new value needs no release.
//

import Foundation

public extension LLM {
    /// How hard a model should think. Models differ in which values they accept.
    ///
    /// Use `Effort(rawValue:)` for a value that isn't listed here.
    struct Effort: RawRepresentable, Friendly {
        /// The value as providers spell it.
        public var rawValue: String

        /// Creates an effort from a provider's own value.
        public init(rawValue: String) {
            self.rawValue = rawValue
        }

        /// Don't think at all. Many models refuse this.
        ///
        /// This is sent as `none`, but isn't called that: in an optional place such as ``LLM/Request/effort``,
        /// `.none` means no value at all, so nothing would be sent.
        public static let off = Effort(rawValue: "none")
        /// Think as little as possible.
        public static let minimal = Effort(rawValue: "minimal")
        /// Think briefly, for speed and cost.
        public static let low = Effort(rawValue: "low")
        /// Balance depth against cost.
        public static let medium = Effort(rawValue: "medium")
        /// Think at length.
        public static let high = Effort(rawValue: "high")
        /// Think longer still, for long or difficult work.
        public static let xhigh = Effort(rawValue: "xhigh")
        /// Spare no effort.
        public static let max = Effort(rawValue: "max")
    }

    /// The part a piece of text plays in a reply. Only OpenAI labels text so far.
    struct Phase: RawRepresentable, Friendly {
        /// The label as the provider spells it.
        public var rawValue: String

        /// Creates a phase from a provider's own label.
        public init(rawValue: String) {
            self.rawValue = rawValue
        }

        /// Remarks made along the way, such as before a tool call.
        public static let commentary = Phase(rawValue: "commentary")
        /// The answer itself.
        public static let finalAnswer = Phase(rawValue: "final_answer")
    }

    /// Why a model stopped. Reasons the library doesn't know keep the provider's name.
    struct StopReason: RawRepresentable, Friendly {
        /// The reason's name.
        public var rawValue: String

        /// Creates a stop reason by name.
        public init(rawValue: String) {
            self.rawValue = rawValue
        }

        /// The model finished its turn.
        public static let endTurn = StopReason(rawValue: "end_turn")
        /// The model called a tool and waits for the result.
        public static let toolUse = StopReason(rawValue: "tool_use")
        /// The reply reached its token limit, and may have been cut off partway through a tool call.
        public static let maxTokens = StopReason(rawValue: "max_tokens")
        /// The model wrote one of the request's stop sequences. Only Anthropic tells this apart from ``endTurn``.
        public static let stopSequence = StopReason(rawValue: "stop_sequence")
        /// The model, or a filter in front of it, declined to answer.
        public static let refusal = StopReason(rawValue: "refusal")
    }
}
