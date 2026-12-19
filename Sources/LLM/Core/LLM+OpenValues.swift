//
//  LLM+OpenValues.swift
//  LLM
//
//  Open strings rather than enums, so a provider's new value needs no release.
//

import Foundation

extension LLM {
    /// How hard a model should think. Models differ in which values they accept.
    struct Effort: RawRepresentable, Friendly {
        var rawValue: String

        static let none = Effort(rawValue: "none")
        static let minimal = Effort(rawValue: "minimal")
        static let low = Effort(rawValue: "low")
        static let medium = Effort(rawValue: "medium")
        static let high = Effort(rawValue: "high")
        static let xhigh = Effort(rawValue: "xhigh")
        static let max = Effort(rawValue: "max")
    }

    /// The part a piece of text plays in a reply. Only OpenAI labels text so far.
    struct Phase: RawRepresentable, Friendly {
        var rawValue: String

        /// Remarks made along the way, such as before a tool call.
        static let commentary = Phase(rawValue: "commentary")
        static let finalAnswer = Phase(rawValue: "final_answer")
    }

    /// Why a model stopped. Reasons the library doesn't know keep the provider's name.
    struct StopReason: RawRepresentable, Friendly {
        var rawValue: String

        static let endTurn = StopReason(rawValue: "end_turn")
        static let toolUse = StopReason(rawValue: "tool_use")
        static let maxTokens = StopReason(rawValue: "max_tokens")
        static let stopSequence = StopReason(rawValue: "stop_sequence")
        static let refusal = StopReason(rawValue: "refusal")
    }
}
