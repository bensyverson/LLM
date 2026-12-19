//
//  LLM+Response.swift
//  LLM
//

import Foundation

extension LLM {
    /// A model's reply, in terms that don't depend on the provider.
    struct Response: Friendly {
        /// The reply, ready to append to the history as it is.
        var message: Message
        var stopReason: StopReason
        var usage: Usage
        /// The model that answered, as the provider names it.
        var model: String
        var requestID: String?
        var warnings: [String] = []

        /// All the text, joined, or `nil` if there is none.
        var text: String? {
            joinedText { _ in true }
        }

        /// The text without any commentary, or `nil` if there is none.
        /// The same as ``text`` when the provider doesn't label its text.
        var finalAnswer: String? {
            joinedText { $0 != .commentary }
        }

        private func joinedText(where isIncluded: (Phase?) -> Bool) -> String? {
            let pieces = message.content.compactMap { block in
                if case let .text(text, phase) = block, isIncluded(phase) {
                    text
                } else {
                    nil
                }
            }
            return pieces.isEmpty ? nil : pieces.joined()
        }

        /// All the readable reasoning, with a blank line between separate thoughts, or `nil` if there is none.
        var reasoning: String? {
            let pieces = message.content.compactMap { block in
                if case let .reasoning(text, _) = block, !text.isEmpty {
                    text
                } else {
                    nil
                }
            }
            return pieces.isEmpty ? nil : pieces.joined(separator: "\n\n")
        }

        var toolCalls: [OpenAICompatibleAPI.ToolCall] {
            message.content.compactMap { block in
                if case let .toolCall(call) = block {
                    call
                } else {
                    nil
                }
            }
        }
    }

    /// Something that happened while a reply was streaming.
    enum Event: Friendly {
        case text(String, phase: Phase? = nil)
        case reasoning(String)
        case toolCall(ToolCallDelta)
        case completed(Response)
    }

    /// Token counts, with cached input separated out.
    struct Usage: Friendly {
        /// Input that was neither read from nor written to the cache.
        var inputTokens = 0
        var outputTokens = 0
        var cacheReadTokens = 0
        var cacheWriteTokens = 0
        /// The part of ``outputTokens`` spent on reasoning.
        var reasoningTokens = 0

        var totalInputTokens: Int {
            inputTokens + cacheReadTokens + cacheWriteTokens
        }
    }
}
