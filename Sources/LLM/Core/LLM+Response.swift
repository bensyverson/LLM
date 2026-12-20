//
//  LLM+Response.swift
//  LLM
//

import Foundation

public extension LLM {
    /// A model's reply, in terms that don't depend on the provider.
    struct Response: Friendly {
        /// The reply, ready to append to the history as it is.
        public var message: Message
        /// Why the model stopped.
        public var stopReason: StopReason
        /// The tokens this request used.
        public var usage: Usage
        /// The model that answered, as the provider names it.
        public var model: String
        /// The provider's id for the request, for support and logs.
        public var requestID: String?
        /// The spoken reply, if ``Request/audio`` asked for one.
        ///
        /// What was said is in ``text`` too, and only that goes into ``message``. Later turns
        /// carry the words rather than the sound.
        public var audio: AudioClip?
        /// Anything worth knowing that didn't stop the reply, such as why the model refused.
        public var warnings: [String]

        /// Creates a reply, for tests and previews.
        public init(
            message: Message,
            stopReason: StopReason,
            usage: Usage,
            model: String,
            requestID: String? = nil,
            audio: AudioClip? = nil,
            warnings: [String] = [],
        ) {
            self.message = message
            self.stopReason = stopReason
            self.usage = usage
            self.model = model
            self.requestID = requestID
            self.audio = audio
            self.warnings = warnings
        }

        /// All the text, joined, or `nil` if there is none.
        public var text: String? {
            joinedText { _ in true }
        }

        /// The text without any commentary, or `nil` if there is none.
        /// The same as ``text`` when the provider doesn't label its text.
        public var finalAnswer: String? {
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
        public var reasoning: String? {
            let pieces = message.content.compactMap { block in
                if case let .reasoning(text, _) = block, !text.isEmpty {
                    text
                } else {
                    nil
                }
            }
            return pieces.isEmpty ? nil : pieces.joined(separator: "\n\n")
        }

        /// The tools the model wants run. Answer every one with a ``ToolResult``.
        public var toolCalls: [OpenAICompatibleAPI.ToolCall] {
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
        /// More of the reply's text.
        case text(String, phase: Phase? = nil)
        /// More of the model's reasoning, as it arrives. Separate thoughts are a blank line apart.
        case reasoning(String)
        /// More of a tool call: its id and name first, then its arguments in fragments.
        case toolCall(ToolCallDelta)
        /// More of a spoken reply, ready to play after what came before. Its words arrive as ``text(_:phase:)``.
        ///
        /// Only ``AudioFormat/pcm16`` arrives piece by piece. Other formats come as one whole file.
        case audio(Data)
        /// The complete reply. Always the last event.
        case completed(Response)
    }

    /// Token counts, with cached input separated out.
    struct Usage: Friendly {
        /// Input that was neither read from nor written to the cache.
        public var inputTokens: Int
        /// Everything the model wrote, its reasoning included.
        public var outputTokens: Int
        /// Input read from the cache, at a discount.
        public var cacheReadTokens: Int
        /// Input written to the cache for later requests.
        public var cacheWriteTokens: Int
        /// The part of ``outputTokens`` spent on reasoning.
        public var reasoningTokens: Int

        /// Creates token counts.
        public init(
            inputTokens: Int = 0,
            outputTokens: Int = 0,
            cacheReadTokens: Int = 0,
            cacheWriteTokens: Int = 0,
            reasoningTokens: Int = 0,
        ) {
            self.inputTokens = inputTokens
            self.outputTokens = outputTokens
            self.cacheReadTokens = cacheReadTokens
            self.cacheWriteTokens = cacheWriteTokens
            self.reasoningTokens = reasoningTokens
        }

        /// All input, cached or not: the size of the prompt.
        public var totalInputTokens: Int {
            inputTokens + cacheReadTokens + cacheWriteTokens
        }
    }
}
