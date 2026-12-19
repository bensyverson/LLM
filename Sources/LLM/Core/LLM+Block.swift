//
//  LLM+Block.swift
//  LLM
//

import Foundation

extension LLM {
    /// A piece of a message. Its `Codable` form is in `LLM+Block+Codable.swift`.
    enum Block: Hashable, Sendable {
        /// Text, with the part it plays in the reply if the provider said.
        case text(String, phase: Phase? = nil)
        case image(data: Data, mediaType: String)
        case document(data: Data, mediaType: String, title: String?)
        case toolCall(OpenAICompatibleAPI.ToolCall)
        case toolResult(ToolResult)
        /// The model's reasoning: `text` is for people and may be empty, `replay` goes back to the provider untouched.
        case reasoning(text: String, replay: Opaque?)
        /// A block this version of the library doesn't recognize.
        case opaque(Opaque)
    }
}
