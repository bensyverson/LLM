//
//  LLM+Block.swift
//  LLM
//

import Foundation

public extension LLM {
    /// A piece of a message.
    enum Block: Hashable, Sendable {
        /// Text, with the part it plays in the reply if the provider said.
        case text(String, phase: Phase? = nil)
        /// An image, as file data of the given type, such as `image/png`. It is sent at full size.
        case image(data: Data, mediaType: String)
        /// A document, usually a PDF.
        case document(data: Data, mediaType: String, title: String?)
        /// A recording. Most providers take WAV and MP3, and Anthropic takes none.
        case audio(data: Data, format: AudioFormat)
        /// The model's request to run a tool.
        case toolCall(OpenAICompatibleAPI.ToolCall)
        /// The answer to a tool call.
        case toolResult(ToolResult)
        /// The model's reasoning: `text` is for people and may be empty, `replay` goes back to the provider untouched.
        case reasoning(text: String, replay: Opaque?)
        /// Something a provider sent that this version of the library doesn't recognize. It goes back as it came.
        case opaque(Opaque)
        /// A stored block that a newer version of the library wrote, whole.
        ///
        /// It comes from decoding a history, never from a provider, and encodes as the same object, so
        /// the newer version can read it again. It isn't sent.
        case unrecognized(JSONValue)
    }
}
