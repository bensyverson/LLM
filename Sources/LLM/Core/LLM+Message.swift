//
//  LLM+Message.swift
//  LLM
//

import Foundation

public extension LLM {
    /// One turn of a conversation: content blocks in the order they were written.
    ///
    /// Append a reply's ``Response/message`` to your history as it is. It carries the reasoning
    /// and signatures some providers need back, and they can refuse a history that was edited.
    struct Message: Friendly {
        /// Who wrote a turn. Tool results come from the user.
        public enum Role: String, Friendly {
            case user, assistant
        }

        /// Who wrote this turn.
        public var role: Role
        /// What the turn holds, in order.
        public var content: [Block]

        /// Creates a turn.
        public init(role: Role, content: [Block]) {
            self.role = role
            self.content = content
        }

        /// A user's turn holding only text.
        public static func user(_ text: String) -> Message {
            Message(role: .user, content: [.text(text)])
        }

        /// A user's turn holding text, images, documents or recordings.
        public static func user(_ content: [Block]) -> Message {
            Message(role: .user, content: content)
        }

        /// The answers to a reply's tool calls. Send all of them in one turn.
        public static func toolResults(_ results: [ToolResult]) -> Message {
            Message(role: .user, content: results.map(Block.toolResult))
        }
    }

    /// What a tool returned, matched to the call that asked for it.
    struct ToolResult: Friendly {
        /// The id of the ``OpenAICompatibleAPI/ToolCall`` this answers.
        public var id: String
        /// What the tool returned: text, or images, documents and recordings where the model takes them.
        public var content: [Block]
        /// Whether the tool failed. Only Anthropic has a field for this, so say what went wrong in ``content`` too.
        public var isError: Bool

        /// Creates the answer to a tool call.
        public init(id: String, content: [Block], isError: Bool = false) {
            self.id = id
            self.content = content
            self.isError = isError
        }
    }

    /// An API format.
    enum Wire: String, Friendly {
        /// Anthropic's Messages API.
        case messages
        /// OpenAI's Responses API.
        case responses
        /// OpenAI's Chat Completions API, which most other providers and local servers follow.
        case chatCompletions
    }

    /// Provider data the library doesn't interpret. It is sent back as it came,
    /// and only to the server and API format that produced it.
    struct Opaque: Friendly {
        /// The API format the data belongs to.
        public var wire: Wire
        /// The data itself.
        public var json: JSONValue
        /// The server the data came from: the host, port and path of its base URL, such as `api.openai.com`.
        ///
        /// The library fills this in on every reply. `nil` means unknown, and is sent to any server that speaks ``wire``.
        public var source: String?

        /// Creates a piece of provider data.
        public init(wire: Wire, json: JSONValue, source: String? = nil) {
            self.wire = wire
            self.json = json
            self.source = source
        }
    }
}
