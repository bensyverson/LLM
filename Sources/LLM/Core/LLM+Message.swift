//
//  LLM+Message.swift
//  LLM
//

import Foundation

extension LLM {
    /// One turn of a conversation: content blocks in the order they were written.
    struct Message: Friendly {
        enum Role: String, Friendly {
            case user, assistant
        }

        var role: Role
        var content: [Block]

        static func user(_ text: String) -> Message {
            Message(role: .user, content: [.text(text)])
        }

        static func user(_ content: [Block]) -> Message {
            Message(role: .user, content: content)
        }

        static func toolResults(_ results: [ToolResult]) -> Message {
            Message(role: .user, content: results.map(Block.toolResult))
        }
    }

    /// What a tool returned, matched to the call that asked for it.
    struct ToolResult: Friendly {
        var id: String
        var content: [Block]
        var isError: Bool = false
    }

    /// An API format.
    enum Wire: String, Friendly {
        case messages, responses, chatCompletions
    }

    /// Provider data the library doesn't interpret. It is sent back as it came,
    /// and only to the API format that produced it.
    struct Opaque: Friendly {
        var wire: Wire
        var json: JSONValue
    }
}
