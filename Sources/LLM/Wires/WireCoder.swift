//
//  WireCoder.swift
//  LLM
//

import Foundation

/// Translates between the neutral types and one API format.
protocol WireCoder {
    associatedtype Stream: ReplyStream

    /// The endpoint, relative to the provider's base URL.
    static var path: String { get }

    /// Headers the format needs, whichever provider serves it.
    static var headers: [String: String] { get }

    /// Whether the reply can be streamed, as it is unless the API won't.
    static func canStream(_ request: LLM.Request) -> Bool

    /// The exact bytes to post.
    static func body(for request: LLM.Request, streaming: Bool) throws -> Data

    /// Reads a whole, successful HTTP reply.
    static func response(from data: Data, reply: HTTPReply) throws -> LLM.Response
}

/// Turns the events of a streamed reply into deltas, then into the same ``LLM/Response``
/// the whole reply would have given.
protocol ReplyStream {
    init(reply: HTTPReply)

    /// The complete reply, once the final event has arrived.
    var response: LLM.Response? { get }

    /// Takes one event's `data:` payload and returns the deltas it carries.
    ///
    /// - Throws: ``LLM/APIError`` if the event reports that the reply failed.
    mutating func receive(_ payload: String) throws -> [LLM.Event]

    /// Takes the marker some servers end a stream with, which tells a finished one from one that broke off.
    mutating func receiveDone()

    /// Called when the stream ends without having completed the reply. Formats with no final
    /// event complete it here, if enough of it arrived.
    mutating func close() throws
}

extension WireCoder {
    static var headers: [String: String] {
        [:]
    }

    static func canStream(_: LLM.Request) -> Bool {
        true
    }
}

extension ReplyStream {
    mutating func receiveDone() {}

    mutating func close() throws {}
}

/// Puts a blank line before each new thought, matching ``LLM/Response/reasoning``.
struct ThoughtSeparator {
    private var current: [Int]?

    /// - Parameter thought: Where in the reply the delta's thought sits.
    mutating func separate(_ delta: String, thought: [Int]) -> String {
        defer { current = thought }
        return current == nil || current == thought ? delta : "\n\n" + delta
    }
}
