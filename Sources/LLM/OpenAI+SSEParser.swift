//
//  OpenAI+SSEParser.swift
//  LLM
//
//  Created by Claude on 2026-02-22.
//

import Foundation
#if canImport(FoundationNetworking)
    import FoundationNetworking
#endif

public extension LLM.OpenAICompatibleAPI {
    /// A single Server-Sent Event with an optional event type and data payload.
    struct SSEEvent: Sendable {
        /// The event type (from `event:` field), or `nil` if not specified.
        public let event: String?
        /// The event data (from `data:` field(s)).
        public let data: String
    }

    /// An async sequence that parses Server-Sent Events from a stream of lines.
    struct SSEParser<Lines: AsyncSequence>: AsyncSequence where Lines.Element == String {
        public typealias Element = SSEEvent

        let lines: Lines
        /// Whether the `[DONE]` that ends OpenAI-style streams is an event too. If not, the sequence just ends.
        var includesDone = false

        public func makeAsyncIterator() -> AsyncIterator {
            AsyncIterator(lines: lines.makeAsyncIterator(), includesDone: includesDone)
        }

        public struct AsyncIterator: AsyncIteratorProtocol {
            var linesIterator: Lines.AsyncIterator
            let includesDone: Bool
            var finished = false
            /// Lines before the first event that aren't part of one, such as an error sent instead of a stream.
            var strayLines: [String] = []
            private var hasData = false
            private var isAtStart = true

            init(lines: Lines.AsyncIterator, includesDone: Bool = false) {
                linesIterator = lines
                self.includesDone = includesDone
            }

            public mutating func next() async throws -> SSEEvent? {
                guard !finished else { return nil }

                var currentEvent: String?
                var dataLines: [String] = []

                while var line = try await linesIterator.next() {
                    // A stream may open with a byte order mark.
                    if isAtStart, line.unicodeScalars.first == "\u{FEFF}" {
                        line.unicodeScalars.removeFirst()
                    }
                    isAtStart = false

                    // Skip comments
                    if line.hasPrefix(":") {
                        continue
                    }

                    // Empty line = dispatch event
                    if line.isEmpty {
                        guard !dataLines.isEmpty else { continue }
                        let data = dataLines.joined(separator: "\n")
                        dataLines = []

                        // [DONE] signals end of stream (OpenAI convention)
                        if data == "[DONE]" {
                            finished = true
                            return includesDone ? SSEEvent(event: nil, data: data) : nil
                        }

                        let event = SSEEvent(event: currentEvent, data: data)
                        currentEvent = nil
                        return event
                    }

                    // Parse field
                    if line.hasPrefix("event:") {
                        // If we already have data buffered, dispatch the previous event
                        // before starting a new one (handles streams without blank separators)
                        if !dataLines.isEmpty {
                            let data = dataLines.joined(separator: "\n")
                            dataLines = []
                            if data == "[DONE]" {
                                finished = true
                                return includesDone ? SSEEvent(event: nil, data: data) : nil
                            }
                            let event = SSEEvent(event: currentEvent, data: data)
                            currentEvent = String(line.dropFirst(6)).trimmingCharacters(in: CharacterSet.whitespaces)
                            return event
                        }
                        currentEvent = String(line.dropFirst(6)).trimmingCharacters(in: CharacterSet.whitespaces)
                    } else if line.hasPrefix("data:") {
                        hasData = true
                        dataLines.append(String(line.dropFirst(5)).trimmingCharacters(in: CharacterSet.whitespaces))
                    } else if line.hasPrefix("id:") || line.hasPrefix("retry:") {
                        // Ignored per SSE spec
                    } else if !hasData {
                        strayLines.append(line)
                    }
                }

                // Stream ended — dispatch any remaining buffered data
                if !dataLines.isEmpty {
                    let data = dataLines.joined(separator: "\n")
                    if data == "[DONE]" {
                        finished = true
                        return includesDone ? SSEEvent(event: nil, data: data) : nil
                    }
                    finished = true
                    return SSEEvent(event: currentEvent, data: data)
                }

                finished = true
                return nil
            }
        }
    }
}

#if !canImport(AsyncHTTPClient)

    // MARK: - Convenience initializer for URLSession.AsyncBytes

    public extension LLM.OpenAICompatibleAPI.SSEParser where Lines == AsyncLineSequence<URLSession.AsyncBytes> {
        init(bytes: URLSession.AsyncBytes) {
            self.init(lines: bytes.lines)
        }
    }
#endif
