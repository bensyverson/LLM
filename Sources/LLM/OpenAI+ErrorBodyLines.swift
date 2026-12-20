//
//  OpenAI+ErrorBodyLines.swift
//  LLM
//

import Foundation

extension LLM.OpenAICompatibleAPI {
    /// Passes on the lines of a stream, and throws at the end if they were an error in plain JSON instead.
    ///
    /// Some servers answer a streaming request with a 200 and `{"error": …}`. An event parser
    /// skips lines that aren't event fields, so the reply would look empty but complete.
    struct ErrorBodyLines<Lines: AsyncSequence>: AsyncSequence where Lines.Element == String {
        typealias Element = String

        let lines: Lines

        func makeAsyncIterator() -> AsyncIterator {
            AsyncIterator(lines: lines.makeAsyncIterator())
        }

        struct AsyncIterator: AsyncIteratorProtocol {
            var lines: Lines.AsyncIterator
            /// The lines so far, or `nil` once an event shows that this is a real stream.
            var body: [String]? = []

            mutating func next() async throws -> String? {
                guard let line = try await lines.next() else {
                    let text = body?.joined(separator: "\n") ?? ""
                    body = nil
                    if let error = ProviderErrorBody.find(in: Data(text.utf8)) {
                        throw error.asOpenAIError
                    }
                    return nil
                }
                if line.hasPrefix("data:") || line.hasPrefix("event:") {
                    body = nil
                } else if !line.hasPrefix(":") {
                    body?.append(line)
                }
                return line
            }
        }
    }
}
