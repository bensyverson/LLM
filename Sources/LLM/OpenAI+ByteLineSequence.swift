//
//  OpenAI+ByteLineSequence.swift
//  LLM
//

extension LLM.OpenAICompatibleAPI {
    /// Splits a byte stream into lines, keeping the empty ones.
    ///
    /// Server-Sent Events end with a blank line. Foundation's `AsyncLineSequence` drops
    /// blank lines, which would hold back every event until the next one begins, or
    /// until the stream ends when events have no `event:` field.
    struct ByteLineSequence<Bytes: AsyncSequence>: AsyncSequence where Bytes.Element == UInt8 {
        typealias Element = String

        let bytes: Bytes

        func makeAsyncIterator() -> AsyncIterator {
            AsyncIterator(bytes: bytes.makeAsyncIterator())
        }

        struct AsyncIterator: AsyncIteratorProtocol {
            var bytes: Bytes.AsyncIterator
            var buffer: [UInt8] = []

            mutating func next() async throws -> String? {
                while let byte = try await bytes.next() {
                    if byte == UInt8(ascii: "\n") {
                        return takeLine()
                    }
                    buffer.append(byte)
                }
                return buffer.isEmpty ? nil : takeLine()
            }

            private mutating func takeLine() -> String {
                if buffer.last == UInt8(ascii: "\r") {
                    buffer.removeLast()
                }
                defer { buffer.removeAll(keepingCapacity: true) }
                return String(decoding: buffer, as: UTF8.self)
            }
        }
    }
}
