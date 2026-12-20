//
//  LinuxLineTests.swift
//  LLMTests
//
//  Splitting the chunks Linux's HTTP client delivers into lines.
//

#if canImport(AsyncHTTPClient)
    @testable import LLM
    import NIOCore
    import Testing

    @Suite("Lines from chunks")
    struct LinuxLineTests {
        private func lines(_ chunks: [[UInt8]]) async throws -> [String] {
            let body = AsyncStream<ByteBuffer> { continuation in
                for chunk in chunks {
                    continuation.yield(ByteBuffer(bytes: chunk))
                }
                continuation.finish()
            }
            var lines: [String] = []
            for try await line in ByteBufferLineSequence(body: body) {
                lines.append(line)
            }
            return lines
        }

        @Test func `lines span chunks, and blank ones are kept`() async throws {
            #expect(try await lines([Array("data: a".utf8), Array("b\n\ndata: c\n".utf8), Array("\nrest".utf8)])
                == ["data: ab", "", "data: c", "", "rest"])
        }

        @Test func `a character split between chunks survives`() async throws {
            let bytes = Array("né🙂\n".utf8)
            for cut in bytes.indices {
                #expect(try await lines([Array(bytes[..<cut]), Array(bytes[cut...])]) == ["né🙂"])
            }
        }

        @Test func `Windows line endings split lines, even between chunks`() async throws {
            #expect(try await lines([Array("a\r\n\r\nb\r\n".utf8)]) == ["a", "", "b"])
            #expect(try await lines([Array("a\r".utf8), Array("\nb".utf8)]) == ["a", "b"])
        }
    }
#endif
