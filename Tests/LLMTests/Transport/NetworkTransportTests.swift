//
//  NetworkTransportTests.swift
//  LLMTests
//
//  The neutral core's real transport, against a stand-in server.
//

#if !canImport(FoundationNetworking)
    import Foundation
    @testable import LLM
    import Testing

    @Suite("Network transport")
    struct NetworkTransportTests {
        @Test func `a line is delivered while the connection is still open, blank ones included`() async throws {
            let server = StubServer(chunks: ["data: 1\n\n"], finishes: false)
            let received = try await withTimeLimit {
                let (reply, lines) = try await NetworkTransport().lines(for: URLRequest(url: server.url))
                var received = ["\(reply.status)"]
                for try await line in lines {
                    received.append(line)
                    if received.count == 3 {
                        break
                    }
                }
                return received
            }
            #expect(received == ["200", "data: 1", ""])
        }

        @Test func `dropping the lines cancels the request`() async throws {
            let server = StubServer(chunks: ["data: 1\n\n"], finishes: false)
            try await withTimeLimit {
                let (_, lines) = try await NetworkTransport().lines(for: URLRequest(url: server.url))
                for try await _ in lines {
                    break
                }
            }
            try await withTimeLimit {
                while !server.wasStopped {
                    try await Task.sleep(for: .milliseconds(5))
                }
            }
            #expect(server.wasStopped)
        }

        @Test func `an unsuccessful reply is returned with its headers, not thrown`() async throws {
            let server = StubServer(status: 429, chunks: ["slow down"])
            let (reply, data) = try await NetworkTransport().data(for: URLRequest(url: server.url))
            #expect(reply.status == 429)
            #expect(reply["content-type"] == "text/event-stream")
            #expect(String(decoding: data, as: UTF8.self) == "slow down")
        }
    }
#endif
