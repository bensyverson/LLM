//
//  LinuxStreamTests.swift
//  LLMTests
//
//  Streaming on Linux over a real connection. Apple platforms use StubServer instead.
//

#if canImport(AsyncHTTPClient)
    import Foundation
    import FoundationNetworking
    @testable import LLM
    import NIOCore
    import NIOPosix
    import Synchronization
    import Testing

    /// Answers every connection with the same chunks, a moment apart.
    private final class LocalServer: Sendable {
        let channel: any Channel
        private let open = Mutex(0)

        var openConnections: Int {
            open.withLock { $0 }
        }

        var url: URL {
            URL(string: "http://127.0.0.1:\(channel.localAddress!.port!)/")!
        }

        /// - Parameter finishes: When false, the connection stays open after the last chunk.
        static func start(status: String = "200 OK", chunks: [[UInt8]], finishes: Bool = true) async throws -> LocalServer {
            let box = Mutex<LocalServer?>(nil)
            let channel = try await ServerBootstrap(group: MultiThreadedEventLoopGroup.singleton)
                .childChannelInitializer { channel in
                    channel.eventLoop.makeCompletedFuture {
                        try channel.pipeline.syncOperations.addHandler(Responder(status: status, chunks: chunks, finishes: finishes) { change in
                            box.withLock { $0 }?.open.withLock { $0 += change }
                        })
                    }
                }
                .bind(host: "127.0.0.1", port: 0).get()
            let server = LocalServer(channel)
            box.withLock { $0 = server }
            return server
        }

        private init(_ channel: any Channel) {
            self.channel = channel
        }

        private final class Responder: ChannelInboundHandler {
            typealias InboundIn = ByteBuffer
            typealias OutboundOut = ByteBuffer

            let status: String, chunks: [[UInt8]], finishes: Bool
            let count: @Sendable (Int) -> Void
            var hasAnswered = false

            init(status: String, chunks: [[UInt8]], finishes: Bool, count: @escaping @Sendable (Int) -> Void) {
                (self.status, self.chunks, self.finishes, self.count) = (status, chunks, finishes, count)
            }

            func channelRead(context: ChannelHandlerContext, data _: NIOAny) {
                guard !hasAnswered else { return }
                hasAnswered = true
                count(1)
                let channel = context.channel
                channel.writeAndFlush(ByteBuffer(string: "HTTP/1.1 \(status)\r\nconnection: close\r\nx-request-id: r\r\n\r\n"), promise: nil)
                for (index, chunk) in chunks.enumerated() {
                    channel.eventLoop.scheduleTask(in: .milliseconds(Int64(20 * (index + 1)))) {
                        channel.writeAndFlush(ByteBuffer(bytes: chunk), promise: nil)
                    }
                }
                if finishes {
                    channel.eventLoop.scheduleTask(in: .milliseconds(Int64(20 * (chunks.count + 1)))) {
                        channel.close(promise: nil)
                    }
                }
            }

            func channelInactive(context _: ChannelHandlerContext) {
                if hasAnswered {
                    count(-1)
                }
            }
        }
    }

    @Suite("Linux streaming", .timeLimit(.minutes(1)))
    struct LinuxStreamTests {
        /// A reply whose emoji is cut in half.
        private func reply() -> [[UInt8]] {
            let bytes = Array("""
            data: {"model":"m","choices":[{"index":0,"delta":{"content":"Hé🙂"}}]}\r
            \r
            data: {"model":"m","choices":[{"index":0,"delta":{"content":"!"},"finish_reason":"stop"}]}\r
            \r
            data: [DONE]\r
            \r\n
            """.utf8)
            let cut = bytes.firstIndex(of: 0xF0)! + 2
            return [Array(bytes[..<cut]), Array(bytes[cut...])]
        }

        @Test func `the new API streams`() async throws {
            let server = try await LocalServer.start(chunks: reply())
            let response = try await LLM(provider: .other(server.url, apiKey: nil)).send(.init(model: "m", user: "Hi"))
            #expect(response.text == "Hé🙂!")
            #expect(response.requestID == "r")
        }

        @Test func `the original API streams`() async throws {
            let server = try await LocalServer.start(chunks: reply())
            let llm = LLM(provider: .other(server.url, apiKey: nil))
            var text = ""
            var completed: LLM.ConversationResponse?
            for try await event in await llm.original.streamConversation(systemPrompt: "", userMessage: "Hi") {
                if case let .textDelta(delta) = event {
                    text += delta
                } else if case let .completed(response) = event {
                    completed = response
                }
            }
            #expect(text == "Hé🙂!")
            #expect(completed?.text == "Hé🙂!")
        }

        @Test func `a refused request says why`() async throws {
            let server = try await LocalServer.start(
                status: "400 Bad Request", chunks: [Array(#"{"error":{"message":"No such model"}}"#.utf8)],
            )
            let error = await #expect(throws: LLM.APIError.self) {
                try await LLM(provider: .other(server.url, apiKey: nil)).send(.init(model: "m", user: "Hi"))
            }
            #expect(error?.status == 400)
            #expect(error?.message == "No such model")
        }

        @Test func `text arrives while the connection is open, and dropping the stream closes it`() async throws {
            let server = try await LocalServer.start(chunks: [reply()[0] + reply()[1].prefix(30)], finishes: false)
            let llm = LLM(provider: .other(server.url, apiKey: nil))
            for try await event in llm.stream(.init(model: "m", user: "Hi")) {
                #expect(event == .text("Hé🙂"))
                #expect(server.openConnections == 1)
                break
            }
            while server.openConnections > 0 {
                try await Task.sleep(for: .milliseconds(5))
            }
        }
    }
#endif
