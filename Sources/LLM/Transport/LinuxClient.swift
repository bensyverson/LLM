//
//  LinuxClient.swift
//  LLM
//
//  The network on Linux, where URLSession can't stream, ignores our rules for redirects, drops the
//  body when it follows one, and counts timeouts in whole seconds.
//

#if canImport(AsyncHTTPClient)
    import AsyncHTTPClient
    import Foundation
    import FoundationNetworking
    import NIOCore
    import NIOHTTP1
    import NIOPosix
    import Synchronization

    /// Sends requests under the rules that URLSession follows on Apple platforms: a timeout limits
    /// silence, not the length of the reply, and redirects stay on the same server.
    enum LinuxClient {
        /// AsyncHTTPClient sets its timeouts per client, so there is one for each timeout in use. They last
        /// as long as the process, and hold no connections while idle.
        private static let clients = Mutex<[Int64: HTTPClient]>([:])

        private static let redirectLimit = 10

        /// Sends a request and returns once the reply's headers have arrived.
        static func execute(_ request: URLRequest) async throws -> HTTPClientResponse {
            guard var url = request.url else { throw URLError(.badURL) }
            var outgoing = HTTPClientRequest(url: url.absoluteString)
            outgoing.method = HTTPMethod(rawValue: request.httpMethod ?? "GET")
            for (name, value) in request.allHTTPHeaderFields ?? [:] {
                outgoing.headers.add(name: name, value: value)
            }
            if let body = request.httpBody {
                outgoing.body = .bytes(ByteBuffer(bytes: body))
            }

            let client = client(timeout: request.timeoutInterval)
            for _ in 0 ... redirectLimit {
                let response = try await reply(to: outgoing, from: client)
                guard [301, 302, 303, 307, 308].contains(response.status.code),
                      let location = response.headers.first(name: "location"),
                      let target = URL(string: location, relativeTo: url)?.absoluteURL, Redirects.allow(from: url, to: target)
                else { return response }

                url = target
                outgoing.url = target.absoluteString
                // As browsers and URLSession do, only 307 and 308 repeat a POST.
                if response.status.code <= 303, outgoing.method == .POST {
                    outgoing.method = .GET
                    outgoing.body = nil
                    outgoing.headers.remove(name: "content-type")
                }
            }
            throw URLError(.httpTooManyRedirects)
        }

        /// Sends a request and waits for the whole reply. Network failures are `URLError`s, as URLSession's are.
        static func data(for request: URLRequest) async throws -> (Data, HTTPURLResponse) {
            do {
                let reply = try await execute(request)
                var data = Data()
                for try await chunk in reply.body {
                    data.append(contentsOf: chunk.readableBytesView)
                }
                let headers = Dictionary(reply.headers.map { ($0.name, $0.value) }) { "\($0), \($1)" }
                guard let url = request.url, let response = HTTPURLResponse(
                    url: url, statusCode: Int(reply.status.code), httpVersion: "HTTP/1.1", headerFields: headers,
                ) else { throw URLError(.badServerResponse) }
                return (data, response)
            } catch let error as URLError {
                throw error
            } catch {
                let code: URLError.Code = if Task.isCancelled {
                    .cancelled
                } else if let failure = error as? HTTPClientError {
                    switch failure {
                    case .readTimeout, .writeTimeout, .connectTimeout, .deadlineExceeded: .timedOut
                    case .remoteConnectionClosed: .networkConnectionLost
                    default: .unknown
                    }
                } else {
                    switch error {
                    case is NIOConnectionError: .cannotConnectToHost
                    case let error as IOError: error.errnoCode == ECONNREFUSED ? .cannotConnectToHost : .networkConnectionLost
                    default: .unknown
                    }
                }
                throw URLError(code, userInfo: [NSLocalizedDescriptionKey: "\(error)"])
            }
        }

        private static func reply(to request: HTTPClientRequest, from client: HTTPClient) async throws -> HTTPClientResponse {
            do {
                // The client's own timeouts limit each silence. This limits the wait for the headers as a whole, so it must not.
                return try await client.execute(request, timeout: .hours(24 * 7))
            } catch let error as HTTPClientError
                where error.shortDescription == HTTPClientError.invalidHeaderFieldValues([]).shortDescription
            {
                // The original quotes the values, and one of them is the API key.
                throw HTTPClientError.invalidHeaderFieldValues([])
            }
        }

        private static func client(timeout: TimeInterval) -> HTTPClient {
            // Steps keep the number of clients small when timeouts are computed.
            let step = timeout < 10 ? 100.0 : 1000.0
            let milliseconds = Int64((min(max(timeout, 0.1), 604_800) * 1000 / step).rounded(.up) * step)
            return clients.withLock { clients in
                if let client = clients[milliseconds] {
                    return client
                }
                let client = HTTPClient(
                    eventLoopGroup: HTTPClient.defaultEventLoopGroup,
                    configuration: configuration(timeout: .milliseconds(milliseconds)),
                )
                clients[milliseconds] = client
                return client
            }
        }

        private static func configuration(timeout: TimeAmount) -> HTTPClient.Configuration {
            var pool = HTTPClient.Configuration.ConnectionPool(idleTimeout: .seconds(60))
            pool.concurrentHTTP1ConnectionsPerHostSoftLimit = .max
            // Otherwise a server that isn't there is tried again until the timeout.
            pool.retryConnectionEstablishment = false
            return HTTPClient.Configuration(
                redirectConfiguration: .disallow,
                timeout: .init(connect: timeout, read: timeout, write: timeout),
                connectionPool: pool,
                decompression: .enabled(limit: .none),
            )
        }
    }
#endif
