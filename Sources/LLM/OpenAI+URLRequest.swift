//
//  OpenAI+URLRequest.swift
//  LLM
//
//  Builds the HTTP request shared by the chat, streaming, embedding and catalog calls.
//

import Foundation
#if canImport(FoundationNetworking)
    import FoundationNetworking
#endif

extension LLM.OpenAICompatibleAPI {
    /// Builds an authenticated JSON `POST` request.
    ///
    /// - Parameter timeout: How long to wait without receiving any data, in seconds.
    ///   `nil` keeps Foundation's default of 60 seconds.
    func urlRequest(path: String, body: Data, timeout: TimeInterval?) -> URLRequest {
        var request = authenticated(baseURL.appending(path: path), timeout: timeout)
        request.httpMethod = "POST"
        request.addValue("application/json", forHTTPHeaderField: "Content-Type")
        request.httpBody = body
        return request
    }

    /// Builds an authenticated `GET` request. The timeout works as it does for a `POST`.
    func urlRequest(path: String, query: [URLQueryItem], timeout: TimeInterval?) -> URLRequest {
        let url = baseURL.appending(path: path)
        return authenticated(query.isEmpty ? url : url.appending(queryItems: query), timeout: timeout)
    }

    private func authenticated(_ url: URL, timeout: TimeInterval?) -> URLRequest {
        var request = URLRequest(url: url)
        if let timeout {
            request.timeoutInterval = timeout
        }
        for (header, headerValue) in headers ?? [:] {
            request.addValue(headerValue, forHTTPHeaderField: header)
        }
        // Keys read from a file often end in a line break, which can't be sent.
        switch authenticationMethod {
        case let .bearer(apiKey):
            request.addValue("Bearer \(apiKey.trimmingCharacters(in: .whitespacesAndNewlines))", forHTTPHeaderField: "Authorization")
        case let .xApiKey(apiKey):
            request.addValue(apiKey.trimmingCharacters(in: .whitespacesAndNewlines), forHTTPHeaderField: "x-api-key")
        case .none:
            break
        }
        return request
    }
}
