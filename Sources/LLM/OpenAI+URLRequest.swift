//
//  OpenAI+URLRequest.swift
//  LLM
//
//  Builds the HTTP request shared by the chat, streaming and embedding calls.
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
        var request = URLRequest(url: baseURL.appending(path: path))
        request.httpMethod = "POST"
        if let timeout {
            request.timeoutInterval = timeout
        }
        request.addValue("application/json", forHTTPHeaderField: "Content-Type")
        for (header, headerValue) in headers ?? [:] {
            request.addValue(headerValue, forHTTPHeaderField: header)
        }
        switch authenticationMethod {
        case let .bearer(apiKey):
            request.addValue("Bearer \(apiKey)", forHTTPHeaderField: "Authorization")
        case let .xApiKey(apiKey):
            request.addValue(apiKey, forHTTPHeaderField: "x-api-key")
        case .none:
            break
        }
        request.httpBody = body
        return request
    }
}
