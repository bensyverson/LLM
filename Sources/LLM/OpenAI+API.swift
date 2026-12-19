//
//  OpenAI+API.swift
//  LLM
//
//  Created by Ben Syverson on 2024-11-13.
//

import Foundation
#if canImport(FoundationNetworking)
    import FoundationNetworking
#endif

public extension LLM.OpenAICompatibleAPI {
    /// Sends a chat completion request and returns the parsed response with HTTP metadata.
    ///
    /// - Parameter body: JSON-encoded request body.
    /// - Returns: A tuple of the decoded response and the raw HTTP response (for header inspection).
    /// - Throws: ``OpenAIError/badResponse(_:)`` if the response isn't HTTP,
    ///   ``OpenAIError/badResponseCode(_:)`` on non-200 status codes, or
    ///   ``OpenAIError/providerError(code:message:)`` if a 200 response reports an error.
    func chatCompletion(with body: Data) async throws -> (ChatCompletionResponse, HTTPURLResponse) {
        try await chatCompletion(with: body, timeout: nil)
    }

    /// Generates an embedding vector for the given input.
    ///
    /// - Parameter body: JSON-encoded embedding request body.
    /// - Returns: The embedding as an array of floats.
    /// - Throws: ``OpenAIError/noEmbedding`` if the response contains no embedding data.
    func embedding(for body: Data) async throws -> [Float] {
        try await embedding(for: body, timeout: nil)
    }

    /// Builds a one-shot chat completion request with a system message and user prompt.
    ///
    /// - Parameters:
    ///   - model: The model to use. Defaults to GPT-4o Mini.
    ///   - systemMessage: The system message content.
    ///   - prompt: The user prompt.
    /// - Returns: A configured ``ChatCompletion`` ready to encode and send.
    static func oneShot(
        model: ModelName = .gpt4oMini,
        systemMessage: String,
        prompt: String,
    ) -> ChatCompletion {
        ChatCompletion(
            model: model,
            messages: [
                ChatMessage(content: systemMessage, role: .system),
                ChatMessage(content: prompt, role: .user),
            ],
        )
    }
}

// MARK: - Implementation

extension LLM.OpenAICompatibleAPI {
    func chatCompletion(with body: Data, timeout: TimeInterval?) async throws -> (ChatCompletionResponse, HTTPURLResponse) {
        let request = urlRequest(path: chatEndpoint, body: body, timeout: timeout)
        let (data, response) = try await URLSession.shared.data(for: request)

        guard let httpResponse = response as? HTTPURLResponse else {
            throw OpenAIError.badResponse(response)
        }
        let statusCode = httpResponse.statusCode

        guard statusCode == 200 else {
            if let errorBody = String(data: data, encoding: .utf8) {
                FileHandle.standardError.write(Data("[LLM] HTTP \(statusCode): \(errorBody)\n".utf8))
            }
            throw OpenAIError.badResponseCode(statusCode)
        }

        if let error = ProviderErrorBody.find(in: data) {
            throw error.asOpenAIError
        }

        let decoder = JSONDecoder()
        decoder.dataDecodingStrategy = .base64
        let decoded = try decoder.decode(ChatCompletionResponse.self, from: data)
        // Decoding tolerates missing fields, so make sure this was a completion at all.
        guard decoded.choices != nil || decoded.content != nil else {
            throw DecodingError.dataCorrupted(DecodingError.Context(
                codingPath: [],
                debugDescription: "The response has neither choices nor content",
            ))
        }
        return (decoded, httpResponse)
    }

    func embedding(for body: Data, timeout: TimeInterval?) async throws -> [Float] {
        let request = urlRequest(path: "v1/embeddings", body: body, timeout: timeout)
        let (data, _) = try await URLSession.shared.data(for: request)
        let response = try JSONDecoder().decode(EmbeddingList.self, from: data)
        guard let embedding = response.data.first?.embedding else {
            throw OpenAIError.noEmbedding
        }
        return embedding
    }
}
