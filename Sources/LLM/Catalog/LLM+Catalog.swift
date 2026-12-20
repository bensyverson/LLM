//
//  LLM+Catalog.swift
//  LLM
//
//  Asks providers which models they have. Nothing else in the library makes these requests.
//

import Foundation

public extension LLM {
    /// Asks the provider for the models it offers, in its own order.
    ///
    /// The list can include models that don't chat, such as embedding models. OpenRouter's has
    /// only those that answer in text; ``modelInfo(for:)`` finds its others.
    ///
    /// - Throws: ``APIError`` if the request fails, or `CancellationError` if the task is cancelled.
    func models() async throws -> [ModelInfo] {
        try await reportingFailures {
            let format = provider.catalogFormat
            var models: [ModelInfo] = []
            var seen: Set<OpenAICompatibleAPI.ModelName> = []
            var query: [URLQueryItem]? = format.firstPage
            while let page = query {
                let (body, data) = try await catalog(path: "v1/models", query: page)
                guard let entries = body["data"]?.arrayValue else {
                    throw APIError(kind: .malformedResponse, message: "The reply isn't a list of models.", body: data)
                }
                let new = entries.compactMap(format.info).filter { seen.insert($0.id).inserted }
                models += new
                // A page with nothing new would otherwise be followed by itself for ever.
                query = new.isEmpty ? nil : format.nextPage(after: body)
            }
            return models
        }
    }

    /// Asks the provider about one model.
    ///
    /// Pass the facts along to have requests checked before they are sent:
    ///
    /// ```swift
    /// let info = try await llm.modelInfo(for: "mistral-5-flash")
    /// let request = LLM.Request(model: info.id, user: "Hi", effort: .medium, facts: info.facts)
    /// try await llm.send(request) // throws: "mistral-5-flash accepts effort low, high or max, not medium."
    /// ```
    ///
    /// Catalogs differ in how much they say. OpenAI's gives little beyond the name.
    ///
    /// - Throws: ``APIError``, of kind ``APIError/Kind/notFound`` if the provider has no such model,
    ///   or `CancellationError` if the task is cancelled.
    func modelInfo(for model: OpenAICompatibleAPI.ModelName) async throws -> ModelInfo {
        let format = provider.catalogFormat
        // Many local servers list their models but can't look one up.
        guard let path = format.path(for: model) else {
            let models = try await models()
            guard let info = models.first(where: { $0.id == model }) else {
                let names = models.map(\.id.rawValue).joined(separator: ", ")
                throw APIError(
                    kind: .notFound,
                    message: "The server has no model named \(model.rawValue). It lists: \(names.isEmpty ? "nothing" : names).",
                )
            }
            return info
        }
        return try await reportingFailures {
            let (body, data) = try await catalog(path: path, query: [])
            guard let info = format.info(format == .openRouter ? body["data"] ?? .null : body) else {
                throw APIError(kind: .malformedResponse, message: "The reply doesn't describe a model.", body: data)
            }
            return info
        }
    }

    private func catalog(path: String, query: [URLQueryItem]) async throws -> (JSONValue, text: String) {
        let (reply, data) = try await transport.data(for: providerApi.urlRequest(path: path, query: query, timeout: timeout))
        guard reply.isSuccess else {
            throw APIError(reply: reply, body: data)
        }
        // Anything that isn't JSON is reported by the caller, as missing what it looked for.
        return ((try? JSONDecoder().decode(JSONValue.self, from: data)) ?? .null, String(decoding: data, as: UTF8.self))
    }
}
