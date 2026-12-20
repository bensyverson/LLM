//
//  LLM+Opaque+Source.swift
//  LLM
//
//  Keeps provider data, such as signed reasoning, between us and the server it came from.
//

import Foundation

extension LLM.Provider {
    /// What ``LLM/Opaque/source`` says for replies from this provider: the host, port and path of its base URL.
    ///
    /// The path counts because one gateway can serve several providers. Anything that could hold a
    /// password or key, such as the query, is left out, because histories get stored.
    var source: String {
        let host = baseURL.host()?.lowercased() ?? ""
        let port = baseURL.port.map { ":\($0)" } ?? ""
        let path = baseURL.path().split(separator: "/").map { "/\($0)" }.joined()
        return host + port + path
    }

    private var baseURL: URL {
        switch self {
        case .openAI: LLM.OpenAICompatibleAPI.openAI(apiKey: "").baseURL
        case let .anthropic(_, baseURL): LLM.OpenAICompatibleAPI.anthropic(apiKey: "", baseURL: baseURL).baseURL
        case .mistral: LLM.OpenAICompatibleAPI.mistral(apiKey: "").baseURL
        case .openRouter: LLM.OpenAICompatibleAPI.openRouter(apiKey: "").baseURL
        case .lmStudio: LLM.OpenAICompatibleAPI.localhost(port: 1234).baseURL
        case let .localhost(port): LLM.OpenAICompatibleAPI.localhost(port: port).baseURL
        case let .other(url, _): url
        }
    }
}

extension LLM.Request {
    /// The request without provider data known to come from a server other than this provider's.
    func withoutForeignData(for provider: LLM.Provider) -> LLM.Request {
        let source = provider.source
        var request = self
        for index in request.messages.indices {
            request.messages[index].content = request.messages[index].content.compactMap { $0.withoutData(foreignTo: source) }
        }
        return request
    }
}

extension LLM.Response {
    /// The reply with its provider data marked as coming from this provider.
    func marked(from provider: LLM.Provider) -> LLM.Response {
        let source = provider.source
        var response = self
        response.message.content = message.content.map { block in
            switch block {
            case .reasoning(let text, var .some(replay)):
                replay.source = source
                return .reasoning(text: text, replay: replay)
            case var .opaque(opaque):
                opaque.source = source
                return .opaque(opaque)
            default:
                return block
            }
        }
        return response
    }
}

private extension LLM.Block {
    /// Returns `nil` if nothing is left. Reasoning keeps its readable text, which no provider is sent.
    func withoutData(foreignTo source: String) -> LLM.Block? {
        switch self {
        case let .opaque(opaque):
            return opaque.isForeign(to: source) ? nil : self
        case let .reasoning(text, .some(replay)) where replay.isForeign(to: source):
            return .reasoning(text: text, replay: nil)
        case var .toolResult(result):
            result.content = result.content.compactMap { $0.withoutData(foreignTo: source) }
            return .toolResult(result)
        default:
            return self
        }
    }
}

private extension LLM.Opaque {
    func isForeign(to source: String) -> Bool {
        self.source.map { $0 != source } ?? false
    }
}
