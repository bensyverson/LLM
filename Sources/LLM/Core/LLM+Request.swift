//
//  LLM+Request.swift
//  LLM
//
//  The provider-neutral request. Internal until every wire supports it.
//

import Foundation

extension LLM {
    /// One request to a model, in terms that don't depend on the provider.
    struct Request: Friendly {
        /// Whether to ask the provider for reasoning people can read.
        enum ReasoningDisplay: String, Friendly {
            case summarized, omitted
        }

        /// Whether to mark the prompt for caching. Only Anthropic needs to be asked.
        enum Caching: Friendly {
            case automatic(ttl: OpenAICompatibleAPI.CacheControl.TTL? = nil)
            case off
        }

        /// The exact model to use. There is no default.
        var model: OpenAICompatibleAPI.ModelName
        var system: String?
        var messages: [Message]
        var tools: [OpenAICompatibleAPI.ToolDefinition] = []
        var toolChoice: OpenAICompatibleAPI.ToolChoice?
        var parallelToolCalls: Bool?
        /// How hard the model should think. `nil` leaves it to the provider.
        var effort: Effort?
        var reasoningDisplay: ReasoningDisplay = .summarized
        var maxOutputTokens: Int?
        var temperature: Double?
        var topP: Double?
        var stopSequences: [String] = []
        var caching: Caching = .automatic()
        /// Members added to the body as they are, replacing any the library would send.
        var extraBody: [String: JSONValue] = [:]

        init(model: OpenAICompatibleAPI.ModelName, system: String? = nil, messages: [Message]) {
            self.model = model
            self.system = system
            self.messages = messages
        }

        init(model: String, system: String? = nil, messages: [Message]) {
            self.init(model: OpenAICompatibleAPI.ModelName(rawValue: model), system: system, messages: messages)
        }

        init(model: String, system: String? = nil, user: String) {
            self.init(model: model, system: system, messages: [.user(user)])
        }
    }
}
