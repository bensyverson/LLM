//
//  LLM+Request.swift
//  LLM
//

import Foundation

public extension LLM {
    /// One request to a model, in terms that don't depend on the provider.
    ///
    /// Only the model and the messages are required. Settings left at `nil` aren't sent, so the
    /// provider decides. Nothing you do set is dropped or adjusted: a model that refuses a
    /// setting says so in an ``APIError``.
    ///
    /// ```swift
    /// let request = LLM.Request(model: "claude-opus-5-5", system: "Be brief.", user: "Hello!", effort: .high)
    /// let response = try await llm.send(request)
    /// ```
    struct Request: Friendly {
        /// Whether to ask the provider for reasoning people can read.
        public enum ReasoningDisplay: String, Friendly {
            /// Ask for it wherever the provider has to be asked.
            case summarized
            /// Don't ask. Providers that return it unasked still do.
            case omitted
        }

        /// Whether to mark the prompt for caching. Only Claude needs to be asked, directly or through OpenRouter.
        public enum Caching: Friendly {
            /// Cache the system prompt and the conversation so far, for the given time or the provider's default.
            case automatic(ttl: OpenAICompatibleAPI.CacheControl.TTL? = nil)
            /// Don't ask for caching. Providers that cache unasked still do.
            case off
        }

        /// The exact model to use. There is no default.
        public var model: OpenAICompatibleAPI.ModelName
        /// Instructions that apply to the whole conversation.
        public var system: String?
        /// The conversation so far, ending with the turn to answer.
        public var messages: [Message]
        /// The tools the model may call.
        public var tools: [OpenAICompatibleAPI.ToolDefinition]
        /// Whether the model may, must or mustn't call a tool. `nil` leaves it to the provider.
        ///
        /// To forbid tools, write `OpenAICompatibleAPI.ToolChoice.none` in full: a bare `.none` here means `nil`.
        public var toolChoice: OpenAICompatibleAPI.ToolChoice?
        /// Whether the model may call several tools in one turn. `nil` leaves it to the provider.
        public var parallelToolCalls: Bool?
        /// How hard the model should think. `nil` leaves it to the provider.
        public var effort: Effort?
        /// Whether to ask for reasoning people can read.
        public var reasoningDisplay: ReasoningDisplay
        /// The most tokens the model may write, its reasoning included.
        ///
        /// Anthropic requires a limit, so there `nil` means the maximum given by ``facts``. Without those, it
        /// means the model's documented maximum if the library knows it, 64,000 for other current Claude
        /// models, and 16,384 for older or unknown ones.
        public var maxOutputTokens: Int?
        /// How varied the output should be. Many current models refuse it.
        public var temperature: Double?
        /// Limits sampling to the likeliest tokens that make up this share. Many current models refuse it.
        public var topP: Double?
        /// Text that ends the reply when the model writes it. OpenAI's Responses API doesn't offer this.
        public var stopSequences: [String]
        /// Asks for a spoken reply. `nil` asks for text alone. See ``Response/audio``.
        public var audio: AudioOutput?
        /// Whether to mark the prompt for caching.
        public var caching: Caching
        /// The API format to use. `nil` picks the provider's own.
        ///
        /// Set this for a local server or gateway that offers more than Chat Completions.
        public var wire: Wire?
        /// What the model accepts, if you know. A request that asks for more fails before it is sent.
        ///
        /// Get them from ``LLM/modelInfo(for:)``, and again whenever you change ``model``. Leave this `nil`,
        /// as it is to begin with, to let the provider judge. ``extraBody`` isn't checked.
        public var facts: ModelFacts?
        /// Members added to the body as they are, replacing any the library would send.
        public var extraBody: [String: JSONValue]

        /// Creates a request that continues a conversation.
        public init(
            model: OpenAICompatibleAPI.ModelName,
            system: String? = nil,
            messages: [Message],
            tools: [OpenAICompatibleAPI.ToolDefinition] = [],
            toolChoice: OpenAICompatibleAPI.ToolChoice? = nil,
            parallelToolCalls: Bool? = nil,
            effort: Effort? = nil,
            reasoningDisplay: ReasoningDisplay = .summarized,
            maxOutputTokens: Int? = nil,
            temperature: Double? = nil,
            topP: Double? = nil,
            stopSequences: [String] = [],
            audio: AudioOutput? = nil,
            caching: Caching = .automatic(),
            wire: Wire? = nil,
            facts: ModelFacts? = nil,
            extraBody: [String: JSONValue] = [:],
        ) {
            self.model = model
            self.system = system
            self.messages = messages
            self.tools = tools
            self.toolChoice = toolChoice
            self.parallelToolCalls = parallelToolCalls
            self.effort = effort
            self.reasoningDisplay = reasoningDisplay
            self.maxOutputTokens = maxOutputTokens
            self.temperature = temperature
            self.topP = topP
            self.stopSequences = stopSequences
            self.audio = audio
            self.caching = caching
            self.wire = wire
            self.facts = facts
            self.extraBody = extraBody
        }

        /// Creates a request that asks one thing.
        public init(
            model: OpenAICompatibleAPI.ModelName,
            system: String? = nil,
            user: String,
            tools: [OpenAICompatibleAPI.ToolDefinition] = [],
            toolChoice: OpenAICompatibleAPI.ToolChoice? = nil,
            parallelToolCalls: Bool? = nil,
            effort: Effort? = nil,
            reasoningDisplay: ReasoningDisplay = .summarized,
            maxOutputTokens: Int? = nil,
            temperature: Double? = nil,
            topP: Double? = nil,
            stopSequences: [String] = [],
            audio: AudioOutput? = nil,
            caching: Caching = .automatic(),
            wire: Wire? = nil,
            facts: ModelFacts? = nil,
            extraBody: [String: JSONValue] = [:],
        ) {
            self.init(
                model: model, system: system, messages: [.user(user)], tools: tools, toolChoice: toolChoice,
                parallelToolCalls: parallelToolCalls, effort: effort, reasoningDisplay: reasoningDisplay,
                maxOutputTokens: maxOutputTokens, temperature: temperature, topP: topP, stopSequences: stopSequences,
                audio: audio, caching: caching, wire: wire, facts: facts, extraBody: extraBody,
            )
        }

        /// Creates a request that continues a conversation, for a model whose name is in a variable.
        public init(model: String, system: String? = nil, messages: [Message]) {
            self.init(model: OpenAICompatibleAPI.ModelName(rawValue: model), system: system, messages: messages)
        }

        /// Creates a request that asks one thing, of a model whose name is in a variable.
        public init(model: String, system: String? = nil, user: String) {
            self.init(model: model, system: system, messages: [.user(user)])
        }
    }
}

extension LLM.Request.Caching {
    /// The marker Claude looks for, or `nil` if caching is off.
    var control: JSONValue? {
        guard case let .automatic(ttl) = self else { return nil }
        var control: [String: JSONValue] = ["type": .string("ephemeral")]
        control["ttl"] = ttl.map { .string($0.rawValue) }
        return .object(control)
    }
}
