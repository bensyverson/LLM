//
//  LLM+ModelInfo.swift
//  LLM
//

import Foundation

public extension LLM {
    /// What a model accepts and offers. `nil` always means unknown, never no.
    ///
    /// Get a model's facts from ``LLM/modelInfo(for:)``, or write them yourself. Pass them in
    /// ``Request/facts`` to have requests checked against them before anything is sent.
    struct ModelFacts: Friendly {
        /// The efforts the model accepts, from least to most. Includes ``Effort/none`` if it can be
        /// told not to think, and is empty if it refuses the setting altogether.
        public var efforts: [Effort]?
        /// Whether the model sees images.
        public var imageInput: Bool?
        /// Whether the model reads PDF documents.
        public var pdfInput: Bool?
        /// Whether the model hears audio.
        public var audioInput: Bool?
        /// Whether the model can answer in audio.
        public var audioOutput: Bool?
        /// Whether the model can call tools.
        public var tools: Bool?
        /// Whether a request can insist on a tool call, with ``OpenAICompatibleAPI/ToolChoice/required`` or a tool's name.
        public var forcedToolChoice: Bool?
        /// Whether the model accepts both ``Request/temperature`` and ``Request/topP``. `false` means neither.
        public var sampling: Bool?
        /// The most tokens a conversation can hold.
        public var contextWindow: Int?
        /// The most tokens the model can write in one reply. On OpenRouter, some hosts may allow more.
        public var maxOutputTokens: Int?

        /// Creates facts. Leave out whatever you don't know.
        public init(
            efforts: [Effort]? = nil,
            imageInput: Bool? = nil,
            pdfInput: Bool? = nil,
            audioInput: Bool? = nil,
            audioOutput: Bool? = nil,
            tools: Bool? = nil,
            forcedToolChoice: Bool? = nil,
            sampling: Bool? = nil,
            contextWindow: Int? = nil,
            maxOutputTokens: Int? = nil,
        ) {
            self.efforts = efforts
            self.imageInput = imageInput
            self.pdfInput = pdfInput
            self.audioInput = audioInput
            self.audioOutput = audioOutput
            self.tools = tools
            self.forcedToolChoice = forcedToolChoice
            self.sampling = sampling
            self.contextWindow = contextWindow
            self.maxOutputTokens = maxOutputTokens
        }
    }

    /// A model as its provider's catalog describes it.
    struct ModelInfo: Friendly {
        /// The model's name. This can be more exact than the one you asked about, such as with a date.
        public var id: OpenAICompatibleAPI.ModelName
        /// A name for people, if the catalog has one.
        public var displayName: String?
        /// What the catalog says the model accepts and offers.
        public var facts: ModelFacts
        /// Whether the provider has announced the model's end. `nil` if the catalog doesn't say.
        public var isDeprecated: Bool?

        /// Creates a description of a model.
        public init(
            id: OpenAICompatibleAPI.ModelName,
            displayName: String? = nil,
            facts: ModelFacts = ModelFacts(),
            isDeprecated: Bool? = nil,
        ) {
            self.id = id
            self.displayName = displayName
            self.facts = facts
            self.isDeprecated = isDeprecated
        }
    }
}
