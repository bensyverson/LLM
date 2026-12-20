//
//  LLM+ModelType.swift
//
//
//  Created by Ben Syverson on 2024-01-26.
//

import Foundation

public extension LLM {
    /// The model performance tier. Each provider maps these to specific model names.
    ///
    /// The mapping is frozen: tiers keep pointing at the models they name today, and one
    /// changes only when its model is about to be retired. To use a newer model, name it
    /// exactly with ``ConversationConfiguration/model`` or ``ChatConfiguration/model``.
    enum ModelType: String, Friendly {
        /// A fast, cost-efficient model (e.g. GPT-5 Mini, Claude Haiku).
        case fast
        /// A balanced mid-tier model (e.g. Claude Sonnet).
        case standard
        /// The most capable model available (e.g. GPT-5.2, Claude Opus).
        case flagship
    }

    /// The inference mode controlling whether the model uses chain-of-thought reasoning.
    enum InferenceType: String, Friendly {
        /// Standard inference without explicit reasoning.
        case direct
        /// Enables extended thinking / chain-of-thought reasoning.
        case reasoning
    }
}

public extension LLM.Provider {
    /// Returns the concrete model name for this provider given a model tier and inference type.
    @available(*, deprecated, message: "Name an exact model instead, such as \"claude-opus-5-5\".")
    func model(
        type: LLM.ModelType,
        inference _: LLM.InferenceType,
    ) -> LLM.OpenAICompatibleAPI.ModelName {
        tierModel(type)
    }

    /// The model a tier stands for, for callers inside the library, where a deprecation warning would be noise.
    internal func tierModel(_ type: LLM.ModelType) -> LLM.OpenAICompatibleAPI.ModelName {
        switch self {
        case .openAI(apiKey: _):
            // GPT-5 models have native reasoning via reasoning_effort parameter
            switch type {
            case .fast:
                .gpt54Nano
            case .standard:
                .gpt54Mini
            case .flagship:
                .gpt55
            }
        case .anthropic(apiKey: _, baseURL: _):
            switch type {
            case .fast:
                .claude45Haiku
            case .standard:
                .claude46Sonnet
            case .flagship:
                .claude47Opus
            }
        case .mistral(apiKey: _):
            switch type {
            case .fast:
                // The constants are `-latest` aliases, which move, so the tiers name exact models.
                LLM.OpenAICompatibleAPI.ModelName(rawValue: "mistral-small-2603")
            case .standard:
                LLM.OpenAICompatibleAPI.ModelName(rawValue: "mistral-medium-2604")
            case .flagship:
                LLM.OpenAICompatibleAPI.ModelName(rawValue: "mistral-large-4")
            }
        case .openRouter(apiKey: _):
            .placeholder
        case .lmStudio:
            .placeholder
        case .localhost(port: _):
            .placeholder
        case .other(_, apiKey: _):
            .placeholder
        }
    }
}
