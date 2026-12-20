//
//  CatalogFormat.swift
//  LLM
//
//  Reads each provider's description of a model.
//
//  A fact is `false` only where the provider has been seen to act on it. Catalogs leave out
//  things that work, and a wrong `false` would refuse a good request, so those stay `nil`.
//

import Foundation

/// The ways providers list their models.
enum CatalogFormat {
    case anthropic
    case mistral
    case openAI
    case openRouter
    /// Local servers and anything else, which agree on little but the name.
    case standard

    /// The path that describes one model, or `nil` if that can't be relied on.
    func path(for model: LLM.OpenAICompatibleAPI.ModelName) -> String? {
        switch self {
        case .anthropic, .mistral, .openAI: "v1/models/\(model.rawValue)"
        case .openRouter: "v1/model/\(model.rawValue)"
        case .standard: nil
        }
    }

    // MARK: - Pages

    /// Anthropic sends 20 models at a time unless asked for more, and the others send them all.
    var firstPage: [URLQueryItem] {
        self == .anthropic ? [URLQueryItem(name: "limit", value: "1000")] : []
    }

    func nextPage(after page: JSONValue) -> [URLQueryItem]? {
        switch self {
        case .anthropic:
            guard page["has_more"] == .bool(true), let last = page["last_id"]?.stringValue else { return nil }
            return firstPage + [URLQueryItem(name: "after_id", value: last)]
        case .openRouter:
            return page["links"]?["next"]?.stringValue.flatMap(URLComponents.init(string:))?.queryItems
        case .mistral, .openAI, .standard:
            return nil
        }
    }

    // MARK: - Models

    /// Returns `nil` if the entry doesn't name a model.
    func info(_ entry: JSONValue) -> LLM.ModelInfo? {
        guard let id = entry["id"]?.stringValue else { return nil }
        var info = LLM.ModelInfo(id: LLM.OpenAICompatibleAPI.ModelName(rawValue: id))
        switch self {
        case .anthropic:
            info.displayName = entry["display_name"]?.stringValue
            info.facts = anthropicFacts(entry)
            info.isDeprecated = entry["deprecated_at"].map { $0 != .null }
        case .mistral:
            info.displayName = entry["name"]?.stringValue
            info.facts = mistralFacts(entry)
            info.isDeprecated = entry["deprecation"].map { $0 != .null }
        case .openAI:
            info.isDeprecated = entry["shutdown_date"].map { $0 != .null }
        case .openRouter:
            info.displayName = entry["name"]?.stringValue
            info.facts = openRouterFacts(entry)
            info.isDeprecated = entry["expiration_date"].map { $0 != .null }
        case .standard:
            info.facts = standardFacts(entry)
        }
        return info
    }

    private func anthropicFacts(_ entry: JSONValue) -> LLM.ModelFacts {
        let capabilities = entry["capabilities"]
        var facts = LLM.ModelFacts()
        // Effort and turning thinking off are separate settings there, and one here.
        if let levels = capabilities?["effort"]?.objectValue,
           let canDisable = capabilities?["thinking"]?["types"]?["disabled"]?["supported"]?.boolValue
        {
            let accepted = levels.filter { $0.value["supported"] == .bool(true) }.map(\.key)
            facts.efforts = Self.ladder(accepted + (canDisable ? ["none"] : []))
        }
        facts.imageInput = capabilities?["image_input"]?["supported"]?.boolValue
        facts.pdfInput = capabilities?["pdf_input"]?["supported"]?.boolValue
        facts.contextWindow = entry["max_input_tokens"]?.intValue
        facts.maxOutputTokens = entry["max_tokens"]?.intValue
        return facts
    }

    private func mistralFacts(_ entry: JSONValue) -> LLM.ModelFacts {
        let capabilities = entry["capabilities"]
        var facts = LLM.ModelFacts()
        if let efforts = entry["reasoning_efforts"]?.strings {
            facts.efforts = Self.ladder(efforts)
        } else if capabilities?["reasoning"] == .bool(false) {
            facts.efforts = [] // observed: these refuse `none` as well
        }
        // PDFs aren't mentioned, and work even on models without vision.
        facts.imageInput = capabilities?["vision"]?.boolValue
        // The list denies audio to models that hear it, so only a yes means anything.
        facts.audioInput = capabilities?["audio"] == .bool(true) ? true : nil
        facts.tools = capabilities?["function_calling"]?.boolValue
        facts.contextWindow = entry["max_context_length"]?.intValue
        return facts
    }

    private func openRouterFacts(_ entry: JSONValue) -> LLM.ModelFacts {
        var facts = LLM.ModelFacts()
        let inputs = entry["architecture"]?["input_modalities"]?.strings
        facts.imageInput = inputs?.contains("image")
        facts.audioInput = inputs?.contains("audio")
        // OpenRouter extracts the text for models that can't read files, so only a yes means anything.
        facts.pdfInput = inputs?.contains("file") == true ? true : nil
        facts.audioOutput = entry["architecture"]?["output_modalities"]?.strings?.contains("audio")
        facts.contextWindow = entry["context_length"]?.intValue
        facts.maxOutputTokens = entry["top_provider"]?["max_completion_tokens"]?.intValue

        // An empty list says nothing, as a missing one does.
        let parameters = entry["supported_parameters"]?.strings.flatMap { $0.isEmpty ? nil : $0 }
        if let efforts = entry["reasoning"]?["supported_efforts"]?.strings {
            facts.efforts = Self.ladder(efforts)
        } else if let parameters, entry["reasoning"]?.objectValue == nil, !parameters.contains("reasoning") {
            facts.efforts = [.off] // it never thinks, and OpenRouter ignores any effort without a word
        }
        if let parameters {
            facts.tools = parameters.contains("tools")
            // Some models offer this and then refuse it, so only a no means anything.
            facts.forcedToolChoice = parameters.contains("tool_choice") ? nil : false
            let sampling = Set(["temperature", "top_p"]).intersection(parameters)
            facts.sampling = sampling.count == 1 ? nil : !sampling.isEmpty
        }
        return facts
    }

    private func standardFacts(_ entry: JSONValue) -> LLM.ModelFacts {
        var facts = LLM.ModelFacts()
        let inputs = entry["input_modalities"]?.strings
        facts.imageInput = inputs?.contains("image") ?? entry["vision"]?.boolValue
        facts.audioInput = inputs?.contains("audio")
        facts.pdfInput = inputs?.contains("pdf") == true ? true : nil
        // The list has no way to say whether thinking can be turned off, so let it be tried.
        facts.efforts = entry["reasoning"]?["efforts"]?.strings.map { Self.ladder($0 + ["none"]) }
        facts.contextWindow = entry["context_length"]?.intValue ?? entry["max_model_len"]?.intValue
        return facts
    }

    /// Puts efforts in order, with any the library doesn't know at the end.
    private static func ladder(_ names: [String]) -> [LLM.Effort] {
        let known: [LLM.Effort] = [.off, .minimal, .low, .medium, .high, .xhigh, .max]
        let unknown = Set(names).subtracting(known.map(\.rawValue)).sorted()
        return known.filter { names.contains($0.rawValue) } + unknown.map(LLM.Effort.init(rawValue:))
    }
}

extension LLM.Provider {
    var catalogFormat: CatalogFormat {
        switch self {
        case .anthropic: .anthropic
        case .mistral: .mistral
        case .openAI: .openAI
        case .openRouter: .openRouter
        case .lmStudio, .localhost, .other: .standard
        }
    }
}

private extension JSONValue {
    /// The strings in an array, or `nil` if this isn't an array.
    var strings: [String]? {
        arrayValue?.compactMap(\.stringValue)
    }
}
