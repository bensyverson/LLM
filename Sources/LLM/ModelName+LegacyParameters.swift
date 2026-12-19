//
//  ModelName+LegacyParameters.swift
//  LLM
//
//  Which older models still take the parameters that newer ones reject.
//
//  These lists name only old models, so they are frozen: a model that isn't
//  listed gets modern behaviour, and new releases need no change here.
//

extension LLM.OpenAICompatibleAPI.ModelName {
    /// Whether this is a Claude model, including proxied spellings such as `anthropic/claude-opus-4.5`.
    var isClaude: Bool {
        rawValue.contains("claude")
    }

    /// Whether this is a Claude model from before adaptive thinking, which takes `budget_tokens`.
    var isLegacyBudgetClaude: Bool {
        matchesClaude([
            "claude-instant", "claude-2", "claude-3",
            "claude-opus-4-0", "claude-opus-4-1", "claude-opus-4-2025", "claude-opus-4-5",
            "claude-sonnet-4-0", "claude-sonnet-4-2025", "claude-sonnet-4-5",
            "claude-haiku-4-5",
        ])
    }

    /// Whether this is a Claude model that still accepts `temperature` and `top_p`.
    var isLegacySamplingClaude: Bool {
        isLegacyBudgetClaude || matchesClaude(["claude-opus-4-6", "claude-sonnet-4-6"])
    }

    /// Whether this is a GPT-3.5 or GPT-4 family model, fine-tunes included,
    /// which accepts sampling and stop parameters.
    var isLegacySamplingGPT: Bool {
        let base = rawValue.hasPrefix("ft:") ? rawValue.dropFirst(3) : rawValue[...]
        return ["gpt-3.5", "gpt-4", "chatgpt-4o"].contains { base.hasPrefix($0) }
    }

    /// Whether `temperature` and `top_p` must be left out of requests to this provider.
    func rejectsSampling(from provider: LLM.Provider) -> Bool {
        rejectsStop(from: provider) || alwaysSkipSamplingParams
    }

    /// Whether `stop` must be left out of OpenAI-format requests to this provider.
    ///
    /// Beyond GPT-5, only OpenAI itself is affected: local and third-party servers accept it.
    func rejectsStop(from provider: LLM.Provider) -> Bool {
        isGPT5 || (provider.isOpenAI && !isLegacySamplingGPT)
    }

    /// Whether reasoning follows GPT-5's rules: no output cap unless the caller sets one, and high effort by default.
    ///
    /// On OpenAI this covers every numbered GPT model since GPT-5. The o-series and unnumbered
    /// names are left out because they don't all take the same effort values.
    func usesGPT5ReasoningDefaults(from provider: LLM.Provider) -> Bool {
        if isGPT5 {
            return true
        }
        guard provider.isOpenAI, !isLegacySamplingGPT else { return false }
        return rawValue.prefixMatch(of: /(ft:)?gpt-[0-9]/) != nil
    }

    private func matchesClaude(_ names: [String]) -> Bool {
        let normalized = rawValue.replacing(".", with: "-")
        return names.contains { normalized.contains($0) }
    }
}
