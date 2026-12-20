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
            "claude-haiku-4-5", "claude-4-opus", "claude-4-sonnet",
        ]) || isUndatedClaude4
    }

    /// Whether this is Claude 4 with no minor version, as gateways spell it: `anthropic/claude-sonnet-4`,
    /// `claude-sonnet-4@20250514` or `anthropic/claude-sonnet-4:beta`.
    private var isUndatedClaude4: Bool {
        rawValue.contains(/claude-(opus|sonnet)-4($|[@:])/)
    }

    /// Whether this is an adaptive Claude model that doesn't think unless a request says to.
    /// Later ones think by default.
    var thinksOnlyWhenAsked: Bool {
        matchesClaude(["claude-opus-4-6", "claude-sonnet-4-6", "claude-opus-4-7", "claude-opus-4-8"])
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
    ///
    /// On a local server, a name with `claude` in it is another model trained on Claude's answers.
    func rejectsSampling(from provider: LLM.Provider) -> Bool {
        rejectsStop(from: provider) || (alwaysSkipSamplingParams && !provider.isLocal)
    }

    /// Whether `stop` must be left out of OpenAI-format requests to this provider.
    ///
    /// Beyond GPT-5, only OpenAI itself is affected: local and third-party servers accept it.
    func rejectsStop(from provider: LLM.Provider) -> Bool {
        isGPT5 || (provider.isOpenAI && !isLegacySamplingGPT)
    }

    /// Whether `frequency_penalty` must be left out of requests to this provider.
    ///
    /// OpenAI's models refuse it whenever they reason. Effort `none` turns that off, where a model takes it, and
    /// GPT-5.1 to 5.4 don't reason unless a request sets an effort.
    func rejectsFrequencyPenalty(from provider: LLM.Provider, effort: LLM.OpenAICompatibleAPI.ChatCompletion.ReasoningEffort?) -> Bool {
        guard provider.isOpenAI, !isLegacySamplingGPT else { return provider.isAnthropic }
        let reasonsOnlyWhenAsked = rawValue.prefixMatch(of: /(ft:)?gpt-5\.[1-4]($|[^0-9])/) != nil
        return effort.map { $0 != .none } ?? !reasonsOnlyWhenAsked
    }

    /// Whether reasoning follows GPT-5's rules: no output cap unless the caller sets one, and high effort by default.
    func usesGPT5ReasoningDefaults(from provider: LLM.Provider) -> Bool {
        isGPT5 || (provider.isOpenAI && isGPT5OrLater)
    }

    /// Whether this is a numbered GPT model since GPT-5, fine-tunes included.
    ///
    /// The o-series and unnumbered names are left out: they differ in the effort values
    /// and endpoints they accept.
    var isGPT5OrLater: Bool {
        !isLegacySamplingGPT && rawValue.prefixMatch(of: /(ft:)?gpt-[0-9]/) != nil
    }

    private func matchesClaude(_ names: [String]) -> Bool {
        let normalized = rawValue.replacing(".", with: "-")
        return names.contains { normalized.contains($0) }
    }
}
