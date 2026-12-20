//
//  LLM+ResponsesReroute.swift
//  LLM
//
//  OpenAI's current models refuse tools on Chat Completions once they reason, so the original
//  API sends those requests through Responses and gets back the shapes it always has.
//

import Foundation

extension LLM.OpenAICompatibleAPI.ChatCompletion {
    /// Whether this request has to go to OpenAI's Responses API.
    func needsResponses(from provider: LLM.Provider) -> Bool {
        provider.isOpenAI && model.isGPT5OrLater && tools?.isEmpty == false
    }

    /// What the caller should know was lost by sending this request to Responses.
    fileprivate var rerouteWarnings: [String] {
        guard messages.contains(where: { $0.name?.isEmpty == false }) else { return [] }
        return ["The names on messages weren't sent, because OpenAI's Responses API has no place for them."]
    }
}

extension LLM {
    /// Sends a Chat Completions request through Responses.
    func chatThroughResponses(
        _ request: OpenAICompatibleAPI.ChatCompletion,
        inference: InferenceType,
    ) async throws -> (response: OpenAICompatibleAPI.ChatCompletionResponse, warnings: [String]) {
        do {
            let response = try await send(Request(request, inference: inference), through: ResponsesCoder.self)
            // Chat Completions sends empty text, not none, when the model runs out of tokens while reasoning.
            let isEmptyAnswer = response.toolCalls.isEmpty && !response.holdsRefusal
            let text = response.text ?? (isEmptyAnswer ? "" : nil)
            return (OpenAICompatibleAPI.ChatCompletionResponse(response, text: text), response.warnings + request.rerouteWarnings)
        } catch let error as APIError {
            throw error.asOriginalError
        }
    }

    /// Streams a Chat Completions request through Responses, yielding its deltas.
    func streamThroughResponses(
        _ request: OpenAICompatibleAPI.ChatCompletion,
        inference: InferenceType,
        continuation: AsyncThrowingStream<StreamEvent, Error>.Continuation,
    ) async throws -> (response: OpenAICompatibleAPI.ChatCompletionResponse, warnings: [String]) {
        do {
            let response = try await stream(Request(request, inference: inference), through: ResponsesCoder.self) { event in
                switch event {
                case let .text(delta, _): continuation.yield(.textDelta(delta))
                case let .reasoning(delta): continuation.yield(.thinkingDelta(delta))
                case let .toolCall(delta): continuation.yield(.toolCallDelta(delta))
                case .audio, .completed: break
                }
            }
            return (OpenAICompatibleAPI.ChatCompletionResponse(response, text: response.text), response.warnings + request.rerouteWarnings)
        } catch let error as APIError {
            throw error.asOriginalError
        }
    }
}

// MARK: - Conversions

extension LLM.Request {
    /// Restates a request the original API built. Its adjustments, such as token limits, carry over.
    /// `frequency_penalty` doesn't, because Responses has no such setting.
    init(_ chat: LLM.OpenAICompatibleAPI.ChatCompletion, inference: LLM.InferenceType) {
        var history = chat.messages[...]
        let system = history.first?.role == .system ? history.removeFirst().textContent : nil
        self.init(model: chat.model, system: system, messages: history.map(LLM.Message.init))
        tools = chat.tools ?? []
        toolChoice = chat.tool_choice
        parallelToolCalls = chat.parallel_tool_calls
        effort = chat.reasoning_effort.map { LLM.Effort(rawValue: $0.rawValue) }
        // OpenAI can require organization verification for summaries, so ask only for callers who want reasoning.
        reasoningDisplay = inference == .reasoning ? .summarized : .omitted
        // Responses refuses a limit under 16, where Chat Completions takes any.
        maxOutputTokens = chat.max_completion_tokens.map { max($0, 16) }
        temperature = chat.temperature
        topP = chat.top_p
    }
}

private extension LLM.Response {
    /// Whether the model itself declined, in words of its own. A reply cut off by OpenAI's content
    /// filter has the same stop reason, but the original API tells the two apart.
    var holdsRefusal: Bool {
        message.content.contains { block in
            guard case let .opaque(opaque) = block else { return false }
            return opaque.json["content"]?.arrayValue?.contains { $0["refusal"] != nil } == true
        }
    }
}

private extension LLM.OpenAICompatibleAPI.ChatCompletionResponse {
    /// Presents a neutral response in the shape of a Chat Completions reply.
    init(_ response: LLM.Response, text: String?) {
        let calls = response.toolCalls.filter { !$0.function.name.isEmpty }
        let reason = switch response.stopReason {
        case .toolUse: "tool_calls"
        case .maxTokens: "length"
        case .refusal where !response.holdsRefusal: "content_filter"
        case .endTurn, .refusal: "stop"
        default: response.stopReason.rawValue
        }
        self.init(
            id: response.requestID,
            object: .chatCompletion,
            usage: Usage(
                prompt_tokens: response.usage.totalInputTokens,
                completion_tokens: response.usage.outputTokens,
                total_tokens: response.usage.totalInputTokens + response.usage.outputTokens,
                prompt_tokens_details: Usage.PromptTokensDetails(cached_tokens: response.usage.cacheReadTokens),
            ),
            model: response.model,
            choices: [Choice(
                index: 0,
                message: LLM.OpenAICompatibleAPI.ChatMessage(
                    content: text,
                    role: .assistant,
                    tool_calls: calls.isEmpty ? nil : calls,
                    reasoning_content: response.reasoning,
                ),
                finish_reason: reason,
            )],
        )
    }
}

private extension LLM.APIError {
    /// The error the original API throws for the same failure.
    var asOriginalError: any Error {
        // A refused redirect is reported by its message, which names the address.
        if let status, !(300 ..< 400).contains(status) {
            FileHandle.standardError.write(Data("[LLM] HTTP \(status): \(body ?? message)\n".utf8))
            return LLM.OpenAICompatibleAPI.OpenAIError.badResponseCode(status)
        }
        if kind == .malformedResponse {
            return DecodingError.dataCorrupted(DecodingError.Context(codingPath: [], debugDescription: message))
        }
        return LLM.OpenAICompatibleAPI.OpenAIError.providerError(code: providerCode ?? status.map(String.init), message: message)
    }
}
