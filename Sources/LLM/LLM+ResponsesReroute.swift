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
            let isEmptyAnswer = response.toolCalls.isEmpty && response.stopReason != .refusal
            let text = response.text ?? (isEmptyAnswer ? "" : nil)
            return (OpenAICompatibleAPI.ChatCompletionResponse(response, text: text), response.warnings)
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
            return (OpenAICompatibleAPI.ChatCompletionResponse(response, text: response.text), response.warnings)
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
        maxOutputTokens = chat.max_completion_tokens
        temperature = chat.temperature
        topP = chat.top_p
    }
}

private extension LLM.Message {
    init(_ message: LLM.OpenAICompatibleAPI.ChatMessage) {
        let blocks = message.content.map(LLM.Block.init)
        switch message.role {
        case .system:
            // A later system message keeps its place in the history.
            self = .user([.opaque(LLM.Opaque(wire: .responses, json: .object([
                "role": .string("system"), "content": .string(message.textContent ?? ""),
            ])))])
        case .user:
            self = .user(blocks)
        case .assistant:
            self.init(
                role: .assistant,
                content: blocks.filter { $0 != .text("") } + (message.tool_calls ?? []).map(LLM.Block.toolCall),
            )
        case .tool:
            self = .toolResults([LLM.ToolResult(id: message.tool_call_id ?? "", content: blocks)])
        }
    }
}

private extension LLM.Block {
    init(_ part: LLM.OpenAICompatibleAPI.ContentPart) {
        switch part {
        case let .text(text):
            self = .text(text)
        case let .image(data, mediaType, _, _):
            self = .image(data: data, mediaType: mediaType)
        case let .pdf(data, title):
            self = .document(data: data, mediaType: "application/pdf", title: title)
        case .audio, .video:
            self = .text("[Unsupported media]")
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
        if let status {
            FileHandle.standardError.write(Data("[LLM] HTTP \(status): \(body ?? message)\n".utf8))
            return LLM.OpenAICompatibleAPI.OpenAIError.badResponseCode(status)
        }
        if kind == .malformedResponse {
            return DecodingError.dataCorrupted(DecodingError.Context(codingPath: [], debugDescription: message))
        }
        return LLM.OpenAICompatibleAPI.OpenAIError.providerError(code: providerCode, message: message)
    }
}
