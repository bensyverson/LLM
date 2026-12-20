//
//  LLM+Streaming.swift
//  LLM
//
//  Created by Claude on 2026-02-22.
//

import Foundation
#if canImport(FoundationNetworking)
    import FoundationNetworking
#endif

@available(*, deprecated, message: "Use stream(_:) with an exact model instead. See Moving to the New API in the documentation.")
public extension LLM {
    /// Streams a chat conversation, yielding incremental deltas as they arrive.
    ///
    /// Returns an `AsyncThrowingStream` of ``StreamEvent`` values. Text, thinking, and
    /// tool call fragments are yielded as they arrive, followed by a final
    /// `.completed` event containing the full ``ConversationResponse``.
    ///
    /// The stream throws if the provider reports an error partway through. Dropping the
    /// stream, or cancelling the task that reads it, cancels the request.
    ///
    /// - Parameter conversation: The conversation to stream.
    /// - Returns: A stream of events representing the model's incremental response.
    func streamChat(conversation: Conversation) -> AsyncThrowingStream<StreamEvent, Error> {
        AsyncThrowingStream { continuation in
            let task = Task {
                do {
                    try await _streamChat(conversation: conversation, continuation: continuation)
                } catch {
                    continuation.finish(throwing: error)
                }
            }
            continuation.onTermination = { _ in task.cancel() }
        }
    }

    /// Starts a new streaming conversation with the given system prompt and user message.
    ///
    /// - Parameters:
    ///   - systemPrompt: The system prompt that guides the model's behavior.
    ///   - userMessage: The initial user message.
    ///   - configuration: Optional conversation configuration.
    /// - Returns: A stream of events representing the model's incremental response.
    func streamConversation(
        systemPrompt: String,
        userMessage: String,
        configuration: ConversationConfiguration = .init(),
    ) -> AsyncThrowingStream<StreamEvent, Error> {
        let conversation = Conversation(
            systemPrompt: systemPrompt,
            messages: [OpenAICompatibleAPI.ChatMessage(content: userMessage, role: .user)],
            configuration: configuration,
        )
        return streamChat(conversation: conversation)
    }

    /// Continues an existing conversation with a new user message, streaming the response.
    ///
    /// - Parameters:
    ///   - conversation: The conversation to continue.
    ///   - userMessage: The new user message to append.
    /// - Returns: A stream of events representing the model's incremental response.
    func streamContinueConversation(
        _ conversation: Conversation,
        userMessage: String,
    ) -> AsyncThrowingStream<StreamEvent, Error> {
        let updated = conversation.addingUserMessage(userMessage)
        return streamChat(conversation: updated)
    }

    /// Starts a new streaming conversation with multimodal content.
    func streamConversation(
        systemPrompt: String,
        userMessage: [OpenAICompatibleAPI.ContentPart],
        configuration: ConversationConfiguration = .init(),
    ) -> AsyncThrowingStream<StreamEvent, Error> {
        let conversation = Conversation(
            systemPrompt: systemPrompt,
            messages: [OpenAICompatibleAPI.ChatMessage(content: userMessage, role: .user)],
            configuration: configuration,
        )
        return streamChat(conversation: conversation)
    }

    /// Continues an existing conversation with multimodal content, streaming the response.
    func streamContinueConversation(
        _ conversation: Conversation,
        userMessage: [OpenAICompatibleAPI.ContentPart],
    ) -> AsyncThrowingStream<StreamEvent, Error> {
        let updated = conversation.addingUserMessage(userMessage)
        return streamChat(conversation: updated)
    }
}

// MARK: - Internal Implementation

extension LLM {
    private func _streamChat(
        conversation: Conversation,
        continuation: AsyncThrowingStream<StreamEvent, Error>.Continuation,
    ) async throws {
        let api = providerApi
        let isAnthropic = provider.isAnthropic

        // Rate limit (same as non-streaming path)
        let messageTextLength = conversation.messages.reduce(0) { total, msg in
            total + msg.contentLength
        }
        let tokenCount = Int(Double(conversation.systemPrompt.count + messageTextLength) / 2.0)
        try await chatRateLimiter.acquire(tokens: tokenCount)

        // Pre-process: non-vision fallback and image resizing
        let model = conversation.configuration.model ?? provider.tierModel(conversation.configuration.modelType)
        let hasMedia = conversation.messages.contains { $0.hasMedia }
        var mediaWarnings: [String] = []
        var effectiveConversation = conversation

        if hasMedia, model.supportsVision == false {
            effectiveConversation = try await strippingMedia(conversation, using: imageDescriber)
            mediaWarnings.append(Self.mediaWarning(for: model))
        } else if hasMedia, let maxEdge = model.maxImageLongEdge, let resizer = imageResizer {
            effectiveConversation = try await resizingImages(in: effectiveConversation, maxLongEdge: maxEdge, using: resizer)
        }

        // Build request with streaming enabled
        var request = effectiveConversation.chatCompletion(for: provider)
        if request.needsResponses(from: provider) {
            let (response, warnings) = try await streamThroughResponses(
                request, inference: conversation.configuration.inference, continuation: continuation,
            )
            finish(with: response, to: conversation, warnings: mediaWarnings + warnings, continuation: continuation)
            return
        }
        request.stream = true
        if provider.isOpenAI {
            request.stream_options = OpenAICompatibleAPI.StreamOptions(include_usage: true)
        }

        let jsonData = try requestEncoder.encode(request)

        // Platform-conditional streaming setup
        #if canImport(AsyncHTTPClient)
            let (parser, rateLimitInfo) = try await api.streamingChatCompletionLinux(
                with: jsonData, provider: provider, timeout: timeout,
            )
            if let info = rateLimitInfo {
                await chatRateLimiter.updateLimits(
                    maxRequests: info.requestLimit,
                    maxTokens: info.tokenLimit,
                )
            }
            try await processStream(
                parser: parser, isAnthropic: isAnthropic,
                continuation: continuation, conversation: conversation, warnings: mediaWarnings,
            )
        #else
            let (bytes, httpResponse) = try await api.openStream(with: jsonData, timeout: timeout)
            let parser = OpenAICompatibleAPI.SSEParser(lines: OpenAICompatibleAPI.ByteLineSequence(bytes: bytes))
            if let info = RateLimitInfo.parse(from: httpResponse, provider: provider) {
                await chatRateLimiter.updateLimits(
                    maxRequests: info.requestLimit,
                    maxTokens: info.tokenLimit,
                )
            }
            try await processStream(
                parser: parser, isAnthropic: isAnthropic,
                continuation: continuation, conversation: conversation, warnings: mediaWarnings,
            )
        #endif
    }

    /// Processes an SSE parser stream, emitting deltas and building the final response.
    ///
    /// This is the shared implementation used by both the macOS (`URLSession`) and
    /// Linux (`AsyncHTTPClient`) streaming paths.
    private func processStream<Lines: AsyncSequence>(
        parser: OpenAICompatibleAPI.SSEParser<Lines>,
        isAnthropic: Bool,
        continuation: AsyncThrowingStream<StreamEvent, Error>.Continuation,
        conversation: Conversation,
        warnings: [String],
    ) async throws where Lines.Element == String {
        var accumulator = OpenAICompatibleAPI.StreamAccumulator()
        var warnings = warnings
        var isFinished = false
        let parser = OpenAICompatibleAPI.SSEParser(lines: OpenAICompatibleAPI.ErrorBodyLines(lines: parser.lines), includesDone: true)

        if isAnthropic {
            try await processAnthropicStream(
                parser: parser, accumulator: &accumulator, isFinished: &isFinished, warnings: &warnings, continuation: continuation,
            )
        } else {
            try await processOpenAIStream(
                parser: parser, accumulator: &accumulator, isFinished: &isFinished, warnings: &warnings, continuation: continuation,
            )
        }

        // Some local servers never mark the end, so this can't be an error.
        if !isFinished, accumulator.finishReason == nil {
            warnings.append("The reply may be incomplete, because the stream ended without saying that it was finished.")
        }

        // Build final response from accumulator
        finish(
            with: accumulator.buildResponse(isAnthropic: isAnthropic),
            to: conversation, warnings: warnings, continuation: continuation,
        )
    }

    /// Yields the complete response and ends the stream.
    private func finish(
        with response: OpenAICompatibleAPI.ChatCompletionResponse,
        to conversation: Conversation,
        warnings: [String],
        continuation: AsyncThrowingStream<StreamEvent, Error>.Continuation,
    ) {
        continuation.yield(.completed(Self.conversationResponse(from: response, to: conversation, warnings: warnings)))
        continuation.finish()
    }

    /// Adds a warning that part of a streamed reply couldn't be read, once per distinct problem.
    private func warn(_ problem: String, in warnings: inout [String]) {
        let warning = "Part of the streamed response was skipped: unrecognized \(problem)."
        if !warnings.contains(warning) {
            warnings.append(warning)
        }
    }

    private func processOpenAIStream<Lines: AsyncSequence>(
        parser: OpenAICompatibleAPI.SSEParser<Lines>,
        accumulator: inout OpenAICompatibleAPI.StreamAccumulator,
        isFinished: inout Bool,
        warnings: inout [String],
        continuation: AsyncThrowingStream<StreamEvent, Error>.Continuation,
    ) async throws where Lines.Element == String {
        let decoder = JSONDecoder()

        for try await event in parser {
            // Split on newlines to handle providers (e.g. OpenRouter) that bundle
            // multiple JSON chunks into a single SSE event's data field.
            let jsonLines = event.data
                .split(separator: "\n", omittingEmptySubsequences: true)
                .map(String.init)

            for jsonString in jsonLines {
                if jsonString == "[DONE]" {
                    isFinished = true
                    continue
                }
                guard let data = jsonString.data(using: .utf8) else { continue }

                let chunk: OpenAICompatibleAPI.OpenAIStreamChunk
                do {
                    chunk = try decoder.decode(OpenAICompatibleAPI.OpenAIStreamChunk.self, from: data)
                } catch {
                    warn("chunk", in: &warnings)
                    continue
                }
                if let error = chunk.error {
                    throw error.asOpenAIError
                }
                for issue in chunk.issues {
                    warn(issue, in: &warnings)
                }

                // Emit deltas before accumulating
                if let choice = chunk.choices?.first {
                    for part in choice.delta.parts {
                        switch part {
                        case let .text(text) where !text.isEmpty:
                            continuation.yield(.textDelta(text))
                        case let .thinking(thinking) where !thinking.isEmpty:
                            continuation.yield(.thinkingDelta(thinking))
                        default:
                            break
                        }
                    }
                    if let reasoning = choice.delta.separateThinking, !reasoning.isEmpty {
                        continuation.yield(.thinkingDelta(reasoning))
                    }
                    if let tcChunks = choice.delta.tool_calls {
                        for tc in tcChunks {
                            let delta = ToolCallDelta(
                                index: tc.index,
                                id: tc.id,
                                name: tc.function?.name,
                                argumentsFragment: tc.function?.arguments ?? "",
                            )
                            continuation.yield(.toolCallDelta(delta))
                        }
                    }
                }

                accumulator.processOpenAIChunk(chunk)
            }
        }
    }

    private func processAnthropicStream<Lines: AsyncSequence>(
        parser: OpenAICompatibleAPI.SSEParser<Lines>,
        accumulator: inout OpenAICompatibleAPI.StreamAccumulator,
        isFinished: inout Bool,
        warnings: inout [String],
        continuation: AsyncThrowingStream<StreamEvent, Error>.Continuation,
    ) async throws where Lines.Element == String {
        let decoder = JSONDecoder()

        for try await sseEvent in parser {
            if sseEvent.data == "[DONE]" {
                isFinished = true
                continue
            }
            guard let data = sseEvent.data.data(using: .utf8) else { continue }

            let event: OpenAICompatibleAPI.AnthropicStreamEvent
            do {
                event = try decoder.decode(OpenAICompatibleAPI.AnthropicStreamEvent.self, from: data)
            } catch {
                warn("event", in: &warnings)
                continue
            }
            if let reported = event.error, let error = OpenAICompatibleAPI.ProviderErrorBody(
                reportedBy: .object(["error": reported]),
            ) {
                throw error.asOpenAIError
            }

            // Emit deltas before accumulating
            switch event.type {
            case "message_stop":
                isFinished = true

            case "content_block_delta":
                if let delta = event.delta {
                    switch delta.type {
                    case "text_delta":
                        if let text = delta.text, !text.isEmpty {
                            continuation.yield(.textDelta(text))
                        }
                    case "thinking_delta":
                        if let thinking = delta.thinking, !thinking.isEmpty {
                            continuation.yield(.thinkingDelta(thinking))
                        }
                    case "input_json_delta":
                        if let json = delta.partial_json, let idx = event.index {
                            let tcDelta = ToolCallDelta(
                                index: idx,
                                id: nil,
                                name: nil,
                                argumentsFragment: json,
                            )
                            continuation.yield(.toolCallDelta(tcDelta))
                        }
                    default:
                        break
                    }
                }

            case "content_block_start":
                if let idx = event.index, let block = event.content_block, block.type == "tool_use" {
                    let tcDelta = ToolCallDelta(
                        index: idx,
                        id: block.id,
                        name: block.name,
                        argumentsFragment: "",
                    )
                    continuation.yield(.toolCallDelta(tcDelta))
                }

            default:
                break
            }

            accumulator.processAnthropicEvent(event)
        }
    }
}
