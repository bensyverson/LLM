//
//  LLM+API.swift
//  LLM
//
//  Created by Ben Syverson on 2024-11-13.
//

import Foundation

public extension LLM {
    /// Generates an embedding vector for the given text.
    ///
    /// - Parameters:
    ///   - input: The text to embed.
    ///   - model: The model tier to use (`.fast` for small, `.flagship` for large).
    ///   - dimensions: Optional dimensionality override for the embedding.
    /// - Returns: The embedding as an array of floats.
    func embedding(
        input: String,
        model: ModelType = .fast,
        dimensions: Int? = nil,
    ) async throws -> [Float] {
        let api = providerApi

        try await embeddingRateLimiter.acquire(tokens: input.count / 2)

        let request = OpenAICompatibleAPI.EmbeddingRequest(
            input: input,
            model: model == .flagship ? .textEmbedding3Large : .textEmbedding3Small,
            encoding_format: .float,
            dimensions: dimensions,
        )
        let json = try requestEncoder.encode(request)
        return try await api.embedding(for: json, timeout: timeout)
    }

    /// Sends a one-shot chat completion and returns the full response.
    ///
    /// - Parameter configuration: The chat configuration including model, prompts, and parameters.
    /// - Returns: The raw ``OpenAICompatibleAPI/ChatCompletionResponse``.
    @available(*, deprecated, message: "Use send(_:) with an exact model instead. See Moving to the New API in the documentation.")
    func chat(configuration: ChatConfiguration) async throws -> OpenAICompatibleAPI.ChatCompletionResponse {
        let api = providerApi
        let tokenCount = Int(Double((configuration.systemPrompt + configuration.user).count) / 2.0)
        try await chatRateLimiter.acquire(tokens: tokenCount)

        let request = configuration.chatCompletion(for: provider)
        let jsonData = try requestEncoder.encode(request)
        let (response, httpResponse) = try await api.chatCompletion(with: jsonData, timeout: timeout)

        // Adapt rate limits from response headers
        if let info = RateLimitInfo.parse(from: httpResponse, provider: provider) {
            await chatRateLimiter.updateLimits(
                maxRequests: info.requestLimit,
                maxTokens: info.tokenLimit,
            )
        }

        return response
    }

    /// Sends a one-shot chat completion and returns just the text content.
    ///
    /// - Parameter configuration: The chat configuration including model, prompts, and parameters.
    /// - Returns: The text content from the response.
    /// - Throws: ``LLMError/parseResponse(_:)`` if no text content is found.
    @available(*, deprecated, message: "Use send(_:) with an exact model instead. See Moving to the New API in the documentation.")
    func chat(configuration: ChatConfiguration) async throws -> String {
        let response: OpenAICompatibleAPI.ChatCompletionResponse = try await chat(configuration: configuration)

        guard let content = response.joinedText else {
            throw LLMError.parseResponse(response)
        }
        return content
    }

    // MARK: - Conversation API

    /// Sends a conversation to the model and returns the response with an updated conversation history.
    ///
    /// This is the primary conversation driver. It handles rate limiting, request encoding,
    /// response parsing (text, thinking, tool calls) for both OpenAI and Anthropic formats,
    /// and builds an updated ``Conversation`` with the assistant's reply appended.
    ///
    /// - Parameter conversation: The conversation to continue, including system prompt and message history.
    /// - Returns: A ``ConversationResponse`` containing the model's reply and updated conversation.
    /// - Throws: ``LLMError/parseResponse(_:)`` if the response contains neither text nor tool calls.
    @available(*, deprecated, message: "Use send(_:) with an exact model instead. See Moving to the New API in the documentation.")
    func chat(conversation: Conversation) async throws -> ConversationResponse {
        let api = providerApi
        let messageTextLength = conversation.messages.reduce(0) { total, msg in
            total + msg.contentLength
        }
        let tokenCount = Int(Double(conversation.systemPrompt.count + messageTextLength) / 2.0)
        try await chatRateLimiter.acquire(tokens: tokenCount)

        // Pre-process: non-vision fallback and image resizing
        let model = conversation.configuration.model ?? provider.tierModel(conversation.configuration.modelType)
        let hasMedia = conversation.messages.contains { $0.hasMedia }
        var warnings: [String] = []
        var effectiveConversation = conversation

        if hasMedia, model.supportsVision == false {
            effectiveConversation = try await strippingMedia(conversation, using: imageDescriber)
            warnings.append(Self.mediaWarning(for: model))
        } else if hasMedia, let maxEdge = model.maxImageLongEdge, let resizer = imageResizer {
            effectiveConversation = try await resizingImages(in: effectiveConversation, maxLongEdge: maxEdge, using: resizer)
        }

        let request = effectiveConversation.chatCompletion(for: provider)
        let response: OpenAICompatibleAPI.ChatCompletionResponse
        if request.needsResponses(from: provider) {
            let rerouted = try await chatThroughResponses(request, inference: conversation.configuration.inference)
            response = rerouted.response
            warnings += rerouted.warnings
        } else {
            let jsonData = try requestEncoder.encode(request)
            let (received, httpResponse) = try await api.chatCompletion(with: jsonData, timeout: timeout)
            response = received

            // Adapt rate limits from response headers
            if let info = RateLimitInfo.parse(from: httpResponse, provider: provider) {
                await chatRateLimiter.updateLimits(
                    maxRequests: info.requestLimit,
                    maxTokens: info.tokenLimit,
                )
            }
        }

        // If we got neither text nor tool calls, the response is unparseable
        if response.joinedText == nil, Self.extractToolCalls(from: response).isEmpty {
            throw LLMError.parseResponse(response)
        }
        return Self.conversationResponse(from: response, to: conversation, warnings: warnings)
    }

    /// What a reply says when its request went out with text in place of images.
    internal static func mediaWarning(for model: OpenAICompatibleAPI.ModelName) -> String {
        "Images were converted to text descriptions because \(model.rawValue) does not support vision."
    }

    /// Reads a raw response and appends it to the conversation it answers.
    internal static func conversationResponse(
        from response: OpenAICompatibleAPI.ChatCompletionResponse,
        to conversation: Conversation,
        warnings: [String],
    ) -> ConversationResponse {
        // Text may be nil if the response is tool calls only
        let text = response.joinedText
        let toolCalls = extractToolCalls(from: response)

        var updated = conversation
        if let text {
            updated = updated.addingAssistantMessage(text)
        }
        if !toolCalls.isEmpty {
            updated = updated.addingAssistantToolCallMessage(toolCalls)
        }

        return ConversationResponse(
            text: text,
            thinking: response.joinedThinking,
            toolCalls: toolCalls,
            conversation: updated,
            rawResponse: response,
            warnings: warnings,
        )
    }

    /// Extracts tool calls from either OpenAI or Anthropic response format.
    ///
    /// OpenAI returns tool calls in `choices[0].message.tool_calls`. Anthropic returns
    /// them as content blocks with `type == "tool_use"`. This method normalizes both
    /// formats into an array of ``OpenAICompatibleAPI/ToolCall``.
    ///
    /// - Parameter response: The raw chat completion response.
    /// - Returns: An array of tool calls, or an empty array if none were found.
    static func extractToolCalls(
        from response: OpenAICompatibleAPI.ChatCompletionResponse,
    ) -> [OpenAICompatibleAPI.ToolCall] {
        // OpenAI format: tool_calls on the message in choices
        if let openAIToolCalls = response.choices?.first?.message.tool_calls, !openAIToolCalls.isEmpty {
            return openAIToolCalls.filter { !$0.function.name.isEmpty }
        }

        // Anthropic format: content blocks with type == .tool_use
        if let contentBlocks = response.content {
            let toolUseBlocks = contentBlocks.filter { $0.type == .tool_use }
            if !toolUseBlocks.isEmpty {
                return toolUseBlocks.compactMap { block -> OpenAICompatibleAPI.ToolCall? in
                    guard let id = block.id, let name = block.name else { return nil }
                    // Convert the structured input dict back to a JSON string for FunctionCall.arguments
                    let argumentsJSON: String
                    if let input = block.input {
                        let data = (try? JSONEncoder().encode(input)) ?? Data()
                        argumentsJSON = String(data: data, encoding: .utf8) ?? "{}"
                    } else {
                        argumentsJSON = "{}"
                    }
                    return OpenAICompatibleAPI.ToolCall(
                        id: id,
                        function: OpenAICompatibleAPI.FunctionCall(
                            name: name,
                            arguments: argumentsJSON,
                        ),
                    )
                }
            }
        }

        return []
    }

    /// Starts a new conversation with the given system prompt and user message.
    ///
    /// - Parameters:
    ///   - systemPrompt: The system prompt that guides the model's behavior.
    ///   - userMessage: The initial user message.
    ///   - configuration: Optional conversation configuration (model, temperature, tools, etc.).
    /// - Returns: A ``ConversationResponse`` with the model's reply and the conversation history.
    @available(*, deprecated, message: "Use send(_:) with an exact model instead. See Moving to the New API in the documentation.")
    func startConversation(
        systemPrompt: String,
        userMessage: String,
        configuration: ConversationConfiguration = .init(),
    ) async throws -> ConversationResponse {
        let conversation = Conversation(
            systemPrompt: systemPrompt,
            messages: [OpenAICompatibleAPI.ChatMessage(content: userMessage, role: .user)],
            configuration: configuration,
        )
        return try await chat(conversation: conversation)
    }

    /// Continues an existing conversation with a new user message.
    ///
    /// - Parameters:
    ///   - conversation: The conversation to continue.
    ///   - userMessage: The new user message to append.
    /// - Returns: A ``ConversationResponse`` with the model's reply and updated conversation.
    @available(*, deprecated, message: "Use send(_:) with an exact model instead. See Moving to the New API in the documentation.")
    func continueConversation(
        _ conversation: Conversation,
        userMessage: String,
    ) async throws -> ConversationResponse {
        let updated = conversation.addingUserMessage(userMessage)
        return try await chat(conversation: updated)
    }

    /// Starts a new conversation with multimodal content.
    ///
    /// - Parameters:
    ///   - systemPrompt: The system prompt that guides the model's behavior.
    ///   - userMessage: The initial user message as content parts.
    ///   - configuration: Optional conversation configuration.
    /// - Returns: A ``ConversationResponse`` with the model's reply and the conversation history.
    @available(*, deprecated, message: "Use send(_:) with an exact model instead. See Moving to the New API in the documentation.")
    func startConversation(
        systemPrompt: String,
        userMessage: [OpenAICompatibleAPI.ContentPart],
        configuration: ConversationConfiguration = .init(),
    ) async throws -> ConversationResponse {
        let conversation = Conversation(
            systemPrompt: systemPrompt,
            messages: [OpenAICompatibleAPI.ChatMessage(content: userMessage, role: .user)],
            configuration: configuration,
        )
        return try await chat(conversation: conversation)
    }

    /// Continues an existing conversation with multimodal content.
    ///
    /// - Parameters:
    ///   - conversation: The conversation to continue.
    ///   - userMessage: The new user message as content parts.
    /// - Returns: A ``ConversationResponse`` with the model's reply and updated conversation.
    @available(*, deprecated, message: "Use send(_:) with an exact model instead. See Moving to the New API in the documentation.")
    func continueConversation(
        _ conversation: Conversation,
        userMessage: [OpenAICompatibleAPI.ContentPart],
    ) async throws -> ConversationResponse {
        let updated = conversation.addingUserMessage(userMessage)
        return try await chat(conversation: updated)
    }
}
