//
//  LLM+Request+Conversation.swift
//  LLM
//
//  Carries conversations from the original API over to the neutral one.
//

import Foundation

public extension LLM.Request {
    /// Creates a request from a conversation made with the original API, such as one you stored.
    ///
    /// A tier becomes the exact model it stands for, and settings carry over the way the original API
    /// would have sent them. Those the model refuses are left out, as they always were, and so are stop
    /// sequences and `frequencyPenalty` on OpenAI's current models. Earlier reasoning is missing, because
    /// the original API didn't keep it.
    ///
    /// - Parameters:
    ///   - conversation: The conversation, ending with the turn to answer.
    ///   - provider: The provider you'll send the request to.
    init(conversation: LLM.Conversation, provider: LLM.Provider) {
        let configuration = conversation.configuration
        let chat = conversation.request(for: provider)
        self.init(
            model: chat.model,
            system: conversation.systemPrompt.isEmpty ? nil : conversation.systemPrompt,
            messages: conversation.messages.map { message in
                guard message.role == .system else { return LLM.Message(message) }
                // Only OpenAI's own format has a place for these, so elsewhere they become the user's.
                return provider.isOpenAI ? .laterSystemMessage(message) : .user(message.textContent ?? "")
            },
        )
        tools = configuration.tools ?? []
        toolChoice = configuration.toolChoice
        parallelToolCalls = configuration.parallelToolCalls
        effort = (chat.output_config?.effort ?? chat.reasoning_effort?.rawValue).map(LLM.Effort.init(rawValue:))
        if let limit = configuration.maxTokens, limit > 0 {
            maxOutputTokens = chat.max_tokens ?? chat.max_completion_tokens
        }
        temperature = chat.temperature
        topP = chat.top_p
        stopSequences = chat.stop_sequences ?? chat.stop ?? []
        caching = configuration.enableCaching ? .automatic(ttl: configuration.cacheTTL) : .off
        // Older Claude models take a budget rather than an effort.
        if let budget = chat.thinking?.budget_tokens {
            extraBody["thinking"] = .object(["type": .string("enabled"), "budget_tokens": .integer(budget)])
        }
        // OpenAI's newer format has no such setting.
        if let penalty = chat.frequency_penalty, !provider.isOpenAI {
            extraBody["frequency_penalty"] = .number(penalty)
        }
    }
}

extension LLM.Message {
    /// Restates a turn. A system message keeps its place in the history, in OpenAI's format only.
    init(_ message: LLM.OpenAICompatibleAPI.ChatMessage) {
        let blocks = message.content.map(LLM.Block.init)
        switch message.role {
        case .system:
            self = .laterSystemMessage(message)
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

    /// A system message that isn't at the start, which only Responses can carry.
    fileprivate static func laterSystemMessage(_ message: LLM.OpenAICompatibleAPI.ChatMessage) -> LLM.Message {
        .user([.opaque(LLM.Opaque(wire: .responses, json: .object([
            "role": .string("system"), "content": .string(message.textContent ?? ""),
        ])))])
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
