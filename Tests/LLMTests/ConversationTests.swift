//
//  ConversationTests.swift
//  LLMTests
//
//  Tests for Conversation helpers and request building
//

import Foundation
@testable import LLM
import Testing

// MARK: - Conversation Helper Tests

@Test func `conversation adding user message appends message`() {
    let conversation = LLM.Conversation(systemPrompt: "You are a helpful assistant.")
    let updated = conversation.addingUserMessage("Hello!")

    #expect(updated.messages.count == 1)
    #expect(updated.messages[0].textContent == "Hello!")
    #expect(updated.messages[0].role == .user)
}

@Test func `conversation adding user message preserves existing`() {
    var conversation = LLM.Conversation(systemPrompt: "System")
    conversation = conversation.addingUserMessage("First")
    conversation = conversation.addingUserMessage("Second")

    #expect(conversation.messages.count == 2)
    #expect(conversation.messages[0].textContent == "First")
    #expect(conversation.messages[1].textContent == "Second")
}

@Test func `conversation adding assistant message appends message`() {
    let conversation = LLM.Conversation(systemPrompt: "System")
    let updated = conversation.addingAssistantMessage("Hello, how can I help?")

    #expect(updated.messages.count == 1)
    #expect(updated.messages[0].textContent == "Hello, how can I help?")
    #expect(updated.messages[0].role == .assistant)
}

@Test func `conversation adding assistant message preserves existing`() {
    var conversation = LLM.Conversation(systemPrompt: "System")
    conversation = conversation.addingUserMessage("Hi")
    conversation = conversation.addingAssistantMessage("Hello!")

    #expect(conversation.messages.count == 2)
    #expect(conversation.messages[0].role == .user)
    #expect(conversation.messages[1].role == .assistant)
}

@Test func `conversation chaining user assistant user`() {
    let conversation = LLM.Conversation(systemPrompt: "System")
        .addingUserMessage("Question 1")
        .addingAssistantMessage("Answer 1")
        .addingUserMessage("Question 2")

    #expect(conversation.messages.count == 3)
    #expect(conversation.messages[0].role == .user)
    #expect(conversation.messages[0].textContent == "Question 1")
    #expect(conversation.messages[1].role == .assistant)
    #expect(conversation.messages[1].textContent == "Answer 1")
    #expect(conversation.messages[2].role == .user)
    #expect(conversation.messages[2].textContent == "Question 2")
}

@Test func `conversation original not mutated`() {
    let original = LLM.Conversation(systemPrompt: "System")
    _ = original.addingUserMessage("New message")

    #expect(original.messages.isEmpty)
}

@Test func `conversation preserves system prompt`() {
    let conversation = LLM.Conversation(systemPrompt: "Be helpful")
        .addingUserMessage("Hi")

    #expect(conversation.systemPrompt == "Be helpful")
}

@Test func `conversation preserves configuration`() {
    let config = LLM.ConversationConfiguration(
        modelType: .flagship,
        inference: .reasoning,
        temperature: 0.7,
    )
    let conversation = LLM.Conversation(
        systemPrompt: "System",
        configuration: config,
    ).addingUserMessage("Hi")

    #expect(conversation.configuration.modelType == .flagship)
    #expect(conversation.configuration.inference == .reasoning)
    #expect(conversation.configuration.temperature == 0.7)
}

// MARK: - Conversation.request(for:) - OpenAI Tests

@Test func `conversation request open AI system message included in messages`() {
    let conversation = LLM.Conversation(systemPrompt: "You are helpful")
        .addingUserMessage("Hello")

    let provider = LLM.Provider.openAI(apiKey: "test")
    let request = conversation.original.request(for: provider)

    // OpenAI: system should be in messages array, not in system field
    #expect(request.system == nil)
    #expect(request.messages.count == 2)
    #expect(request.messages[0].role == .system)
    #expect(request.messages[0].textContent == "You are helpful")
    #expect(request.messages[1].role == .user)
    #expect(request.messages[1].textContent == "Hello")
}

@Test func `conversation request open AI uses max completion tokens`() {
    let config = LLM.ConversationConfiguration(maxTokens: 500)
    let conversation = LLM.Conversation(
        systemPrompt: "System",
        configuration: config,
    ).addingUserMessage("Hi")

    let provider = LLM.Provider.openAI(apiKey: "test")
    let request = conversation.original.request(for: provider)

    #expect(request.max_tokens == nil)
    #expect(request.max_completion_tokens == 500)
}

@Test func `conversation request open AI uses stop`() {
    // GPT-5 models skip the stop parameter
    let config = LLM.ConversationConfiguration(stopTokens: ["END", "STOP"])
    let conversation = LLM.Conversation(
        systemPrompt: "System",
        configuration: config,
    ).addingUserMessage("Hi")

    let provider = LLM.Provider.openAI(apiKey: "test")
    let request = conversation.original.request(for: provider)

    #expect(request.stop == nil)
    #expect(request.stop_sequences == nil)
}

@Test func `conversation request open AI reasoning auto sets reasoning effort`() {
    let config = LLM.ConversationConfiguration(
        modelType: .flagship,
        inference: .reasoning,
    )
    let conversation = LLM.Conversation(
        systemPrompt: "System",
        configuration: config,
    ).addingUserMessage("Think about this")

    let provider = LLM.Provider.openAI(apiKey: "test")
    let request = conversation.original.request(for: provider)

    // GPT-5.2 with reasoning should auto-set reasoning_effort to .high
    #expect(request.reasoning_effort == .high)
}

@Test func `conversation request open AI reasoning skips temperature and top P`() {
    let config = LLM.ConversationConfiguration(
        inference: .reasoning,
        temperature: 0.5,
        topP: 0.9,
    )
    let conversation = LLM.Conversation(
        systemPrompt: "System",
        configuration: config,
    ).addingUserMessage("Hi")

    let provider = LLM.Provider.openAI(apiKey: "test")
    let request = conversation.original.request(for: provider)

    #expect(request.temperature == nil)
    #expect(request.top_p == nil)
}

@Test func `conversation request open AI direct includes temperature and top P`() {
    // GPT-5 models (default .fast) skip temperature and topP
    let config = LLM.ConversationConfiguration(
        inference: .direct,
        temperature: 0.5,
        topP: 0.9,
    )
    let conversation = LLM.Conversation(
        systemPrompt: "System",
        configuration: config,
    ).addingUserMessage("Hi")

    let provider = LLM.Provider.openAI(apiKey: "test")
    let request = conversation.original.request(for: provider)

    #expect(request.temperature == nil)
    #expect(request.top_p == nil)
}

@Test func `conversation request open AI no thinking`() {
    let config = LLM.ConversationConfiguration(inference: .reasoning)
    let conversation = LLM.Conversation(
        systemPrompt: "System",
        configuration: config,
    ).addingUserMessage("Hi")

    let provider = LLM.Provider.openAI(apiKey: "test")
    let request = conversation.original.request(for: provider)

    // OpenAI doesn't use thinking parameter
    #expect(request.thinking == nil)
}

// MARK: - Conversation.request(for:) - Anthropic Tests

@Test func `conversation request anthropic system field populated`() {
    let conversation = LLM.Conversation(systemPrompt: "You are helpful")
        .addingUserMessage("Hello")

    let provider = LLM.Provider.anthropic(apiKey: "test")
    let request = conversation.original.request(for: provider)

    // Anthropic with caching (default): system = nil, systemBlocks with cache_control on blocks
    #expect(request.system == nil)

    #expect(request.systemBlocks != nil)
    #expect(request.systemBlocks?[0].text == "You are helpful")
    #expect(request.systemBlocks?[0].cache_control != nil)
    #expect(request.messages.count == 1)
    #expect(request.messages[0].role == .user)
}

@Test func `conversation request anthropic uses max tokens`() {
    let config = LLM.ConversationConfiguration(maxTokens: 500)
    let conversation = LLM.Conversation(
        systemPrompt: "System",
        configuration: config,
    ).addingUserMessage("Hi")

    let provider = LLM.Provider.anthropic(apiKey: "test")
    let request = conversation.original.request(for: provider)

    #expect(request.max_tokens == 500)
    #expect(request.max_completion_tokens == nil)
}

@Test func `conversation request anthropic uses stop sequences`() {
    let config = LLM.ConversationConfiguration(stopTokens: ["END", "STOP"])
    let conversation = LLM.Conversation(
        systemPrompt: "System",
        configuration: config,
    ).addingUserMessage("Hi")

    let provider = LLM.Provider.anthropic(apiKey: "test")
    let request = conversation.original.request(for: provider)

    #expect(request.stop == nil)
    #expect(request.stop_sequences == ["END", "STOP"])
}

@Test func `conversation request anthropic skips frequency penalty`() {
    let config = LLM.ConversationConfiguration(frequencyPenalty: 0.5)
    let conversation = LLM.Conversation(
        systemPrompt: "System",
        configuration: config,
    ).addingUserMessage("Hi")

    let provider = LLM.Provider.anthropic(apiKey: "test")
    let request = conversation.original.request(for: provider)

    #expect(request.frequency_penalty == nil)
}

@Test func `conversation request anthropic reasoning includes thinking`() {
    let config = LLM.ConversationConfiguration(
        inference: .reasoning,
        maxReasoningTokens: 2048,
    )
    let conversation = LLM.Conversation(
        systemPrompt: "System",
        configuration: config,
    ).addingUserMessage("Think about this")

    let provider = LLM.Provider.anthropic(apiKey: "test")
    let request = conversation.original.request(for: provider)

    #expect(request.thinking != nil)
    #expect(request.thinking?.type == .enabled)
    #expect(request.thinking?.budget_tokens == 2048)
}

@Test func `conversation request anthropic reasoning no reasoning effort`() {
    let config = LLM.ConversationConfiguration(inference: .reasoning)
    let conversation = LLM.Conversation(
        systemPrompt: "System",
        configuration: config,
    ).addingUserMessage("Hi")

    let provider = LLM.Provider.anthropic(apiKey: "test")
    let request = conversation.original.request(for: provider)

    // Anthropic doesn't use reasoning_effort
    #expect(request.reasoning_effort == nil)
}

@Test func `conversation request anthropic selects correct model fast direct`() {
    let config = LLM.ConversationConfiguration(modelType: .fast, inference: .direct)
    let conversation = LLM.Conversation(
        systemPrompt: "System",
        configuration: config,
    ).addingUserMessage("Hi")

    let provider = LLM.Provider.anthropic(apiKey: "test")
    let request = conversation.original.request(for: provider)

    #expect(request.model == .claude45Haiku)
}

@Test func `conversation request anthropic selects correct model fast reasoning`() {
    let config = LLM.ConversationConfiguration(modelType: .fast, inference: .reasoning)
    let conversation = LLM.Conversation(
        systemPrompt: "System",
        configuration: config,
    ).addingUserMessage("Hi")

    let provider = LLM.Provider.anthropic(apiKey: "test")
    let request = conversation.original.request(for: provider)

    #expect(request.model == .claude45Haiku)
}

@Test func `conversation request anthropic selects correct model flagship`() {
    let config = LLM.ConversationConfiguration(modelType: .flagship, inference: .direct)
    let conversation = LLM.Conversation(
        systemPrompt: "System",
        configuration: config,
    ).addingUserMessage("Hi")

    let provider = LLM.Provider.anthropic(apiKey: "test")
    let request = conversation.original.request(for: provider)

    #expect(request.model == .claude47Opus)
}

// MARK: - Conversation JSON Serialization Tests

@Test func `conversation request serializes to correct JSON open AI`() throws {
    let conversation = LLM.Conversation(systemPrompt: "You are a helpful assistant")
        .addingUserMessage("What is 2+2?")
        .addingAssistantMessage("4")
        .addingUserMessage("And 3+3?")

    let request = conversation.original.request(for: .openAI(apiKey: "test"))

    let encoder = JSONEncoder()
    encoder.outputFormatting = [.sortedKeys]
    let data = try encoder.encode(request)
    let json = try #require(JSONSerialization.jsonObject(with: data) as? [String: Any])

    // Verify model
    #expect(json["model"] as? String == "gpt-5.4-nano")

    // Verify system is nil for OpenAI (system prompt is in messages)
    #expect(json["system"] == nil || json["system"] is NSNull)

    // Verify messages array structure
    let messages = try #require(json["messages"] as? [[String: Any]])
    #expect(messages.count == 4)

    #expect(messages[0]["role"] as? String == "system")
    #expect(messages[0]["content"] as? String == "You are a helpful assistant")

    #expect(messages[1]["role"] as? String == "user")
    #expect(messages[1]["content"] as? String == "What is 2+2?")

    #expect(messages[2]["role"] as? String == "assistant")
    #expect(messages[2]["content"] as? String == "4")

    #expect(messages[3]["role"] as? String == "user")
    #expect(messages[3]["content"] as? String == "And 3+3?")
}

@Test func `conversation request serializes to correct JSON anthropic`() throws {
    let conversation = LLM.Conversation(systemPrompt: "You are a helpful assistant")
        .addingUserMessage("What is 2+2?")
        .addingAssistantMessage("4")
        .addingUserMessage("And 3+3?")

    let request = conversation.original.request(for: .anthropic(apiKey: "test"))

    let encoder = JSONEncoder()
    encoder.outputFormatting = [.sortedKeys]
    let data = try encoder.encode(request)
    let json = try #require(JSONSerialization.jsonObject(with: data) as? [String: Any])

    // Verify model
    #expect(json["model"] as? String == "claude-haiku-4-5")

    // Verify system is an array (per-block caching with cache_control on blocks)
    let systemBlocks = try #require(json["system"] as? [[String: Any]])
    #expect(systemBlocks.count == 1)
    #expect(systemBlocks[0]["type"] as? String == "text")
    #expect(systemBlocks[0]["text"] as? String == "You are a helpful assistant")
    #expect(systemBlocks[0]["cache_control"] != nil)
    #expect(json["cache_control"] == nil || json["cache_control"] is NSNull)

    // Verify messages array (should NOT include system message)
    // Anthropic uses content block format: [{"type": "text", "text": "..."}]
    let messages = try #require(json["messages"] as? [[String: Any]])
    #expect(messages.count == 3)

    #expect(messages[0]["role"] as? String == "user")
    let content0 = try #require(messages[0]["content"] as? [[String: Any]])
    #expect(content0.first?["text"] as? String == "What is 2+2?")

    #expect(messages[1]["role"] as? String == "assistant")
    let content1 = try #require(messages[1]["content"] as? [[String: Any]])
    #expect(content1.first?["text"] as? String == "4")

    #expect(messages[2]["role"] as? String == "user")
    let content2 = try #require(messages[2]["content"] as? [[String: Any]])
    #expect(content2.first?["text"] as? String == "And 3+3?")
}

@Test func `conversation request serializes to correct JSON with reasoning`() throws {
    let config = LLM.ConversationConfiguration(
        modelType: .flagship,
        inference: .reasoning,
        maxTokens: 1000,
        maxReasoningTokens: 2048,
    )
    let conversation = LLM.Conversation(
        systemPrompt: "Think step by step",
        configuration: config,
    ).addingUserMessage("Solve this puzzle")

    // Test OpenAI serialization
    let openAIRequest = conversation.original.request(for: .openAI(apiKey: "test"))
    let openAIData = try JSONEncoder().encode(openAIRequest)
    let openAIJson = try #require(JSONSerialization.jsonObject(with: openAIData) as? [String: Any])

    #expect(openAIJson["model"] as? String == "gpt-5.5")
    #expect(openAIJson["reasoning_effort"] as? String == "high")
    #expect(openAIJson["max_completion_tokens"] as? Int == 3048) // 1000 + 2048
    #expect(openAIJson["thinking"] == nil || openAIJson["thinking"] is NSNull)

    // Test Anthropic serialization
    let anthropicRequest = conversation.original.request(for: .anthropic(apiKey: "test"))
    let anthropicData = try JSONEncoder().encode(anthropicRequest)
    let anthropicJson = try #require(JSONSerialization.jsonObject(with: anthropicData) as? [String: Any])

    #expect(anthropicJson["model"] as? String == "claude-opus-4-7")
    #expect(anthropicJson["reasoning_effort"] == nil || anthropicJson["reasoning_effort"] is NSNull)
    // Anthropic: only maxTokens for output (thinking has separate budget)
    #expect(anthropicJson["max_tokens"] as? Int == 1000)
    let thinking = anthropicJson["thinking"] as? [String: Any]
    #expect(thinking?["type"] as? String == "adaptive")
    #expect(thinking?["budget_tokens"] == nil || thinking?["budget_tokens"] is NSNull)
    // Adaptive thinking uses output_config with effort
    let outputConfig = anthropicJson["output_config"] as? [String: Any]
    #expect(outputConfig?["effort"] as? String == "high")
}

// MARK: - ConversationConfiguration Tests

@Test func `conversation configuration defaults`() {
    let config = LLM.ConversationConfiguration()

    #expect(config.modelType == .fast)
    #expect(config.inference == .direct)
    #expect(config.temperature == nil)
    #expect(config.frequencyPenalty == nil)
    #expect(config.topP == nil)
    #expect(config.maxTokens == nil)
    #expect(config.maxReasoningTokens == nil)
    #expect(config.reasoningEffort == nil)
    #expect(config.stopTokens == nil)
}

@Test func `conversation configuration custom values`() {
    let config = LLM.ConversationConfiguration(
        modelType: .flagship,
        inference: .reasoning,
        temperature: 0.8,
        frequencyPenalty: 0.3,
        repeatPenalty: 0.2,
        topP: 0.95,
        maxTokens: 1000,
        maxReasoningTokens: 500,
        reasoningEffort: .medium,
        stopTokens: ["END"],
    )

    #expect(config.modelType == .flagship)
    #expect(config.inference == .reasoning)
    #expect(config.temperature == 0.8)
    #expect(config.frequencyPenalty == 0.3)
    #expect(config.repeatPenalty == 0.2)
    #expect(config.topP == 0.95)
    #expect(config.maxTokens == 1000)
    #expect(config.maxReasoningTokens == 500)
    #expect(config.reasoningEffort == .medium)
    #expect(config.stopTokens == ["END"])
}

// MARK: - Caching Tests

@Test func `conversation configuration caching defaults`() {
    let config = LLM.ConversationConfiguration()

    #expect(config.enableCaching == true)
    #expect(config.cacheTTL == nil)
}

@Test func `conversation configuration caching enabled`() {
    let config = LLM.ConversationConfiguration(
        enableCaching: true,
        cacheTTL: .oneHour,
    )

    #expect(config.enableCaching == true)
    #expect(config.cacheTTL == .oneHour)
}

@Test func `conversation request anthropic caching disabled uses string system`() {
    let config = LLM.ConversationConfiguration(enableCaching: false)
    let conversation = LLM.Conversation(
        systemPrompt: "You are helpful",
        configuration: config,
    ).addingUserMessage("Hello")

    let provider = LLM.Provider.anthropic(apiKey: "test")
    let request = conversation.original.request(for: provider)

    #expect(request.system == "You are helpful")
    #expect(request.systemBlocks == nil)
}

@Test func `conversation request anthropic caching enabled uses system blocks`() {
    let config = LLM.ConversationConfiguration(enableCaching: true)
    let conversation = LLM.Conversation(
        systemPrompt: "You are helpful",
        configuration: config,
    ).addingUserMessage("Hello")

    let provider = LLM.Provider.anthropic(apiKey: "test")
    let request = conversation.original.request(for: provider)

    // With caching, should use systemBlocks with per-block cache_control
    #expect(request.system == nil)
    #expect(request.systemBlocks != nil)
    #expect(request.systemBlocks?[0].text == "You are helpful")
    #expect(request.systemBlocks?[0].cache_control != nil)
}

@Test func `conversation request anthropic caching enabled with TTL`() {
    let config = LLM.ConversationConfiguration(
        enableCaching: true,
        cacheTTL: .fiveMinutes,
    )
    let conversation = LLM.Conversation(
        systemPrompt: "System",
        configuration: config,
    ).addingUserMessage("Hi")

    let provider = LLM.Provider.anthropic(apiKey: "test")
    let request = conversation.original.request(for: provider)

    #expect(request.systemBlocks?[0].cache_control?.ttl == .fiveMinutes)
}

@Test func `conversation request caches conversation history anthropic`() throws {
    let conversation = LLM.Conversation(systemPrompt: "You are helpful")
        .addingUserMessage("What is 2+2?")
        .addingAssistantMessage("4")
        .addingUserMessage("And 3+3?")

    let request = conversation.original.request(for: .anthropic(apiKey: "test"))

    let encoder = JSONEncoder()
    encoder.outputFormatting = [.sortedKeys]
    let data = try encoder.encode(request)
    let json = try #require(JSONSerialization.jsonObject(with: data) as? [String: Any])
    let messages = try #require(json["messages"] as? [[String: Any]])

    // 3 Anthropic messages: user, assistant, user
    #expect(messages.count == 3)

    // Penultimate message (assistant, index 1) should have cache_control on its last content block
    let penultimateContent = try #require(messages[1]["content"] as? [[String: Any]])
    let lastBlock = try #require(penultimateContent.last)
    let cacheControl = try #require(lastBlock["cache_control"] as? [String: Any])
    #expect(cacheControl["type"] as? String == "ephemeral")

    // Last message (user, index 2) should NOT have cache_control
    let lastContent = try #require(messages[2]["content"] as? [[String: Any]])
    for block in lastContent {
        #expect(block["cache_control"] == nil)
    }
}

@Test func `conversation request no cache on messages when caching disabled`() throws {
    let config = LLM.ConversationConfiguration(enableCaching: false)
    let conversation = LLM.Conversation(
        systemPrompt: "System",
        configuration: config,
    )
    .addingUserMessage("Hello")
    .addingAssistantMessage("Hi")
    .addingUserMessage("Bye")

    let request = conversation.original.request(for: .anthropic(apiKey: "test"))

    let data = try JSONEncoder().encode(request)
    let json = try #require(JSONSerialization.jsonObject(with: data) as? [String: Any])
    let messages = try #require(json["messages"] as? [[String: Any]])

    // No message should have cache_control on any content block
    for message in messages {
        if let content = message["content"] as? [[String: Any]] {
            for block in content {
                #expect(block["cache_control"] == nil)
            }
        }
    }
}

@Test func `conversation request no cache on messages single message`() throws {
    let conversation = LLM.Conversation(systemPrompt: "System")
        .addingUserMessage("Hello")

    let request = conversation.original.request(for: .anthropic(apiKey: "test"))

    let data = try JSONEncoder().encode(request)
    let json = try #require(JSONSerialization.jsonObject(with: data) as? [String: Any])
    let messages = try #require(json["messages"] as? [[String: Any]])

    // Only 1 message → no penultimate → no message-level cache breakpoint
    #expect(messages.count == 1)
    let content = try #require(messages[0]["content"] as? [[String: Any]])
    for block in content {
        #expect(block["cache_control"] == nil)
    }
}

@Test func `conversation request caches tool result turn anthropic`() throws {
    let toolCall = LLM.OpenAICompatibleAPI.ToolCall(
        id: "call_123",
        type: "function",
        function: LLM.OpenAICompatibleAPI.FunctionCall(
            name: "get_weather",
            arguments: "{\"city\":\"Seattle\"}",
        ),
    )
    let conversation = LLM.Conversation(systemPrompt: "You are helpful")
        .addingUserMessage("What's the weather?")
        .addingAssistantToolCallMessage([toolCall])
        .addingToolResultMessage(toolCallId: "call_123", content: "Sunny, 72°F")
        .addingUserMessage("Thanks!")

    let request = conversation.original.request(for: .anthropic(apiKey: "test"))

    let data = try JSONEncoder().encode(request)
    let json = try #require(JSONSerialization.jsonObject(with: data) as? [String: Any])
    let messages = try #require(json["messages"] as? [[String: Any]])

    // Anthropic merges: user (What's the weather?), assistant (tool_use), user (tool_result + Thanks!)
    // Wait — tool_result is role: user, and "Thanks!" is also role: user, so they merge.
    // So: 3 messages: user, assistant, user(tool_result + text)
    #expect(messages.count == 3)

    // Penultimate = assistant (index 1) — should have cache_control on last block
    let penultimateContent = try #require(messages[1]["content"] as? [[String: Any]])
    let lastBlock = try #require(penultimateContent.last)
    #expect(lastBlock["cache_control"] != nil)
}

@Test func `conversation request open AI caching has no effect`() {
    let config = LLM.ConversationConfiguration(enableCaching: true)
    let conversation = LLM.Conversation(
        systemPrompt: "You are helpful",
        configuration: config,
    ).addingUserMessage("Hello")

    let provider = LLM.Provider.openAI(apiKey: "test")
    let request = conversation.original.request(for: provider)

    // OpenAI doesn't use system field or systemBlocks
    #expect(request.system == nil)
    #expect(request.systemBlocks == nil)
    #expect(request.messages[0].role == .system)
    #expect(request.messages[0].textContent == "You are helpful")
}
