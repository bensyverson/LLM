//
//  DocSnippets.swift
//  LLMTests
//
//  Compiles the snippets of the guides, as a user of the library would write them. Never run.
//

import Foundation
import LLM
import Testing

private func show(_: String) {}
private func showThinking(_: String) {}
private func prepare(_: LLM.ToolCallDelta) {}
private func finish(_: LLM.Response) {}
private func play(_: Data?) {}
private func run(_: LLM.OpenAICompatibleAPI.ToolCall) -> String {
    ""
}

private func docSnippets(
    ticket: String, subject: String, png: Data, pdf: Data, recording: Data, data: Data,
    weather: LLM.OpenAICompatibleAPI.ToolDefinition,
) async throws {
    // MakingDecisions.md
    let llm = LLM(provider: .openRouter(apiKey: "sk-or-..."))
    let decision = try await llm.decide(.init(
        model: "typesafe/jev-1.14",
        state: .string(ticket),
        questions: [
            .choice("team", "Which team handles this?", options: [
                .init("billing", "Payments, invoices, refunds"),
                .init("technical", "Bugs and outages"),
            ]),
            .predicate("urgent", "Does this need a reply today?"),
            .score("anger", "How frustrated is the customer?", levels: ["Calm", "Annoyed", "Furious"]),
        ],
    ))
    let team = try decision.choice("team").key
    let isUrgent = try decision.probability("urgent") >= 0.8
    let anger = try decision.score("anger").value
    _ = (team, isUrgent, anger)
    let state = JSONValue.object(["subject": .string(subject), "plan": .string("growth")])
    _ = state

    // SendingRequests.md
    let anthropic = LLM(provider: .anthropic(apiKey: "sk-ant-..."))
    let response = try await anthropic.send(.init(
        model: "claude-opus-5-5", system: "Be brief.", user: "What is the capital of France?", effort: .high,
    ))
    print(response.text ?? "")

    var request = LLM.Request(model: "claude-opus-5-5", user: "x")
    request.extraBody["service_tier"] = .string("flex")

    let info = try await llm.modelInfo(for: "mistral-5-flash")
    _ = info.facts.efforts
    _ = info.facts.imageInput
    _ = info.facts.contextWindow
    let checked = LLM.Request(model: info.id, user: "Hello!", effort: .medium, facts: info.facts)
    _ = try await llm.send(checked)

    for try await event in llm.stream(request) {
        switch event {
        case let .reasoning(delta): print(delta, terminator: "")
        case let .text(delta, _): print(delta, terminator: "")
        case .toolCall, .audio: break
        case let .completed(response): print("\n\(response.usage.outputTokens) tokens")
        }
    }

    var conversation = LLM.Request(model: "gpt-6.2-sol", user: "Name a river.")
    let first = try await llm.send(conversation)
    conversation.messages.append(first.message)
    conversation.messages.append(.user("Where does it end?"))
    _ = try await llm.send(conversation)
    conversation.messages = conversation.messages.droppingReasoning()

    var toolRequest = LLM.Request(model: "google/gemini-4-argon", user: "Weather in Paris?", tools: [weather])
    var toolResponse = try await llm.send(toolRequest)
    while toolResponse.stopReason == .toolUse {
        toolRequest.messages.append(toolResponse.message)
        toolRequest.messages.append(.toolResults(toolResponse.toolCalls.map { call in
            LLM.ToolResult(id: call.id, content: [.text(run(call))])
        }))
        toolResponse = try await llm.send(toolRequest)
    }

    _ = LLM.Message.user([
        .text("What is this?"),
        .image(data: png, mediaType: "image/png"),
        .document(data: pdf, mediaType: "application/pdf", title: "manual.pdf"),
    ])

    _ = try await llm.send(.init(model: "gpt-6.3-astra", messages: [
        .user([.audio(data: recording, format: .wav), .text("What is being asked here?")]),
    ]))

    let openAI = LLM(provider: .openAI(apiKey: "sk-..."))
    var spoken = LLM.Request(model: "gpt-audio-1.5", user: "Good morning!")
    spoken.audio = .init(voice: "alloy", format: .wav)
    let reply = try await openAI.send(spoken)
    play(reply.audio?.data)
    print(reply.text ?? "")
    spoken.messages.append(reply.message)

    let local = LLM(provider: .localhost(port: 8080))
    _ = try await local.send(.init(model: "qwen4-35b-a3b", user: "Hello!", wire: .responses))

    do {
        _ = try await llm.send(request)
    } catch let error as LLM.APIError where error.isRetryable {
        try await Task.sleep(for: error.retryAfter ?? .seconds(5))
        _ = try await llm.send(request)
    }

    // MigratingFromTiers.md
    var migrated = LLM.Request(model: "claude-opus-5-5", system: "Be brief.", user: "Name a river.")
    let firstReply = try await llm.send(migrated)
    migrated.messages += [firstReply.message, .user("Where does it end?")]

    for try await event in llm.stream(migrated) {
        switch event {
        case let .text(delta, _): show(delta)
        case let .reasoning(delta): showThinking(delta)
        case let .toolCall(delta): prepare(delta)
        case .audio: break
        case let .completed(response): finish(response)
        }
    }
    migrated.messages += [response.message, .toolResults(response.toolCalls.map { call in
        LLM.ToolResult(id: call.id, content: [.text(run(call))])
    })]
    var old = try JSONDecoder().decode(LLM.Conversation.self, from: data)
    old.configuration.model = "claude-opus-5-5"
    let converted = await LLM.Request(conversation: old, provider: llm.provider)
    _ = converted
    do {
        _ = try await llm.send(migrated)
    } catch let error as LLM.APIError where error.kind == .rateLimited {
        _ = error
    }

    // LLM+Catalog.swift doc comment, LLM+Decide.swift doc comment
    _ = try await llm.decide(.init(
        model: "typesafe/jev-1.14",
        state: .string(ticket),
        questions: [
            .choice("team", "Which team handles this?", options: [.init("billing", "Payments"), .init("technical", "Bugs")]),
            .predicate("urgent", "Does this need a reply today?"),
        ],
    ))

    // README.md
    let readme = try await llm.send(.init(model: "gpt-6.2-sol", user: "What is the capital of France?"))
    print(readme.text ?? "")
    for try await event in llm.stream(.init(model: "gpt-6.2-sol", user: "Tell me a story.", effort: .low)) {
        if case let .text(delta, _) = event {
            print(delta, terminator: "")
        }
    }

    // GettingStarted.md, MultimodalContent.md, ToolsGuide.md
    _ = try await llm.send(.init(model: "claude-opus-5-5", messages: [
        .user([
            .text("What's in this image?"),
            .image(data: png, mediaType: "image/jpeg"),
        ]),
    ]))
    request.toolChoice = LLM.OpenAICompatibleAPI.ToolChoice.none
    request.toolChoice = .tool(name: "get_weather")
    _ = LLM.ToolResult(id: "1", content: [.text("Here is the screenshot"), .image(data: png, mediaType: "image/png")])
    let patient = LLM(provider: .lmStudio, timeout: 600)
    _ = patient
}

/// Every deprecated method, called the way existing programs call it. They must keep compiling unchanged.
@available(*, deprecated, message: "Calls the original API.")
private func originalCallSites(llm: LLM, parts: [LLM.OpenAICompatibleAPI.ContentPart]) async throws {
    let config = LLM.ChatConfiguration(
        systemPrompt: "Be brief.", user: "Capital of France?", modelType: .flagship, inference: .reasoning,
    )
    let answer: String = try await llm.chat(configuration: config)
    let raw: LLM.OpenAICompatibleAPI.ChatCompletionResponse = try await llm.chat(configuration: config)
    _ = (answer, raw, config.request(for: .openAI(apiKey: "k")))
    var result = try await llm.startConversation(systemPrompt: "Be brief.", userMessage: "Name a river.")
    result = try await llm.continueConversation(result.conversation, userMessage: "Where does it end?")
    result = try await llm.startConversation(systemPrompt: "Be brief.", userMessage: parts)
    result = try await llm.continueConversation(result.conversation, userMessage: parts)
    var configuration = LLM.ConversationConfiguration(inference: .reasoning)
    configuration.model = "claude-opus-5-5"
    result = try await llm.startConversation(
        systemPrompt: "Be brief.", userMessage: "Name a river.", configuration: configuration,
    )
    result = try await llm.chat(conversation: result.conversation)
    _ = result.conversation.request(for: .openAI(apiKey: "k"))
    _ = LLM.Provider.openAI(apiKey: "k").model(type: .fast, inference: .direct)
    _ = LLM.OpenAICompatibleAPI.oneShot(systemMessage: "Be brief.", prompt: "Name a river.")
    _ = try await LLM.OpenAICompatibleAPI.openAI(apiKey: "k").chatCompletion(with: Data())

    // ImageHandling.md
    await llm.setImageResizer { data, _, _ in data }
    await llm.setImageDescriber { _, _ in "A photo of a sunset" }

    for try await event in await llm.streamChat(conversation: result.conversation) {
        switch event {
        case let .textDelta(text): print(text, terminator: "")
        case let .completed(response): print("\nDone: \(response.text ?? "")")
        default: break
        }
    }
    _ = await llm.streamConversation(systemPrompt: "Be brief.", userMessage: "Tell me a story.")
    _ = await llm.streamConversation(systemPrompt: "Be brief.", userMessage: parts)
    _ = await llm.streamContinueConversation(result.conversation, userMessage: "Make it longer.")
    _ = await llm.streamContinueConversation(result.conversation, userMessage: parts)
}
