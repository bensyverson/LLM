//
//  LLM+Send.swift
//  LLM
//
//  The public way to send a neutral request. The formats themselves are in Wires/.
//

import Foundation
#if canImport(FoundationNetworking)
    import FoundationNetworking
#endif

public extension LLM {
    /// Sends a request and returns the complete reply.
    ///
    /// The reply is streamed behind the scenes, apart from spoken replies in some formats, so it can take as long as it needs: the timeout
    /// given to ``init(provider:chatLimiter:embeddingLimiter:timeout:)`` only limits how long
    /// the provider may go without sending anything.
    ///
    /// ```swift
    /// let response = try await llm.send(.init(model: "gpt-6.2-sol", user: "What is 17 × 23?"))
    /// print(response.text ?? "")
    /// ```
    ///
    /// - Throws: ``APIError`` if the request fails, or `CancellationError` if the task is cancelled.
    ///   A model that declines to answer is not an error: see ``StopReason/refusal``.
    func send(_ request: Request) async throws -> Response {
        try await deliver(request) { _ in }
    }

    /// Sends a request and returns its reply piece by piece, ending with ``Event/completed(_:)``.
    ///
    /// Dropping the stream, or cancelling the task that reads it, cancels the request. A cancelled
    /// task sees the stream end without a ``Event/completed(_:)`` event.
    ///
    /// ```swift
    /// for try await event in llm.stream(request) {
    ///     switch event {
    ///     case let .reasoning(delta): showThinking(delta)
    ///     case let .text(delta, _): show(delta)
    ///     case .toolCall, .audio: break
    ///     case let .completed(response): history.append(response.message)
    ///     }
    /// }
    /// ```
    ///
    /// - Returns: A stream that throws ``APIError`` if the request fails, before or partway through the reply.
    nonisolated func stream(_ request: Request) -> AsyncThrowingStream<Event, any Error> {
        AsyncThrowingStream { continuation in
            let task = Task {
                do {
                    let response = try await deliver(request) { continuation.yield($0) }
                    continuation.yield(.completed(response))
                    continuation.finish()
                } catch {
                    continuation.finish(throwing: error)
                }
            }
            continuation.onTermination = { _ in task.cancel() }
        }
    }

    /// The JSON body of a request for a whole reply, such as a batch API takes.
    ///
    /// ``send(_:)`` posts the same thing with the members that turn on streaming.
    ///
    /// - Throws: ``APIError`` if the provider's API can't express the request, or its ``Request/facts`` rule it out.
    static func body(for request: Request, provider: Provider) throws -> Data {
        try request.checkFacts()
        return try provider.coder(for: request).body(for: request.withoutForeignData(for: provider), streaming: false)
    }
}

extension LLM {
    private func deliver(_ request: Request, onEvent: (Event) -> Void) async throws -> Response {
        try await reportingFailures {
            let request = request.withoutForeignData(for: provider)
            try request.checkFacts()
            try await chatRateLimiter.acquire(tokens: request.estimatedTokens)
            let coder = provider.coder(for: request)
            var response: Response
            if coder.canStream(request) {
                response = try await stream(request, through: coder, onEvent: onEvent)
            } else {
                response = try await send(request, through: coder)
                response.replay(to: onEvent)
            }
            if let audio = request.audio {
                response.settleAudio(audio, limit: request.maxOutputTokens)
            }
            return response.marked(from: provider)
        }
    }

    /// Runs a request, turning whatever it throws into an ``APIError`` or a `CancellationError`.
    func reportingFailures<Result>(_ request: () async throws -> Result) async throws -> Result {
        do {
            return try await request()
        } catch let error as APIError {
            throw error
        } catch let error as EncodingError {
            throw APIError(kind: .invalidRequest, message: "The request can't be written as JSON. \(error)")
        } catch {
            // Network layers each have their own way of saying that they were cancelled.
            if Task.isCancelled || error is CancellationError || (error as? URLError)?.code == .cancelled {
                throw CancellationError()
            }
            throw APIError(kind: .transport, message: error is URLError ? error.localizedDescription : "\(error)")
        }
    }
}

extension LLM.Provider {
    /// The format a request goes out in: the one it names, or else the provider's own.
    func coder(for request: LLM.Request) -> any WireCoder.Type {
        switch request.wire ?? defaultWire(for: request) {
        case .messages: MessagesCoder.self
        case .responses: ResponsesCoder.self
        case .chatCompletions:
            switch self {
            case .openAI: OpenAIChat.self
            case .openRouter: OpenRouterChat.self
            case .mistral: MistralChat.self
            case .anthropic, .lmStudio, .localhost, .other: StandardChat.self
            }
        }
    }

    private func defaultWire(for request: LLM.Request) -> LLM.Wire {
        switch self {
        case .anthropic: .messages
        // Spoken replies, and the models made for them, are only on the older API. Current
        // models that can hear take recordings only on the newer one.
        case .openAI: request.audio != nil || request.model.rawValue.contains("audio") ? .chatCompletions : .responses
        case .openRouter, .mistral, .lmStudio, .localhost, .other: .chatCompletions
        }
    }
}

private extension LLM.Response {
    /// Passes on a reply that arrived whole as the events a stream would have given.
    func replay(to onEvent: (LLM.Event) -> Void) {
        if let reasoning {
            onEvent(.reasoning(reasoning))
        }
        for case let .text(text, phase) in message.content {
            onEvent(.text(text, phase: phase))
        }
        for (index, call) in toolCalls.enumerated() {
            onEvent(.toolCall(LLM.ToolCallDelta(
                index: index, id: call.id, name: call.function.name, argumentsFragment: call.function.arguments,
            )))
        }
        if let audio {
            onEvent(.audio(audio.data))
        }
    }

    /// Fills in what a spoken reply leaves out.
    mutating func settleAudio(_ requested: LLM.AudioOutput, limit: Int?) {
        audio?.format = requested.format
        if audio == nil, stopReason == .endTurn {
            warnings.append("The reply has no audio, though the request asked for it.")
        }
        // Streams with audio never say why they ended.
        if audio != nil, stopReason == .endTurn, let limit, usage.outputTokens >= limit {
            stopReason = .maxTokens
        }
    }
}

private extension LLM.Request {
    /// A rough count for the rate limiter, from the length of the text alone, as the original API does.
    var estimatedTokens: Int {
        func length(_ block: LLM.Block) -> Int {
            switch block {
            case let .text(text, _), let .reasoning(text, _): text.count
            case let .toolCall(call): call.function.arguments.count
            case let .toolResult(result): result.content.map(length).reduce(0, +)
            case .image, .document, .audio, .opaque, .unrecognized: 0
            }
        }
        return ((system?.count ?? 0) + messages.flatMap(\.content).map(length).reduce(0, +)) / 2
    }
}
