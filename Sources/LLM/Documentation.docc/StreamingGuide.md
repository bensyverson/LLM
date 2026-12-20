# Streaming

Receive incremental response deltas as the model generates text.

## Overview

Streaming lets you display partial results to the user as the model generates them,
rather than waiting for the full response. LLM provides streaming through
`AsyncThrowingStream<StreamEvent, Error>`.

### Stream a conversation

```swift
let stream = await openai.streamChat(conversation: conversation)

for try await event in stream {
    switch event {
    case .textDelta(let text):
        print(text, terminator: "")
    case .thinkingDelta(let thinking):
        // Model's internal reasoning (Anthropic extended thinking, OpenAI reasoning)
        break
    case .toolCallDelta(let delta):
        // Incremental tool call data
        break
    case .completed(let response):
        // Final ConversationResponse with full text and updated conversation
        print("\n---")
        print("Total tokens: \(response.rawResponse.usage.total_tokens ?? 0)")
    }
}
```

### Convenience methods

Start a new streaming conversation or continue an existing one:

```swift
// Start new
let stream = await openai.streamConversation(
    systemPrompt: "You are a helpful assistant.",
    userMessage: "Tell me a story."
)

// Continue existing
let stream = await openai.streamContinueConversation(
    conversation,
    userMessage: "Make it longer."
)
```

### Stream events

- ``LLM/LLM/StreamEvent/textDelta(_:)`` — A fragment of the model's text response.
- ``LLM/LLM/StreamEvent/thinkingDelta(_:)`` — A fragment of the model's reasoning.
- ``LLM/LLM/StreamEvent/toolCallDelta(_:)`` — Incremental tool call data (id, name, arguments).
- ``LLM/LLM/StreamEvent/completed(_:)`` — The final ``LLM/LLM/ConversationResponse`` with accumulated results.

The `.completed` event is always the last event in the stream and contains the same
``LLM/LLM/ConversationResponse`` you would get from the non-streaming API.

### Errors, warnings and cancellation

If the provider reports an error partway through, the stream throws
``LLM/LLM/OpenAICompatibleAPI/OpenAIError/providerError(code:message:)``. Any text already
received has been delivered, but there is no `.completed` event.

If a provider sends something the library doesn't recognize, that part is skipped, the
stream goes on, and ``LLM/LLM/ConversationResponse/warnings`` on the `.completed` event
says what was skipped. There is also a warning if the stream ends without saying that the reply
is finished. It may have broken off, though some local servers never mark the end.

To stop early, break out of the loop and let go of the stream, or cancel the task reading it.
Either one cancels the underlying request.

### Multimodal messages

Streaming works identically with multimodal messages — no special handling is needed.
Use the `[ContentPart]` overloads to include images in streamed conversations:

```swift
let stream = await openai.streamConversation(
    systemPrompt: "You are a helpful assistant.",
    userMessage: [
        .text("What's in this image?"),
        .image(data: imageData, mediaType: "image/jpeg"),
    ]
)
```
