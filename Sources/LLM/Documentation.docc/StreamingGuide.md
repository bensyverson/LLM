# Streaming

Show a reply as the model writes it.

## Overview

``LLM/LLM/stream(_:)`` takes the same ``LLM/LLM/Request`` as ``LLM/LLM/send(_:)``, and passes on each piece of the
reply as it arrives:

```swift
for try await event in llm.stream(request) {
    switch event {
    case let .text(delta, _):
        print(delta, terminator: "")
    case let .reasoning(delta):
        showThinking(delta)
    case let .toolCall(delta):
        prepare(delta)
    case .audio:
        break
    case let .completed(response):
        request.messages.append(response.message)
    }
}
```

### Events

- ``LLM/LLM/Event/text(_:phase:)`` is more of the reply's text.
- ``LLM/LLM/Event/reasoning(_:)`` is more of the model's reasoning, where the provider shares it.
- ``LLM/LLM/Event/toolCall(_:)`` is more of a tool call: its id and name first, then its arguments in fragments.
- ``LLM/LLM/Event/audio(_:)`` is more of a spoken reply.
- ``LLM/LLM/Event/completed(_:)`` is always the last event. It holds the same ``LLM/LLM/Response`` that
  ``LLM/LLM/send(_:)`` returns.

Wait for the completed reply before you run a tool. Until then, a call's arguments aren't whole.

### Errors and cancellation

The stream throws an ``LLM/LLM/APIError`` if the request fails, or if the reply breaks off or reports an error partway
through. What already arrived has been delivered, but there is no ``LLM/LLM/Event/completed(_:)``.

To stop early, break out of the loop and let go of the stream, or cancel the task that reads it. Either one cancels the
request. A cancelled task sees the stream end without a ``LLM/LLM/Event/completed(_:)``.

## Topics

### Streaming

- ``LLM/LLM/stream(_:)``
- ``LLM/LLM/Event``
- ``LLM/LLM/ToolCallDelta``
