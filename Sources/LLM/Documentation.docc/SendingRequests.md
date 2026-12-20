# Sending Requests

Send one request, in one form, to any provider, and get back everything the model said.

## Overview

``LLM/LLM/send(_:)`` and ``LLM/LLM/stream(_:)`` take an ``LLM/LLM/Request`` and work the same way with every
provider. You name an exact model, and the library writes the request in the provider's own API format.

```swift
import LLM

let llm = LLM(provider: .anthropic(apiKey: "sk-ant-..."))

let response = try await llm.send(.init(
    model: "claude-opus-5-5",
    system: "Be brief.",
    user: "What is the capital of France?",
    effort: .high
))
print(response.text ?? "")
```

Use this API for new code. ``LLM/LLM/Conversation`` and ``LLM/LLM/ChatConfiguration`` keep working, but they
can't carry reasoning from one turn to the next.

### What gets sent

Settings you leave out aren't sent, so the provider decides. Settings you do give are sent as they are: if the
model refuses one, you get an ``LLM/LLM/APIError`` with the provider's explanation. Many current models refuse
`temperature`, for example, and each accepts its own range of ``LLM/LLM/Effort`` values.

There are two exceptions, where the default would surprise you:

- Claude and OpenAI hide their reasoning unless asked, so the library asks for a readable summary. Turn that off
  with `reasoningDisplay: .omitted`.
- Claude doesn't cache prompts unless asked, so the library asks. Turn that off with `caching: .off`.

For anything the library doesn't cover, put it in ``LLM/LLM/Request/extraBody``:

```swift
request.extraBody["service_tier"] = .string("flex")
```

### Finding out what a model accepts

``LLM/LLM/models()`` lists what a provider offers, and ``LLM/LLM/modelInfo(for:)`` looks up one model:

```swift
let info = try await llm.modelInfo(for: "mistral-5-flash")
info.facts.efforts        // [.low, .high, .max]
info.facts.imageInput     // true
info.facts.contextWindow  // 1048576
```

Pass the facts along, and a request that the model can't take fails before it is sent:

```swift
let request = LLM.Request(model: info.id, user: "Hello!", effort: .medium, facts: info.facts)
_ = try await llm.send(request)  // "mistral-5-flash accepts effort low, high or max, not medium."
```

This matters most on OpenRouter, which quietly ignores or replaces settings a model doesn't take.

A fact that is `nil` is unknown, and rules nothing out. Providers differ in how much they say:

| Provider | Efforts | Images | PDFs | Tools | Sampling | Context | Output limit | Deprecated |
|---|---|---|---|---|---|---|---|---|
| `.anthropic` | Yes | Yes | Yes | | | Yes | Yes | Yes |
| `.openRouter` | Most models | Yes | If the model reads them itself | Yes | Yes | Yes | Yes | Yes |
| `.mistral` | Yes | Yes | | Yes | | Yes | | Yes |
| `.openAI` | | | | | | | | Yes |
| Local servers | If listed | If listed | If listed | | | If listed | | |

Facts are yours to keep or correct: set one to `nil` to stop it from being checked. The library asks for them only
when you do, so look them up once and reuse them, and again when you change models. Sizes such as
``LLM/LLM/ModelFacts/contextWindow`` are for you to read, and aren't checked.

### Streaming

``LLM/LLM/stream(_:)`` passes on text, reasoning and tool calls as they arrive, then the complete reply:

```swift
for try await event in llm.stream(request) {
    switch event {
    case let .reasoning(delta): print(delta, terminator: "")
    case let .text(delta, _): print(delta, terminator: "")
    case .toolCall, .audio: break
    case let .completed(response): print("\n\(response.usage.outputTokens) tokens")
    }
}
```

Stop reading to cancel the request.

``LLM/LLM/send(_:)`` streams behind the scenes too, so a model can think for as long as it likes. The timeout
only limits how long the provider may send nothing at all, before the reply or partway through it.

### Continuing a conversation

A conversation is an array of ``LLM/LLM/Message`` that you keep. Append each reply's message as it is:

```swift
var request = LLM.Request(model: "gpt-6.2-sol", user: "Name a river.")
let first = try await llm.send(request)

request.messages.append(first.message)
request.messages.append(.user("Where does it end?"))
let second = try await llm.send(request)
```

The message holds more than text. Models pick up their earlier reasoning from it, and providers sign or encrypt
that reasoning. The library sends it back untouched, and only to the server it came from, so you can switch models
or providers partway through. After a switch, the new provider gets the conversation without the earlier reasoning.

A server is known by the address you reach it at. Moving between a gateway and the provider behind it therefore
drops the earlier reasoning as well, and so does moving a local server to another port.

Claude can refuse its own earlier reasoning if you edit the history before it. If you must edit, drop the
reasoning with `request.messages.droppingReasoning()`.

Messages are `Codable`, so you can store them. Along with a reply's reasoning, they keep the address of the server it
came from: its host name, port and path, as in `gateway.example.com/anthropic`. Keep that in mind before you share a
stored history, above all if your gateway puts a key or an account in its path. Blocks written by a newer version of the library are kept as ``LLM/LLM/Block/unrecognized(_:)`` and
stored again unchanged, but they aren't sent.

### Using tools

When a reply's ``LLM/LLM/Response/toolCalls`` isn't empty, run the tools and answer all of them in one turn:

```swift
var request = LLM.Request(model: "google/gemini-4-argon", user: "Weather in Paris?", tools: [weather])
var response = try await llm.send(request)

while response.stopReason == .toolUse {
    request.messages.append(response.message)
    request.messages.append(.toolResults(response.toolCalls.map { call in
        LLM.ToolResult(id: call.id, content: [.text(run(call))])
    }))
    response = try await llm.send(request)
}
```

Check for ``LLM/LLM/StopReason/maxTokens`` as well. A reply that ran out of tokens can end partway through a call,
whose arguments are then incomplete.

### Images and documents

Put them in a user's turn, or in a tool result:

```swift
let message = LLM.Message.user([
    .text("What is this?"),
    .image(data: png, mediaType: "image/png"),
    .document(data: pdf, mediaType: "application/pdf", title: "manual.pdf"),
])
```

Images are sent at full size. Resize large ones once, before you add them, so that the history never changes.

### Audio

Put a recording in a user's turn. WAV and MP3 work with every provider that takes audio:

```swift
let heard = try await llm.send(.init(model: "gpt-6.3-astra", messages: [
    .user([.audio(data: recording, format: .wav), .text("What is being asked here?")]),
]))
```

For a spoken reply, name a voice and a format:

```swift
let llm = LLM(provider: .openAI(apiKey: "sk-..."))
var request = LLM.Request(model: "gpt-audio-1.5", user: "Good morning!")
request.audio = .init(voice: "alloy", format: .wav)

let reply = try await llm.send(request)
play(reply.audio?.data)
print(reply.text ?? "")  // what was said
request.messages.append(reply.message)
```

The reply's message holds the words rather than the sound, so any model can continue the conversation.

To start playing before the reply is finished, ask for ``LLM/LLM/AudioFormat/pcm16`` and read the
``LLM/LLM/Event/audio(_:)`` events. These are bare samples without a header, which you schedule yourself, for example
with `AVAudioPlayerNode`. Other formats arrive whole, so they have to be finished within the timeout.

| Provider | Takes recordings | Speaks |
|---|---|---|
| `.openAI` | Audio models such as `gpt-audio-1.5`, and some others such as `gpt-6.3-astra` | Audio models |
| `.openRouter` | Models that list audio, but not in tool results | Audio models, as `pcm16` only |
| `.mistral` | Yes | |
| `.anthropic` | | |

OpenAI's audio models refuse a conversation that has audio in neither direction.

### Providers and formats

| Provider | API format |
|---|---|
| `.anthropic` | Messages |
| `.openAI` | Responses, or Chat Completions for audio models and spoken replies |
| `.openRouter`, `.mistral` | Chat Completions |
| `.lmStudio`, `.localhost`, `.other` | Chat Completions |

If your local server or gateway offers another format, choose it with ``LLM/LLM/Request/wire``:

```swift
let local = LLM(provider: .localhost(port: 8080))
let response = try await local.send(.init(model: "qwen4-35b-a3b", user: "Hello!", wire: .responses))
```

Use `.openRouter(apiKey:)` rather than `.other` for OpenRouter. With `.other`, Claude's prompts aren't cached and
the rate limiter throttles you to its starting guess.

### When something goes wrong

Every failure is an ``LLM/LLM/APIError``, except cancellation, which is a `CancellationError`:

```swift
do {
    response = try await llm.send(request)
} catch let error as LLM.APIError where error.isRetryable {
    try await Task.sleep(for: error.retryAfter ?? .seconds(5))
    response = try await llm.send(request)
}
```

A redirect is followed only within the same host and port, or from http to https on the same host. Any other is an error that names the address it pointed
to, because the request holds your key and messages. If the provider has moved, change the base URL.

The library never retries by itself. A model that declines to answer isn't an error: the reply's
``LLM/LLM/Response/stopReason`` is ``LLM/LLM/StopReason/refusal``, and its text may be missing.

## Topics

### Requests

- ``LLM/LLM/Request``
- ``LLM/LLM/Message``
- ``LLM/LLM/Block``
- ``LLM/LLM/ToolResult``
- ``LLM/LLM/Effort``
- ``LLM/LLM/AudioOutput``
- ``LLM/LLM/AudioFormat``
- ``LLM/LLM/Wire``
- ``LLM/LLM/Opaque``

### Models

- ``LLM/LLM/models()``
- ``LLM/LLM/modelInfo(for:)``
- ``LLM/LLM/ModelInfo``
- ``LLM/LLM/ModelFacts``

### Replies

- ``LLM/LLM/Response``
- ``LLM/LLM/Event``
- ``LLM/LLM/AudioClip``
- ``LLM/LLM/Usage``
- ``LLM/LLM/StopReason``
- ``LLM/LLM/Phase``
- ``LLM/LLM/APIError``
