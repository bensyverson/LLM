# Getting Started

Set up a provider and make your first chat request.

## Overview

LLM requires a provider to know which API to talk to. Each provider case carries
the credentials needed to authenticate.

### Create an LLM instance

```swift
import LLM

// OpenAI
let openai = LLM(provider: .openAI(apiKey: "sk-..."))

// Anthropic
let anthropic = LLM(provider: .anthropic(apiKey: "sk-ant-..."))

// Gemini and many others, via OpenRouter
let openRouter = LLM(provider: .openRouter(apiKey: "sk-or-..."))

// Local model via LM Studio
let local = LLM(provider: .lmStudio)
```

A request fails if no data arrives for 120 seconds. Pass `timeout:` to change that,
for example when a local model needs longer to start replying:

```swift
let patient = LLM(provider: .lmStudio, timeout: 600)
```

### Send a request

Name a model and ask:

```swift
let reply = try await anthropic.send(.init(model: "claude-opus-5-5", user: "What is the capital of France?"))
print(reply.text ?? "")
```

This works the same way with every provider. See <doc:SendingRequests> for streaming, tools, images and
conversations. The rest of this page covers the original API, which picks models by tier.
<doc:MigratingFromTiers> shows how to move from one to the other.

### One-shot chat

For a simple prompt/response without maintaining conversation history, use
``LLM/LLM/ChatConfiguration``:

```swift
let config = LLM.ChatConfiguration(
    systemPrompt: "You are a helpful assistant.",
    user: "What is the capital of France?",
    modelType: .fast,
    inference: .direct
)

let response: String = try await openai.chat(configuration: config)
print(response) // "The capital of France is Paris."
```

### Conversations

For multi-turn conversations, use the ``LLM/LLM/Conversation`` API:

```swift
// Start a conversation
var result = try await openai.startConversation(
    systemPrompt: "You are a helpful assistant.",
    userMessage: "Hello!"
)
print(result.text ?? "")

// Continue the conversation
result = try await openai.continueConversation(
    result.conversation,
    userMessage: "What's the weather like?"
)
print(result.text ?? "")
```

The ``LLM/LLM/ConversationResponse`` carries the updated conversation history, so you
can keep calling ``LLM/LLM/continueConversation(_:userMessage:)`` to add turns.

### Sending images

Add images and other media to conversations using ``LLM/LLM/OpenAICompatibleAPI/ContentPart``:

```swift
let imageData = try Data(contentsOf: imageURL)

let result = try await openai.startConversation(
    systemPrompt: "You are a helpful assistant.",
    userMessage: [
        .text("Describe this image."),
        .image(data: imageData, mediaType: "image/jpeg"),
    ]
)
print(result.text ?? "")
```

See <doc:MultimodalContent> for the full guide on multimodal support.

### Choosing a model

LLM uses ``LLM/LLM/ModelType`` (`.fast`, `.standard` or `.flagship`) and ``LLM/LLM/InferenceType``
(`.direct` or `.reasoning`) to select a model for each provider, which lets you write
provider-agnostic code. The models behind the tiers are frozen: one changes only when its
model is about to be retired.

To use a newer model, name it exactly:

```swift
var configuration = LLM.ConversationConfiguration(inference: .reasoning)
configuration.model = "claude-opus-5-5"
```

Parameters that newer models reject, such as `temperature`, are left out of the request.

With `.reasoning`, GPT-5 and later OpenAI models use high effort and no output limit unless you set
`reasoningEffort` or `maxTokens`.

OpenAI requests that carry tools and name GPT-5 or later go to OpenAI's Responses API, because those
models refuse tools on Chat Completions when they reason. You use the same methods and get the same
``LLM/LLM/ConversationResponse``, with these differences:

- `frequencyPenalty` isn't sent.
- The names on messages aren't sent either, and a warning on the reply says so.
- A `maxTokens` below 16 becomes 16, the least that API accepts.
- PDFs reach the model instead of a placeholder.
- A stream that breaks off early throws.
