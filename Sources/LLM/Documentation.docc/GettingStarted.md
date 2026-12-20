# Getting Started

Set up a provider and send your first request.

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

This works the same way with every provider. There is no default model: ``LLM/LLM/models()`` lists what a provider
offers.

### Continue the conversation

Keep the request, append the reply and your next message, and send it again:

```swift
var request = LLM.Request(model: "claude-opus-5-5", system: "Be brief.", user: "Name a river.")
let first = try await anthropic.send(request)

request.messages += [first.message, .user("Where does it end?")]
let second = try await anthropic.send(request)
```

### Where to go next

- <doc:SendingRequests> covers everything a request can hold, and what comes back.
- <doc:StreamingGuide> shows a reply as it arrives.
- <doc:ToolsGuide> lets the model call your code.
- <doc:MultimodalContent> adds images and PDFs.
- <doc:MakingDecisions> answers typed questions with probabilities.
- <doc:MigratingFromTiers> is for code that uses the original API, which picks models by tier.
