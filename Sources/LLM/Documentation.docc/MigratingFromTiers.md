# Moving to the New API

Replace model tiers, conversations and stream events with requests that name an exact model.

## Overview

The original API still works, and you can move one call at a time. Both use the same ``LLM/LLM`` instance.

The compiler warns where you call one of the original methods in the table below, build a body with `request(for:)`, look
up a tier's model with `model(type:inference:)`, or use `oneShot` or `chatCompletion(with:)` underneath them. The types themselves, such as ``LLM/LLM/Conversation``, don't give
warnings, so you can still decode what you have stored and convert it. Setting a `modelType` gives none either.

Moving gets you:

- Any model, by name, with nothing you set dropped or adjusted behind your back.
- Reasoning that carries over from one turn to the next.
- The provider's own explanation when something fails.
- Why a reply ended, so you can tell a finished one from one that was cut off.

| Original | New |
|---|---|
| ``LLM/LLM/ModelType``, ``LLM/LLM/InferenceType`` | An exact model, and ``LLM/LLM/Effort`` |
| ``LLM/LLM/ChatConfiguration``, ``LLM/LLM/ConversationConfiguration`` | ``LLM/LLM/Request`` |
| ``LLM/LLM/Conversation`` | An array of ``LLM/LLM/Message`` that you keep |
| `chat`, `startConversation`, `continueConversation` | ``LLM/LLM/send(_:)`` |
| `streamChat`, `streamConversation`, `streamContinueConversation` | ``LLM/LLM/stream(_:)`` |
| ``LLM/LLM/ConversationResponse`` | ``LLM/LLM/Response`` |
| ``LLM/LLM/StreamEvent`` | ``LLM/LLM/Event`` |
| ``LLM/LLM/OpenAICompatibleAPI/ContentPart`` | ``LLM/LLM/Block`` |
| ``LLM/LLM/OpenAICompatibleAPI/OpenAIError``, ``LLM/LLM/LLMError`` | ``LLM/LLM/APIError`` |

Tool definitions, tool calls, providers and rate limiters are the same types in both. Embeddings haven't changed.

### Choose a model

There is no default, so name the model you want. These are the ones the tiers stand for:

| Tier | `.openAI` | `.anthropic` | `.mistral` |
|---|---|---|---|
| `.fast` | `gpt-5.4-nano` | `claude-haiku-4-5` | `mistral-small-2603` |
| `.standard` | `gpt-5.4-mini` | `claude-sonnet-4-6` | `mistral-medium-2604` |
| `.flagship` | `gpt-5.5` | `claude-opus-4-7` | `mistral-large-4` |

You don't need to keep them. This is a good time to pick a current model.

In place of `.reasoning`, set an ``LLM/LLM/Request/effort``. The original API used high effort for current models. Without
an effort, the provider decides, and many current models then think anyway.

### Ask one thing

```swift
// Before
let config = LLM.ChatConfiguration(
    systemPrompt: "Be brief.", user: "Capital of France?", modelType: .flagship, inference: .reasoning
)
let answer: String = try await llm.chat(configuration: config)

// After
let response = try await llm.send(.init(
    model: "claude-opus-5-5", system: "Be brief.", user: "Capital of France?", effort: .high
))
let answer = response.text ?? ""
```

### Continue a conversation

Keep the request, and append to its messages:

```swift
// Before
var result = try await llm.startConversation(systemPrompt: "Be brief.", userMessage: "Name a river.")
result = try await llm.continueConversation(result.conversation, userMessage: "Where does it end?")

// After
var request = LLM.Request(model: "claude-opus-5-5", system: "Be brief.", user: "Name a river.")
let first = try await llm.send(request)
request.messages += [first.message, .user("Where does it end?")]
let second = try await llm.send(request)
```

Append ``LLM/LLM/Response/message`` as it is. It holds the model's reasoning as well as its text.

### Stream

You no longer need `await` to create the stream. There is one more event, for spoken replies:

```swift
for try await event in llm.stream(request) {
    switch event {
    case let .text(delta, _): show(delta)                    // was .textDelta
    case let .reasoning(delta): showThinking(delta)          // was .thinkingDelta
    case let .toolCall(delta): prepare(delta)                // was .toolCallDelta
    case .audio: break
    case let .completed(response): finish(response)
    }
}
```

### Return tool results

Answer all of a turn's calls in one message:

```swift
// Before
for call in result.toolCalls {
    conversation = conversation.addingToolResultMessage(toolCallId: call.id, content: run(call))
}

// After
request.messages += [response.message, .toolResults(response.toolCalls.map { call in
    LLM.ToolResult(id: call.id, content: [.text(run(call))])
})]
```

### Bring stored conversations along

Decode them as before, name the model to go on with, then convert them:

```swift
var old = try JSONDecoder().decode(LLM.Conversation.self, from: data)
old.configuration.model = "claude-opus-5-5"
let request = LLM.Request(conversation: old, provider: await llm.provider)
```

Set the model before converting, not after. Settings are carried over in the form that model takes, and another
may refuse them.

Store ``LLM/LLM/Request`` or its messages from then on. The original format leaves out PDFs and the model's reasoning,
so those can't be recovered from a conversation that has been stored.

### Handle errors

Every failure is an ``LLM/LLM/APIError``, apart from cancellation, which is a `CancellationError`:

```swift
// Before
catch LLM.OpenAICompatibleAPI.OpenAIError.badResponseCode(429) { … }

// After
catch let error as LLM.APIError where error.kind == .rateLimited { … }
```

A model that declines to answer no longer throws. Check for ``LLM/LLM/StopReason/refusal``.

### What works differently

- **Settings are sent as you give them.** The original API leaves out a temperature the model would refuse. Now you get
  an error that says so.
- **Claude replies can be longer.** Without a limit, current models may write up to 64,000 tokens or more. Set
  ``LLM/LLM/Request/maxOutputTokens`` to cap them.
- **Images aren't resized or described for you.** Resize large ones once, before you add them.
- **Token counts separate cached input.** For the size of the prompt, use ``LLM/LLM/Usage/totalInputTokens``.
- **OpenAI requests use the Responses API**, which has no stop sequences. A stored GPT-4 conversation that
  uses them is converted to a request that stays on Chat Completions.
- **Batches** take their bodies from ``LLM/LLM/body(for:provider:)``, in place of `request(for:)`.

### Until you move

The original API adjusts some requests on the way out:

- Parameters that newer models reject, such as `temperature`, are left out. So is `frequencyPenalty` when an
  OpenAI model reasons, as all do by default since GPT-5.5.
- With `.reasoning`, GPT-5 and later OpenAI models use high effort and no output limit unless you set
  `reasoningEffort` or `maxTokens`.
- PDFs reach Anthropic only. Elsewhere, a text placeholder replaces them.
- Images are resized, or described in text. See <doc:ImageHandling>.

OpenAI requests that carry tools and name GPT-5 or later go to the Responses API, because those models refuse tools on
Chat Completions when they reason. You get the same ``LLM/LLM/ConversationResponse``, with these differences:

- `frequencyPenalty` isn't sent.
- The names on messages aren't sent either, and a warning on the reply says so.
- A `maxTokens` below 16 becomes 16, the least that API accepts.
- PDFs reach the model instead of a placeholder.
- A stream that breaks off early throws.

Elsewhere, a stream that ends without saying that the reply is finished completes with a note in
``LLM/LLM/ConversationResponse/warnings``, and so does one with a part the library doesn't recognize. An error that the
provider reports partway through is thrown as
``LLM/LLM/OpenAICompatibleAPI/OpenAIError/providerError(code:message:)``.

## Topics

### Converting

- ``LLM/LLM/Request/init(conversation:provider:)``
