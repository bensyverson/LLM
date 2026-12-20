# Making Decisions

Get a probability, a category or a score from a model, instead of a reply you have to interpret.

## Overview

Decision models don't write text. You give one something to judge, called the state, and questions with a fixed set of
answers. ``LLM/LLM/decide(_:)`` sends them all in one request:

```swift
import LLM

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
    ]
))

let team = try decision.choice("team").key                  // "billing"
let isUrgent = try decision.probability("urgent") >= 0.8    // true
let anger = try decision.score("anger").value               // 1.2, a little above "Annoyed"
```

### Kinds of questions

| Question | Answer |
|---|---|
| ``LLM/LLM/Question/predicate(_:_:whenTrue:whenFalse:)`` | How likely a yes is, from 0 to 1 |
| ``LLM/LLM/Question/choice(_:_:options:)`` | The likeliest option, and how likely each one is |
| ``LLM/LLM/Question/score(_:_:levels:)`` | A position on your scale, where the first level is 0 |

The first argument is your own name for the question, which you read its answer by. Each question needs a different one.

If a yes or a no could be misread, describe both with `whenTrue` and `whenFalse`. OpenRouter refuses one without the
other.

### Thresholds

Choose thresholds by trying real examples, and choose them again when you change models or providers. The same question
gets quite different numbers from different models, and servers work out `confidence` in different ways.

On a close call, the order of a choice's options can change the answer. The library sends them in the order you give, so
keep it the same, and look at ``LLM/LLM/Answer/Choice/probabilities`` rather than only the winner.

### What to judge

The state can be text, or data as a ``JSONValue``:

```swift
let state = JSONValue.object(["subject": .string(subject), "plan": .string("growth")])
```

The members of an object are sent sorted by name. If their order matters, send text.

OpenAI takes text, an object, or an array of objects. Anything else is an ``LLM/LLM/APIError`` before it is sent.

### Providers

| Provider | API |
|---|---|
| `.openRouter` | System One. [Decision models](https://openrouter.ai/api/v1/models?output_modalities=decisions) are missing from ``LLM/LLM/models()`` |
| `.openAI` | Decisions, with `gpt-6-luna` |
| `.lmStudio`, `.localhost`, `.other` | System One, if the server has it |
| `.mistral` | None so far. The request is tried as System One, so you get Mistral's own error |
| `.anthropic` | None: an ``LLM/LLM/APIError`` of kind `unsupported`, before anything is sent |

### When something goes wrong

A failed request is an ``LLM/LLM/APIError``, as in <doc:SendingRequests>. Models have limits of their own, such as taking
only yes-or-no questions, and the error's message says so.

A model can also decline a single question. The other answers still count, so this isn't a failed request. Reading the
declined one throws an ``LLM/LLM/AnswerError``, so that it can't pass for a no. So does reading an answer as the wrong
kind, one that isn't there, or one the library can't read: a kind it doesn't know, or a probability outside 0 to 1 (kept as ``LLM/LLM/Answer/Value/unknown(_:)``). A reply is an error only if none of its answers can be read.

## Topics

### Asking

- ``LLM/LLM/decide(_:)``
- ``LLM/LLM/DecisionRequest``
- ``LLM/LLM/Question``

### Answers

- ``LLM/LLM/DecisionResponse``
- ``LLM/LLM/Answer``
- ``LLM/LLM/AnswerError``
