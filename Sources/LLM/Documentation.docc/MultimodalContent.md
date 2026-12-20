# Multimodal Content

Send images and PDFs alongside text.

## Overview

A message is an array of ``LLM/LLM/Block`` values, which can be text, images, documents or recordings. The library
writes each one in the provider's own format. For recordings and spoken replies, see <doc:SendingRequests>.

### Send an image

```swift
let response = try await llm.send(.init(model: "claude-opus-5-5", messages: [
    .user([
        .text("What's in this image?"),
        .image(data: imageData, mediaType: "image/jpeg"),
    ]),
]))
```

Images are sent at full size. Resize large ones once, before you add them, so that the history never changes.

### Send a PDF

```swift
let message = LLM.Message.user([
    .text("Summarize this report."),
    .document(data: pdfData, mediaType: "application/pdf", title: "Q4 Report.pdf"),
])
```

### Find out what a model takes

The library leaves nothing out and replaces nothing. If a model can't take what you send, expect an
``LLM/LLM/APIError``, except that OpenRouter and Mistral read PDFs for models that can't. To know beforehand, ask:

```swift
let info = try await llm.modelInfo(for: "mistral-5-flash")
info.facts.imageInput  // true, false, or nil if the provider doesn't say
```

<doc:SendingRequests> lists what each provider says about its models.

## Topics

### Content

- ``LLM/LLM/Block``
- ``LLM/LLM/Message``
- ``LLM/LLM/ModelFacts``
