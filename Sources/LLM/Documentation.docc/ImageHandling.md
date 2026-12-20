# Image Handling

What the original API does to images before it sends them.

## Overview

The original API resizes oversized images, and replaces them with text when a model doesn't support vision.

> Important: This applies only to the original API, which is deprecated. ``LLM/LLM/send(_:)`` and
> ``LLM/LLM/stream(_:)`` send images as they are. See <doc:MultimodalContent>.

### Automatic resizing

When sending images to a model, LLM checks the model's
``LLM/LLM/OpenAICompatibleAPI/ModelName/maxImageLongEdge`` and resizes any image that
exceeds the limit. On Apple platforms, a CoreGraphics-based resizer is used by default.

Resized images are cached (up to 50 entries) to avoid redundant work when the same
image appears in multiple conversation turns.

You can provide a custom resizer:

```swift
await llm.setImageResizer { data, mediaType, targetSize in
    // Your custom resize logic
    return resizedData
}
```

### Non-vision model fallback

When a conversation contains images but the target model doesn't support vision
(e.g. GPT-3.5), LLM automatically strips the images and replaces them with XML stubs:

```xml
<image number="1" name="photo.jpg" alt="A sunset over the ocean"/>
<document number="1" title="report.pdf"/>
```

Images are numbered sequentially across the entire conversation. The response includes
a warning in ``LLM/LLM/ConversationResponse/warnings``:

```swift
let result = try await llm.chat(conversation: conversation)
for warning in result.warnings {
    print("Warning: \(warning)")
}
```

### Image descriptions

Call ``LLM/LLM/setImageDescriber(_:)`` to automatically generate text descriptions for images
that don't already have one. This is called during media stripping for non-vision models:

```swift
await llm.setImageDescriber { imageData, mediaType in
    // Call a vision model to describe the image
    return "A photo of a sunset"
}
```

Images with an existing `description` parameter skip the describer.

## Topics

### Properties

- ``LLM/LLM/setImageResizer(_:)``
- ``LLM/LLM/setImageDescriber(_:)``
- ``LLM/LLM/imageResizer``
- ``LLM/LLM/imageDescriber``

### Related

- ``LLM/LLM/ConversationResponse/warnings``
