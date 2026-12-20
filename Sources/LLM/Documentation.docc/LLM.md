# ``LLM``

A unified Swift async interface for various LLM providers.

## Overview

LLM wraps multiple language model APIs behind a single async/await interface. It handles
provider-specific wire formats, rate limiting, streaming, tool calling, and conversation
management so you can focus on building your application.

### Supported Providers

- **OpenAI** - GPT
- **Anthropic** - Claude
- **OpenRouter** - Gemini and many others
- **Mistral**
- **LM Studio** and **localhost** — Local models
- **Any OpenAI-compatible API** — Ollama, vLLM, Azure OpenAI, etc

### Key Features

- **Adaptive rate limiting** that reads limits from response headers and adjusts automatically
- **Streaming** with incremental text, thinking, and tool call deltas
- **Tool calling** with a unified interface across OpenAI and Anthropic formats
- **Conversations** that keep the model's reasoning from one turn to the next
- **Multimodal** support for images and PDFs, written in each provider's own format
- **Decisions** that answer typed questions with probabilities, categories and scores
- **Audio** clips in and out, with spoken replies that can play as they arrive

## Topics

### Essentials

- <doc:GettingStarted>
- <doc:SendingRequests>
- ``LLM/LLM``
- ``LLM/LLM/Provider``
- ``LLM/LLM/send(_:)``
- ``LLM/LLM/stream(_:)``
- ``LLM/LLM/models()``
- ``LLM/LLM/modelInfo(for:)``

### Decisions

- <doc:MakingDecisions>
- ``LLM/LLM/decide(_:)``

### Streaming

- <doc:StreamingGuide>
- ``LLM/LLM/Event``
- ``LLM/LLM/ToolCallDelta``

### Tools

- <doc:ToolsGuide>
- ``LLM/LLM/OpenAICompatibleAPI/ToolDefinition``
- ``LLM/LLM/OpenAICompatibleAPI/ToolCall``
- ``LLM/LLM/OpenAICompatibleAPI/JSONSchema``
- ``LLM/LLM/OpenAICompatibleAPI/ToolChoice``

### Multimodal

- <doc:MultimodalContent>
- ``LLM/LLM/Block``

### Rate Limiting

- <doc:RateLimiting>
- ``LLM/LLM/RateLimiter``
- ``LLM/LLM/RateLimitInfo``

### Models

- ``LLM/LLM/OpenAICompatibleAPI/ModelName``

### The Original API

- <doc:MigratingFromTiers>
- <doc:ImageHandling>
- ``LLM/LLM/ChatConfiguration``
- ``LLM/LLM/Conversation``
- ``LLM/LLM/ConversationConfiguration``
- ``LLM/LLM/ConversationResponse``
- ``LLM/LLM/StreamEvent``
- ``LLM/LLM/ModelType``
- ``LLM/LLM/InferenceType``
- ``LLM/LLM/OpenAICompatibleAPI/ContentPart``
