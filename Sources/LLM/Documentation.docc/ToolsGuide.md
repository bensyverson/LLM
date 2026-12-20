# Tools

Define tools that the model can call, and handle tool results.

## Overview

Tools work the same way with every provider. You define them with JSON Schema parameters, the
model asks for calls, and your code runs them and returns the results.

### Define a tool

```swift
let weatherTool = LLM.OpenAICompatibleAPI.ToolDefinition(
    function: LLM.OpenAICompatibleAPI.FunctionDefinition(
        name: "get_weather",
        description: "Get the current weather for a city.",
        parameters: .object(
            properties: [
                "city": .string(description: "The city name"),
                "unit": .string(description: "Temperature unit", enum: ["celsius", "fahrenheit"]),
            ],
            required: ["city"]
        )
    )
)
```

### Offer it to the model

```swift
var request = LLM.Request(model: "claude-opus-5-5", user: "What's the weather in Tokyo?", tools: [weatherTool])
var response = try await llm.send(request)
```

### Run the calls and return the results

While the model wants tools run, append its message, then answer every call in one message:

```swift
while response.stopReason == .toolUse {
    request.messages.append(response.message)
    request.messages.append(.toolResults(response.toolCalls.map { call in
        // `arguments` is a JSON string.
        let output = executeMyTool(name: call.function.name, args: call.function.arguments)
        return LLM.ToolResult(id: call.id, content: [.text(output)])
    }))
    response = try await llm.send(request)
}
```

Append the message as it is. It carries the reasoning behind the calls, which some models need to go on.

If a tool fails, set ``LLM/LLM/ToolResult/isError``, and say what went wrong in the content as well. Only Anthropic has a
field for it.

### Tool choice

``LLM/LLM/Request/toolChoice`` controls how the model uses tools:

- `.auto`: the model decides. Most providers do this unasked.
- `.required`: the model must call at least one tool.
- `.tool(name:)`: the model must call this tool.
- `LLM.OpenAICompatibleAPI.ToolChoice.none`: the model mustn't call any. Write it in full, because a bare `.none` means
  `nil`, so nothing would be sent.

Some models, such as Claude Opus 5.5, refuse to be made to call a tool, whether with `.required` or `.tool(name:)`. You
get an ``LLM/LLM/APIError`` that says so.

### Images in tool results

A tool can return images, for models that take them there:

```swift
LLM.ToolResult(id: call.id, content: [
    .text("Here is the screenshot"),
    .image(data: screenshotData, mediaType: "image/png"),
])
```

## Topics

### Tools

- ``LLM/LLM/OpenAICompatibleAPI/ToolDefinition``
- ``LLM/LLM/OpenAICompatibleAPI/ToolCall``
- ``LLM/LLM/OpenAICompatibleAPI/ToolChoice``
- ``LLM/LLM/ToolResult``
