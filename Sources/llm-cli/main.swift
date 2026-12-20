import Foundation
import LLM

let help = """
Sends one message to a model and prints the reply.

Usage: llm-cli --model <name> --message <text> [options]
  e.g. llm-cli --model claude-haiku-4-5 --message "Hello"

Options:
  --provider <name>    anthropic, openai, mistral, openrouter or local (default: anthropic)
  --model <name>       The exact model (required)
  --message <text>     What to ask (required)
  --system <path>      A file with the system prompt
  --effort <level>     How hard to think: none, low, medium, high, or another level the model takes
  --max-tokens <n>     The most tokens to write, reasoning included
  --temperature <n>    How varied the reply should be. Many current models refuse it
  --no-cache           Don't ask for prompt caching
  --cache-ttl <ttl>    How long to cache the prompt: 5m or 1h. Claude only
  --raw-request        Print the request's JSON body first, without the settings for streaming
  --json               Print the whole reply as JSON, and nothing else
  --help               Print this

The key comes from ANTHROPIC_API_KEY, OPENAI_API_KEY, MISTRAL_API_KEY or OPENROUTER_API_KEY.
"""

/// What the exit status says about a failure.
enum ExitCode: Int32 {
    case usage = 2
    case requestFailed = 4
    case environment = 5
}

/// Writes to standard error. C's `stderr` is a mutable global, which Swift 6 refuses on Linux.
func printError(_ text: String) {
    FileHandle.standardError.write(Data((text + "\n").utf8))
}

func fail(_ message: String, _ code: ExitCode) -> Never {
    printError("Error: \(message)")
    exit(code.rawValue)
}

// MARK: - Arguments

let valueOptions: Set = [
    "provider", "model", "message", "system", "effort", "max-tokens", "temperature", "cache-ttl",
]
let switches: Set = ["no-cache", "raw-request", "json", "help"]
let options = Set(valueOptions.union(switches).map { "--" + $0 })
/// Options this tool had when it picked models by tier, and what to use now.
let retired = [
    "tier": "Name a model with --model",
    "thinking": "Use --effort high",
    "max-reasoning-tokens": "Use --effort, or --max-tokens to cap reasoning and reply together",
    "raw-response": "Use --json",
]

var values: [String: String] = [:]
var flags: Set<String> = []
var remaining = CommandLine.arguments.dropFirst()

while let argument = remaining.popFirst() {
    let name = argument.hasPrefix("--") ? String(argument.dropFirst(2)) : ""
    if switches.contains(name) {
        flags.insert(name)
    } else if valueOptions.contains(name) {
        // An option in a value's place means that the value was forgotten.
        guard let value = remaining.popFirst(), !options.contains(value) else { fail("\(argument) needs a value.", .usage) }
        guard values.updateValue(value, forKey: name) == nil else { fail("\(argument) was given twice.", .usage) }
    } else if let replacement = retired[name] {
        fail("\(argument) is gone. \(replacement).", .usage)
    } else {
        fail("Unknown argument '\(argument)'. Run llm-cli --help for the options.", .usage)
    }
}

if flags.contains("help") || CommandLine.arguments.count == 1 {
    print(help)
    exit(0)
}

@MainActor
func number<Number: LosslessStringConvertible>(_ name: String) -> Number? {
    guard let text = values[name] else { return nil }
    guard let number = Number(text) else {
        fail("--\(name) takes a \(Number.self == Int.self ? "whole number" : "number"), not '\(text)'.", .usage)
    }
    return number
}

guard let message = values["message"] else { fail("--message is required. Run llm-cli --help for an example.", .usage) }
guard let model = values["model"] else { fail("--model is required, such as --model claude-haiku-4-5.", .usage) }

// MARK: - Request

func key(_ variable: String) -> String {
    guard let key = ProcessInfo.processInfo.environment[variable] else { fail("\(variable) isn't set.", .environment) }
    return key
}

let provider: LLM.Provider = switch values["provider"] ?? "anthropic" {
case "anthropic": .anthropic(apiKey: key("ANTHROPIC_API_KEY"))
case "openai": .openAI(apiKey: key("OPENAI_API_KEY"))
case "mistral": .mistral(apiKey: key("MISTRAL_API_KEY"))
case "openrouter": .openRouter(apiKey: key("OPENROUTER_API_KEY"))
case "local": .lmStudio
case let other: fail("Unknown provider '\(other)'. Use anthropic, openai, mistral, openrouter or local.", .usage)
}

let cacheTTL: LLM.OpenAICompatibleAPI.CacheControl.TTL? = switch values["cache-ttl"] {
case nil: nil
case "5m": .fiveMinutes
case "1h": .oneHour
case let other?: fail("Unknown cache TTL '\(other)'. Use 5m or 1h.", .usage)
}

var request = LLM.Request(model: LLM.OpenAICompatibleAPI.ModelName(rawValue: model), user: message)
if let path = values["system"] {
    do {
        request.system = try String(contentsOfFile: path, encoding: .utf8).trimmingCharacters(in: .whitespacesAndNewlines)
    } catch {
        fail("Couldn't read the system prompt at '\(path)'. \(error.localizedDescription)", .environment)
    }
}

request.effort = values["effort"].map(LLM.Effort.init(rawValue:))
request.maxOutputTokens = number("max-tokens")
request.temperature = number("temperature")
request.caching = flags.contains("no-cache") ? .off : .automatic(ttl: cacheTTL)

// MARK: - Reply

func printSection(_ title: String, _ body: String) {
    print("── \(title) ──\n\(body)\n")
}

do {
    if cacheTTL != nil {
        var uncached = request
        uncached.caching = .off
        if try LLM.body(for: request, provider: provider) == LLM.body(for: uncached, provider: provider) {
            fail("--cache-ttl has no effect here. It needs a Claude model, and caching left on.", .usage)
        }
    }

    if flags.contains("raw-request") {
        let body = try JSONDecoder().decode(JSONValue.self, from: LLM.body(for: request, provider: provider))
        // With --json, standard output holds the reply alone.
        flags.contains("json") ? try printError(prettyJSON(body)) : try printSection("Raw Request", prettyJSON(body))
    }

    let response = try await LLM(provider: provider).send(request)

    if flags.contains("json") {
        try print(prettyJSON(response))
        exit(0)
    }

    let usage = response.usage
    printSection("Usage", """
      Input tokens:        \(usage.totalInputTokens)
      Output tokens:       \(usage.outputTokens)
      Reasoning tokens:    \(usage.reasoningTokens)
      Cache write tokens:  \(usage.cacheWriteTokens)
      Cache read tokens:   \(usage.cacheReadTokens)
    """)
    if let reasoning = response.reasoning {
        printSection("Reasoning", reasoning)
    }
    print("── Response ──\n\(response.text ?? "<no text>")")
    if response.stopReason != .endTurn {
        printError("Stopped early: \(response.stopReason.rawValue)")
    }
    response.warnings.forEach { printError("Warning: \($0)") }
} catch {
    fail("\(error)", .requestFailed)
}

func prettyJSON(_ value: some Encodable) throws -> String {
    let encoder = JSONEncoder()
    encoder.outputFormatting = [.prettyPrinted, .sortedKeys, .withoutEscapingSlashes]
    return try String(decoding: encoder.encode(value), as: UTF8.self)
}
