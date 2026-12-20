# LLM modernization plan

Drafted 2026-12-18 by a Fable planning agent, then checked against the code and corrected. **Status: Phases 0 to 7 are done and accepted, and it all builds and passes on Linux (2026-12-20). See section 16 for what is next.** Evidence is in [the findings](2026-12-18-modernization-findings.md). Path prefixes: `S/` = `Sources/LLM/`, `T/` = `Tests/LLMTests/`, `O/` = `Sources/Operator/` in the Operator repository.

## 1. Verdict on the hypothesis

Mostly right, with one change. Build the new API beside the old one, but do **not** rebuild the old API on top of it. Fix the old path in place, leave it standing, and send it through the new core in exactly one case: OpenAI requests with tools, which need `/v1/responses`.

What I read that decides this:

- **Operator switches exhaustively on two LLM enums.** `StreamEvent` at `O/Operative+Run.swift:578-587`, `Role` at `O/ConversationFormatter.swift:27-32` and `O/Message+ChatMessage.swift:10-15`. Adding a case to either breaks Operator's build, despite the "adding cases is fine" ruling. Neither is touched in this plan.
- **`ChatMessage`'s Codable is both the OpenAI wire format and the persistence format** (`S/OpenAI+ChatCompletion.swift:340-374`, sent as-is at `:220`). It is lossy: a PDF encodes as `"[Unsupported: PDF content]"` (`:405-408`) and image filename and description are dropped on decode (`:432`). It also splits a turn across `content`, `tool_calls` and `reasoning_content` (`:262-269`), so block order cannot be replayed.
- **Errors are `OpenAIError.badResponseCode(Int)`** (`S/OpenAI.swift:116-123`). Throwing something richer from existing methods would silently stop callers' `catch` clauses matching.
- **`Conversation.request(for:)` is public and Operator uses it for batch bodies** (`O/Operative+RequestBody.swift:21-35`). It must stay the body that is actually sent, which is why the old path keeps its own builder.
- **Operator adds its own inits to `ConversationConfiguration`** (`O/ConversationConfiguration+Convenience.swift:12-48`) and 20 global aliases (`O/TypeAliases.swift:14-81`). So no new inits go on old types. New names nest under `LLM` and may reuse an aliased name only for the identical type.

**Rejected alternative: evolve the existing types in place.** It is smaller, and it is the right tool for the fixes (Phase 1). It fails on the five facts above, and "no default model" cannot be retrofitted onto `init(modelType: = .fast)` (`S/LLM+Conversation.swift:110`).

## 2. Architecture

```
old API (frozen, fixed in place) ──► request(for:) ──► legacy transport
        └─ OpenAI + tools + modern model ─┐
new API: send / stream / decide ──► Request ──► wire coder ──► transport ──► Response
                                      ▲ ModelFacts: caller-supplied > built-in defaults
```

- **One neutral core**: `Request`, `Message`, `Block`, `Response`, `Event`, `APIError`, `ModelFacts`.
- **Three internal conversation coders** (Messages, Responses, Chat Completions) and two decision coders (System One, OpenAI decisions).
- **One internal transport seam** (URLSession on Apple, AsyncHTTPClient on Linux as today), so tests run request to response from fixtures. Today's tests have no network seam.
- **Reused unchanged**: `Provider`, `ModelName`, `ToolDefinition`, `JSONSchema`, `ToolChoice`, `ToolCall`, `JSONValue`, `RateLimiter`.
- **History is append-only and the library never edits it.** The new path does no in-flight image resizing or stripping; resizing becomes a helper the caller applies once.
- **Reasoning is replayed as opaque JSON**, in order, and only to the wire that produced it; otherwise it is dropped.

## 3. Public signatures

```swift
public extension LLM {
    func send(_ request: Request) async throws -> Response
    nonisolated func stream(_ request: Request) -> AsyncThrowingStream<Event, any Error>
    func decide(_ request: DecisionRequest) async throws -> DecisionResponse
    func modelInfo(for model: ModelName) async throws -> ModelInfo
    func models() async throws -> [ModelInfo]
    /// The exact bytes `send` would post (replaces request(for:) for batch use).
    static func body(for request: Request, provider: Provider) throws -> Data

    struct Request: Friendly {
        public var model: ModelName                  // required; no default
        public var system: String?
        public var messages: [Message]
        public var tools: [ToolDefinition]
        public var toolChoice: ToolChoice?
        public var parallelToolCalls: Bool?
        public var effort: Effort?                   // nil = send nothing
        public var reasoningDisplay: ReasoningDisplay // .summarized (default) | .omitted
        public var maxOutputTokens: Int?
        public var temperature: Double?
        public var topP: Double?
        public var stopSequences: [String]
        public var audio: AudioOutput?               // nil = text only
        public var caching: Caching                  // .automatic(ttl:) | .off
        public var wire: Wire?                       // nil = chosen for you
        public var facts: ModelFacts?                // caller overrides
        public var extraBody: [String: JSONValue]    // escape hatch
        public init(model: ModelName, system: String? = nil, messages: [Message], /* rest defaulted */)
        public init(model: ModelName, system: String? = nil, user: String, /* rest defaulted */)
    }

    struct Message: Friendly {
        public enum Role: String, Friendly { case user, assistant }
        public var role: Role
        public var content: [Block]
        public static func user(_ text: String) -> Message
        public static func user(_ content: [Block]) -> Message
        public static func toolResults(_ results: [ToolResult]) -> Message
    }

    enum Block: Friendly {                           // hand-written, type-tagged Codable
        case text(String, phase: Phase? = nil)
        case image(data: Data, mediaType: String)
        case document(data: Data, mediaType: String, title: String?)
        case audio(data: Data, format: AudioFormat)
        case toolCall(ToolCall)
        case toolResult(ToolResult)
        case reasoning(text: String, replay: Opaque?) // text may be empty; replay is sent back untouched
        case opaque(Opaque)                          // unknown provider block, kept
    }
    struct ToolResult: Friendly { public var id: String; public var content: [Block]; public var isError: Bool }
    struct Opaque: Friendly { public var wire: Wire; public var json: JSONValue }

    struct Response: Friendly {
        public var message: Message                  // append to history as-is
        public var stopReason: StopReason
        public var usage: Usage
        public var model: String
        public var requestID: String?
        public var audio: AudioClip?
        public var warnings: [String]
        public var text: String? { get }             // all text blocks joined
        public var finalAnswer: String? { get }      // the same, without commentary
        public var reasoning: String? { get }        // all readable reasoning joined
        public var toolCalls: [ToolCall] { get }
    }

    enum Event: Friendly { case text(String, phase: Phase? = nil), reasoning(String), toolCall(ToolCallDelta), completed(Response) }

    // Open strings, following ModelName's pattern, so a new rung needs no release.
    struct Effort: RawRepresentable, Friendly { /* .none .minimal .low .medium .high .xhigh .max */ }
    struct StopReason: RawRepresentable, Friendly { /* .endTurn .toolUse .maxTokens .stopSequence .refusal */ }
    enum Wire: String, Friendly { case messages, responses, chatCompletions }

    struct Usage: Friendly {
        public var inputTokens: Int                  // uncached
        public var outputTokens: Int
        public var cacheReadTokens: Int
        public var cacheWriteTokens: Int
        public var reasoningTokens: Int
        public var totalInputTokens: Int { get }
    }

    struct APIError: Error, Friendly {
        public enum Kind: String, Friendly {
            case rateLimited, overloaded, unauthorized, invalidRequest, contextLength,
                 unsupported, notFound, server, transport, malformedResponse, unknown
        }
        public var kind: Kind
        public var message: String                   // the provider's own sentence
        public var status: Int?                      // nil = raised locally or inside a 200
        public var providerCode: String?
        public var requestID: String?
        public var retryAfter: Duration?
        public var body: String?
        public var isRetryable: Bool { get }
    }

    struct ModelFacts: Friendly {                    // nil always means unknown, so try
        public var efforts: [Effort]?                // contains .none if thinking can be turned off
        public var imageInput, pdfInput, audioInput, audioOutput: Bool?
        public var tools, forcedToolChoice, sampling: Bool?
        public var contextWindow, maxOutputTokens: Int?
    }
    struct ModelInfo: Friendly { public var id: ModelName; public var displayName: String?; public var facts: ModelFacts; public var isDeprecated: Bool? }

    struct DecisionRequest: Friendly { public var model: ModelName; public var state: JSONValue; public var questions: [Question] }
    struct Question: Friendly {
        public var id: String
        public var kind: Kind
        public enum Kind: Friendly {
            case predicate(instructions: String, whenTrue: String?, whenFalse: String?)
            case choice(instructions: String, options: [Option])
            case score(instructions: String, levels: [String])
        }
    }
    struct DecisionResponse: Friendly {
        public var answers: [Answer]                 // question order
        public var model: String
        public var usage: Usage
        public func probability(_ id: String) throws -> Double
        public func choice(_ id: String) throws -> Answer.Choice
        public func score(_ id: String) throws -> Answer.Score
    }

    struct AudioFormat: RawRepresentable, Friendly { /* .wav .mp3 .pcm16 */ }
    struct AudioOutput: Friendly { public var voice: String; public var format: AudioFormat }
    struct AudioClip: Friendly { public var data: Data; public var format: AudioFormat; public var transcript: String? }
}
```

Three additive changes to existing types:

- `ModelName: ExpressibleByStringLiteral`.
- `ToolCallDelta: Friendly`.
- `Provider.openRouter(apiKey:)`, mirrored in `SimpleProvider`.

Tri-state is `Bool?`, the Swift idiom, in place of Goodall's `Support` enum.

## 4. Call sites

```swift
// OLD: keeps compiling
let config = LLM.ChatConfiguration(systemPrompt: "Be brief.", user: "Capital of France?",
                                   modelType: .flagship, inference: .reasoning)
let answer: String = try await llm.chat(configuration: config)

// NEW: one-shot
let r = try await llm.send(.init(model: "claude-opus-5-5", system: "Be brief.",
                                 user: "Capital of France?", effort: .high))
print(r.text ?? "")

// Streaming (no await needed to create the stream)
for try await event in llm.stream(request) {
    if case .text(let delta, _) = event { print(delta, terminator: "") }
}

// Tools across two turns; reasoning travels inside response.message untouched
var req = LLM.Request(model: "gpt-6.2-sol", user: "Weather in Paris?", tools: [weather], effort: .low)
let first = try await llm.send(req)
req.messages.append(first.message)
req.messages.append(.toolResults(first.toolCalls.map {
    .init(id: $0.id, content: [.text(run($0))], isError: false)
}))
let second = try await llm.send(req)

// Local server
let local = LLM(provider: .localhost(port: 8080))
let loaded = try await local.models()                       // qwen4-35b-a3b, imageInput: true
let seen = try await local.send(.init(model: "qwen4-35b-a3b",
    messages: [.user([.text("What is this?"), .image(data: png, mediaType: "image/png")])]))

// Decision
let d = try await LLM(provider: .openRouter(apiKey: key)).decide(.init(
    model: "typesafe/jev-1.14", state: .string(ticket), questions: [
        .choice("team", "Which team handles this?", options: [.init("billing", "Payments"), .init("technical", "Bugs")]),
        .predicate("urgent", "Does this need a reply today?"),
    ]))
let team = try d.choice("team").key
let urgent = try d.probability("urgent") >= 0.8

// Audio clip in and out
var a = LLM.Request(model: "gpt-audio-1.5",
    messages: [.user([.audio(data: wav, format: .wav), .text("Answer the recording.")])])
a.audio = .init(voice: "alloy", format: .wav)
let spoken = try await llm.send(a)                          // spoken.audio?.data, .transcript
```

### Reasoning: what callers can see

Two separate things travel in a `.reasoning` block: `text`, for people, and `replay`, the provider's signed or encrypted data, which goes back unchanged. Callers read `text` through `Event.reasoning` while streaming, `Response.reasoning`, or the blocks in order.

**Requirement (owner): thinking must stream, on OpenRouter and local servers included.** Each chunk becomes an `Event.reasoning` as it arrives and is never held until the answer starts.

| Source | Readable text | What the wire must do |
|---|---|---|
| Claude 5.5 | Summary, only on request (observed) | Send `thinking.display: "summarized"`; stream `thinking_delta` |
| OpenAI | Summary, only on request, and sometimes none even then (observed) | Send `reasoning.summary: "auto"`; stream summary deltas |
| OpenRouter | Varies by model (observed) | Stream `reasoning`; collect `reasoning_details` for replay |
| Local servers | Qwen sent its thinking as `reasoning_content` (observed) | Stream `reasoning_content` or `reasoning` |
| Mistral | Thinking parts in `content` (observed) | Stream them as reasoning |

`reasoningDisplay` defaults to `.summarized`, because otherwise Claude 5.5 and OpenAI return empty text with no hint why. It is sent only where a model takes it, never to the legacy models in section 7. Empty text is normal and is not an error.

## 5. How old and new relate

**Delegation.** Old methods keep their own builders and transport. The single reroute is `.openAI` with tools on a non-legacy model. That goes Conversation → `Request` → Responses coder → `Response`, then back to a `ConversationResponse` with a synthesized `rawResponse` in the `choices` shape. The streaming path already synthesizes `rawResponse` this way (`S/OpenAI+StreamingTypes.swift:257-353`). Errors on the old path are mapped back to `badResponseCode`.

- The rerouted body always states `strict: false`. Goodall observed OpenAI rewriting loose schemas when `strict` is omitted.
- The synthesized usage fills `prompt_tokens`, which Operator reads at `O/TokenUsage.swift:43`.

**Stored data.** No old Codable type gains a stored property, because synthesized decoding requires every non-optional key. A golden JSON fixture of today's `Conversation` and `ConversationResponse` pins this. `request(for:)` itself keeps producing Chat Completions, so a batch body for an OpenAI model with tools and reasoning still gets a 400; `LLM.body(for:provider:)` is the replacement. Public `Request.init(conversation:provider:)` upgrades stored conversations.

**Fixed in place for old callers.**

| # | Today | Fix |
|---|---|---|
| 1 | Mistral streaming returns no text on `.flagship` (2 of 2, observed). `Delta.content` is `String?` (`S/OpenAI+StreamingTypes.swift:56`) and undecodable chunks are skipped (`S/LLM+Streaming.swift:231-235`) | Decode string-or-array per chunk, route thinking parts to `.thinkingDelta`, decode fields independently, add a warning for unknown shapes |
| 2 | Mistral non-streaming loses thinking (observed) | Lift thinking parts into `reasoning_content` when decoding |
| 3 | OpenAI tools on `.flagship` with `.reasoning`, and on any GPT-6, return 400 (observed) | The Responses reroute |
| 4 | `isGPT5` matches only the `gpt-5` prefix (`S/OpenAI.swift:100-102`), so GPT-6 gets temperature, top_p and stop sent (400 observed) | Invert, **for the `.openAI` provider only**: sampling and stop are sent only to a frozen legacy list (gpt-3.5, gpt-4 families). Local, Mistral and other servers keep getting them, since they accept them |
| 5 | `supportsAdaptiveThinking` is three hardcoded IDs (`S/OpenAI.swift:105-107`), so every other Claude gets `budget_tokens` (400 observed on all 5.5) | Invert: budget only for frozen legacy IDs |
| 6 | Temperature is sent to Claude 5.5 (400 observed); only Opus 4.7 is exempt (`S/OpenAI.swift:110-112`) | Same inversion; silent drop matches existing precedent |
| 7 | An unknown content block fails the whole decode (`S/OpenAI+ChatCompletion.swift:501-506`; read, not run). `usage` and `object` are equally strict (`:450-452`, `:523`) | Tolerant decode |
| 8 | Non-streaming takes only the first text block (`S/LLM+API.swift:120`) | Join all text blocks |
| 9 | `timeout:` does nothing. `session` is never used (`S/LLM.swift:70-94`); requests use `URLSession.shared` (`S/OpenAI+API.swift:39`, `S/OpenAI+StreamingAPI.swift:43`) | Set `URLRequest.timeoutInterval` |
| 10 | Abandoning a stream does not cancel the request (`S/LLM+Streaming.swift:23-31`) | `onTermination` cancels the task |
| 11 | Mid-stream provider errors are swallowed (`S/LLM+Streaming.swift:274-278`) | Throw (open question 2) |

The existing budget tests use `.fast`, which is a legacy budget model (`T/ChatConfigurationTests.swift:290-320`), so fixes 4 to 6 should need no test edits (inferred; confirm when implementing).

**Not fixed for old callers.** Forced `tool_choice` on Opus and Sonnet 5.5 stays a 400. The caller asked for a contract, and downgrading it silently would change meaning.

**Deprecated in the last phase.** `ModelType`, `InferenceType` and `Provider.model(type:inference:)`, plus everything that mentions them: `ChatConfiguration`, `Conversation*`, `StreamEvent`, the `chat`, `start`, `continue` and `stream*` methods, and the hardcoded `ModelName` fact properties (`S/ModelName+ContextWindow.swift` and siblings). Tiers are frozen from Phase 0 by a doc comment and the existing pins in `T/ModelTests.swift:77-139`.

## 6. Wire selection

| Provider | Conversation | Decisions |
|---|---|---|
| `.anthropic` | Messages | `.unsupported` error |
| `.openAI` | Responses; Chat Completions when the request carries audio in or out | `POST v1/decisions` |
| `.openRouter` | Chat Completions, `reasoning` object, `reasoning_details` replayed | `POST v1/systemone` |
| `.mistral` | Chat Completions, content arrays | try System One, surface the answer |
| `.lmStudio`, `.localhost`, `.other` | Chat Completions; `Request.wire` selects Responses or Messages | System One |

- The owner's server serves all three conversation wires plus System One, and returns 404 for `/v1/decisions` (observed).
- The old API keeps Chat Completions for everything except the reroute.
- Responses requests send `store: false`, never `previous_response_id`, and `include: ["reasoning.encrypted_content"]`. I chose to send `include` because a removed value fails loudly, while a missing ciphertext is a silent 200.
- The reasoning item is taken from `output_item.done`, never `.added` (Goodall observation).
- Stop sequences on Responses are an `.unsupported` error (400 observed by Goodall).

## 7. Model facts

**Precedence.** Caller `Request.facts`, then built-in defaults. `send` never makes a hidden catalog request: callers who want checks fetch `modelInfo(for:)` and pass its facts.

**Built-in knowledge never refuses.** It only picks defaults, and the only lists are of old models (legacy budget Claude, legacy sampling GPT), which cannot rot. Anything unrecognized gets modern behaviour.

**Catalogs.** Fetched only when the caller asks, through `modelInfo(for:)` or `models()`.

| Source | What it gives |
|---|---|
| Anthropic `GET /v1/models/{id}` | Thinking types, effort ladder, `max_tokens`, image and PDF input |
| Mistral `GET /v1/models/{id}` | `reasoning_efforts`, which matched live 400s on all five models (observed), plus context, capabilities, deprecation |
| OpenRouter `GET /models` | Modalities, supported parameters, efforts |
| Local `GET /v1/models` | Vision, modalities, efforts, context (observed on the owner's server) |
| OpenAI | Nothing useful; defaults plus its own 400s |

**Unknown model.** Send exactly what was asked. A refusal comes back as `APIError(.invalidRequest)` carrying the provider's sentence.

**A request the supplied facts rule out.** `APIError(.unsupported)` before the network, naming what is accepted. For example: "mistral-5-flash accepts effort low, high, max". The new API never adjusts a request.

I dropped "nearest rung with a warning" after the Mistral findings. With ladders of {none, high} and {low, high, max}, "nearest" to `.low` either turns thinking off or raises cost.

The old API keeps its existing silent adjustments.

## 8. Errors, stop reasons, refusals, cancellation, usage

- **Errors.** One `APIError` covers every failure. That includes errors inside a 200 or mid-stream, bodies with no `error` member (Mistral, TypeSafe's `detail`), and non-JSON bodies. The new path writes nothing to stderr; the old path keeps its print.
- **Stop reasons.** Open strings; unknown values pass through. A truncated tool call under `.maxTokens` is the loop's concern.
- **Refusals.** A 200 with `stopReason == .refusal` is returned, not thrown, and `text` may be nil. I did not observe an OpenAI refusal; that mapping rests on documentation. The old path keeps throwing `LLMError.parseResponse` (`S/LLM+API.swift:131-133`).
- **Cancellation.** Task cancellation and dropping the stream both cancel the HTTP request and surface `CancellationError`.
- **Preserved thinking.** The Anthropic 400 for an edited prefix is surfaced as it arrives, and a `[Message].droppingReasoning()` helper makes the documented recovery one line. There is no automatic retry.
- **Usage.** Normalized. `inputTokens` is uncached and `totalInputTokens` adds the cache fields. Cost is left out for now; it is additive later.

## 9. Audio

**Now.** Clips in via `Block.audio` as `input_audio`, and clips out via `Request.audio`, both on Chat Completions only and non-streaming. Both directions were observed on gpt-audio-1.5; input also on Gemini 3.8 Flash through OpenRouter. On output `content` is null and the text is in `transcript` (observed). Audio in history is replayed as its transcript text (inferred to be sufficient; live check).

**WAV header.** The returned WAV has RIFF size 0xFFFFFFFF. No fixer is needed: `AVAudioFile` read every frame and `AVAudioPlayer` reported the right duration (observed 2026-12-18).

**Kept open for full duplex.**

- A live session gets its own entry point and event type; nothing is bent into `send`.
- `AudioFormat`, the tool types and `Provider` are transport-neutral, so a session can reuse them.
- No public type assumes HTTP.
- A WebSocket on Linux would need a dependency, which needs the owner's permission at that time.

## 10. Gemini, and the LLM/Operator boundary

**Gemini: OpenRouter.** The tool loop and audio input pass there today. Direct support is either a fourth wire that cannot be tested (no Google key), or Google's OpenAI-compatible route. On that route thought signatures reportedly ride in `extra_content` on tool calls (third-party, not run), and its `/v1beta/openai/` path does not fit `.other`'s base-URL convention (`S/OpenAI.swift:181`). Revisit when there is a key.

**Boundary: keep it.** LLM is one request and one response on any wire, plus facts, errors, decisions and clips. Operator is many requests: the loop, tool execution, budgets, MCP and compaction.

- Moving wire code into Operator would force the MCP dependency on one-shot and voice users.
- The split's real cost was naming (20 aliases), which the new neutral types remove.
- Decision-as-tool and routing adapters belong in Operator later.
- A single package with two products is worth considering when Operator is modernized, not now.

Two notes for that later work:

- Operator rebuilds messages every turn (`O/Operative+Run.swift:185-201`), which drops reasoning. That is safe, and it is the reason to move it to `Message`.
- Its `LLMServiceAdapter` does not propagate cancellation (`O/LLMServiceAdapter.swift:66-82`).

## 11. Phases

Every phase ends with the suite green, `swiftformat --lint`, DocC updated, and Operator built against the working tree.

| # | Content | Failing tests first | Files | Live check |
|---|---|---|---|---|
| 0 | Safety net, no behaviour change. Golden request bodies for a provider × tier × tools matrix; golden Codable fixtures; `scripts/check-operator.sh`; fixture saving in `scripts/probe-providers.py`. Freeze tiers with a doc comment | These are pins, so they pass at once | `T/`, `scripts/` | None |
| 1 | Fixes 1, 2, 4 to 11; README `await`; Mistral pin (agreed) | Recorded Mistral array stream yields text and thinking; mixed array-then-string stream; `gpt-6.2-sol` body has no temperature; `claude-opus-5-5` reasoning body is adaptive; unknown block decodes; two text blocks join; timeout reaches the request; dropped stream cancels | `S/OpenAI+StreamingTypes.swift`, `S/LLM+Streaming.swift`, `S/LLM+Conversation.swift`, `S/LLM+ChatConfiguration.swift`, `S/OpenAI+ChatCompletion.swift`, `S/LLM+API.swift`, `S/OpenAI+API.swift`, `S/OpenAI+StreamingAPI.swift` | Mistral `.flagship` and 5-flash streaming; Opus 5.5 `.reasoning`; GPT-6 with temperature |
| 2 | Internal core, transport seam, Responses coder, reroute (fix 3) | Body from fixture; `strict: false`; reasoning item replayed verbatim from `.done`; `summary: auto` sent by default and its deltas stream; stream collect equals blocking decode; legacy response shape and usage | New `Core/`, `Wires/`, `Transport/` | `.flagship` + `.reasoning` + tools, two turns, both modes |
| 3 | Messages coder: signed thinking replay, unknown blocks kept, refusal, mid-stream error | Thinking and signature round-trip in order; `signature_delta` assembled; effort to `output_config`; `display: summarized` sent by default and left out for legacy models; `thinking_delta` streams | `Wires/` | Opus and Sonnet 5.5 two-turn through the library (accepted by the API in the probe) |
| 4 | Chat coder; `.openRouter`; local; Mistral arrays; **make the API public**; DocC guide | `reasoning_details` replay; `reasoning` and `reasoning_content` chunks each yield `Event.reasoning` before the first text event; tool-role translation; usage requested when streaming | `Wires/`, `S/LLM+Provider.swift`, `S/LLM+SimpleProvider.swift`, docs | Local Qwen with tools, image and PDF; Gemini 4 through OpenRouter; Mistral 5 |
| 5 | Catalogs, `modelInfo`, `models`, pre-flight errors from supplied facts | Four catalog fixtures to facts; `send` makes no catalog request; an effort the supplied facts rule out throws before the network | New `Catalog/` | One GET per provider |
| 6 | `decide`: System One and OpenAI decisions, ordered JSON writer, predicate criteria folded on OpenAI as Goodall measured | Question order preserved in bytes; three answer kinds; refusal; `detail` error shapes | New `Decisions/` | Local System One; Jev through OpenRouter; `gpt-6-luna` |
| 7 | Audio clips | `input_audio` encoding; `modalities` and `audio` members; clip and transcript decode | `Wires/`, `Core/` | gpt-audio-1.5 round trip |
| 8 | Deprecations and migration guide. Optional: move the old path onto the core behind byte-parity tests | Parity tests only | Old files, docs | None |

**Droppable.**

- Phase 5: defaults plus provider 400s still work.
- Phases 6 and 7: independent of each other.
- The optional half of Phase 8.
- Streamed `reasoning_details` merging in Phase 4: dropping it returned 200 (observed).

Phases 2 to 4 could be public from Phase 3 if early use on OpenAI and Anthropic matters more than letting the surface settle.

**Left out as speculative.** Retries, cost, strict tools, structured output, server tools, mid-conversation system messages, streaming audio, automatic effort fallback, any change to `anthropic-version`.

## 12. Risks

- **Size.** The new code roughly doubles the library, and two paths coexist until a major version.
- **Reasoning replay.** The server does not catch lost reasoning (a 200 either way, observed on OpenAI, Anthropic and OpenRouter), so correctness rests on offline tests.
- **Name collisions with Operator's aliases.** Swift's lookup behaviour here is inferred; the check script is the proof.
- **Deprecation cascade.** Deprecating tiers cascades to nearly the whole old API, and the 372 existing tests will warn unless their suites are marked deprecated. Spike this first.
- **System One ordering.** Foundation's `JSONEncoder` does not guarantee member order, and option order moves answers (Goodall measurement). This needs a hand-written writer.
- **Mistral content shape.** Observed shape is in section 15; still record a fixture before writing the decoder.
- **Tier drift.** `.fast` on OpenAI is gpt-5.4-nano, listed deprecated (documented, not run).
- **Linux.** The streaming path differs, and I found no evidence it is exercised in CI.

## 13. Decisions

Decided by the owner, 2026-12-18:

1. **Pin the Mistral tiers** to `mistral-small-2603`, `mistral-medium-2604` and `mistral-large-4`. Consent given to change the three assertions in `T/MistralTests.swift:69-84`.
2. **An effort the model does not offer is an error** in the new API.
3. **Thinking streams**, including on OpenRouter and local servers.

Taken as defaults unless the owner objects:

- Old streams throw on a mid-stream provider error, where today they end as if complete. Unrecognized chunk shapes warn.
- Old OpenAI calls move to Responses only when they carry tools and name a modern model.
- No catalog request happens inside `send` (the draft had one on first use).
- `reasoningDisplay` defaults to `.summarized`.
- Deprecation warnings start in the release where Operator has moved.

## 14. Corrections made after the draft

- The draft had no way to ask for readable reasoning, and no `Response.reasoning`. Both were added.
- Fix 4 is limited to the `.openAI` provider. As drafted, it could have stopped sending temperature to local and Mistral models.
- Catalog lookups became explicit.
- The WAV question is closed, and the Mistral pins were checked live.
- The decision example uses `.choice(...)` and `.predicate(...)` factories that section 3 does not declare; they are to be added to `Question`.
- `temperature` on Mistral 5 is a 400 (observed) and was missing from section 5. It stays a 400: the provider's message is clear, and no tier uses Mistral 5.

Found while implementing Phases 0 and 1:

- **OpenAI-style streams were not incremental on Apple platforms.** `AsyncBytes.lines` drops the blank lines that end each event, so every event arrived when the stream closed. Fixed with `ByteLineSequence`; Phase 2's transport must not go back to `.lines`.
- Fixes 5 and 6 apply to names containing `claude`. Other names behind `.anthropic(baseURL:)` keep the old behaviour, for the same reason fix 4 is limited to `.openAI`.
- Old streams throw a new case, `OpenAIError.providerError(code:message:)`, since `badResponseCode(Int)` cannot carry the message. Errors inside a non-streaming 200 throw it too.
- On Linux the streaming timeout is a limit on the whole stream, so it is only ever raised above today's 300 seconds. Not run on Linux. (Wrong: see the corrections below. Replaced on 2026-12-20.)
- `.reasoning` with GPT-6 and later now follows the GPT-5 rules on `.openAI`: no output cap unless the caller sets one, and high effort by default (owner agreed 2026-12-19). The o-series and unnumbered names are unchanged.

Found while implementing Phase 2:

- **Text carries OpenAI's `phase`** (owner agreed 2026-12-19): `Block.text(String, phase: Phase? = nil)` and `Event.text(String, phase: Phase? = nil)`, with `Phase` an open string. `nil` means the provider didn't say. `Response.text` joins everything; `Response.finalAnswer` leaves out commentary. Only Responses sends it back.
- The reroute covers numbered GPT models from GPT-5 on. The o-series and unnumbered names stay on Chat Completions, where they work today.
- The reroute asks for a reasoning summary only with `.reasoning`. I believe OpenAI can refuse summaries to unverified organizations (not checked), which would break `.direct` callers for something they never asked for.
- Old conversations have nowhere to keep reasoning items, so rerouted callers still lose reasoning between turns. The new API keeps it.
- A rerouted PDF is sent as a real file; Chat Completions sent a placeholder. Images and PDFs on Responses are tested offline only.
- `LLM+Responses.swift` passes network errors through unwrapped. The public `send` must turn them into `APIError(.transport)`.
- `Request.wire`, `facts`, `caching` and the audio members are left for the phases that use them.
- The Linux half of `NetworkTransport` has not been compiled: no Linux toolchain was available.
- Live check: `LLM_LIVE_TESTS=1 OPENAI_API_KEY=... swift test --filter Live`. Passed on `.flagship`, gpt-6.3-astra and gpt-6-luna, two turns each, whole and streamed.

Found while implementing Phase 3:

- The Messages coder is internal and nothing uses it yet; the old API still has its own Anthropic path. Both coders share one `send` and `stream` in `LLM+Sending.swift`.
- **Thinking on by default:** asking for a readable summary also turns thinking on. Claude 4.6 to 4.8 don't think unless asked, so they are asked only when the caller sets an effort (a frozen list, `thinksOnlyWhenAsked`).
- `Effort.none` sends `thinking: disabled`. Opus and Sonnet 5.5 refuse that with a 400 (observed); Sonnet's own off switch, `between_tools`, goes through `extraBody`.
- Claude 4.5 and older get no thinking unless `extraBody` carries a `thinking` budget.
- Sorting the keys of a replayed tool input is safe. Anthropic's guidance says key order isn't compared, and strict checking accepted reversed keys on Sonnet 5.5 after a thinking block (one run).
- `max_tokens` is required: the caller's value, else the model's documented maximum, else 64,000 for current Claude models (owner agreed) and 16,384 for older or unknown ones.
- `Request.caching` marks the system prompt and lets Anthropic place the moving breakpoint.
- Not kept on replay: a text block's `citations` and a tool call's `caller`. Both need features the library doesn't offer.
- Live check: `LLM_LIVE_TESTS=1 ANTHROPIC_API_KEY=... swift test --filter LiveTests`. Passed on Opus 5.5 and Sonnet 5.5, two turns each with thinking replayed, whole and streamed. Images, PDFs and refusals are tested offline only.

Found while implementing Phase 4:

- **`send` streams and collects** (owner agreed 2026-12-19, having seen Qwen think for 30 minutes). `LLM.body(for:provider:)` gives the non-streaming body, for batches.
- One Chat Completions coder serves four dialects (`Wires/ChatDialect.swift`): standard, OpenAI, OpenRouter, Mistral. They read replies alike. They differ in the effort field, the output limit's name, the PDF shape, and whose reasoning they take back.
- **Replayed reasoning is filtered by dialect as well as by wire**, because four providers share `chatCompletions` and a conversation can move between them. `Opaque.json` holds either a content part (it has a `type`) or members of the assistant message.
- An assistant turn holding only reasoning is dropped on this format.
- Claude through OpenRouter caches nothing unless sent `cache_control`; with it, the second call read 7,664 of 7,668 tokens from cache (observed). Sent for `anthropic/` models only.
- OpenRouter has no way to hide reasoning without also losing what replay needs, so `reasoningDisplay: .omitted` changes nothing there.
- Observed: PDFs need `document_url` on Mistral (the usual `file` part is a 422); images inside tool results work on OpenRouter's Gemini, Mistral and Qwen; Mistral accepts other providers' tool call ids.
- **Rate limits:** OpenRouter reports none, so its limiter is effectively off. Mistral reports them under names the library didn't read, which held every Mistral caller, old API included, to 40,000 tokens a minute. Now read.
- **Linux timeouts, from reading async-http-client's source, not run:** the 300-second limit covers only the wait for headers. After that the shared client gives up after 90 seconds without data, whatever `timeout` says. A slow first token would fail there, so decide about a client of our own when Linux is tested.
- `AsyncThrowingStream` ends quietly in a cancelled task, so a cancelled reader sees no `.completed`; `send` throws `CancellationError`. This replaces "both surface `CancellationError`" in section 8.
- Live check: the command is at the top of `T/Live/PublicLiveTests.swift`. Passed on Gemini 4 Argon and Claude Sonnet 5.5 through OpenRouter, mistral-5-flash, local Qwen, gpt-6-luna and claude-haiku-5-5: two turns each, whole and streamed.

Found while implementing Phase 5:

- **A fact is `false` only where the provider was seen to act on it**; anything else left out of a catalog stays `nil`. Catalogs understate, and a wrong `false` would refuse a request that works. `scripts/probe-providers.py understated` re-checks this. Observed:
  - The owner's Qwen server leaves `none` out of its efforts, yet accepts it and stops thinking. Local efforts therefore always include `none`.
  - OpenRouter reads PDFs for models that don't list files, and Mistral does for models without vision.
  - OpenRouter lists `tool_choice` for Claude Sonnet 5.5, which then refuses a forced call.
  - OpenRouter's output limit describes one host. Others allow more, and 500,000 was accepted for a model listed at 128,000. So sizes are never checked.
- **Checking helps most on OpenRouter**, which answers 200 to efforts and temperatures a model doesn't take, ignoring or replacing them. Only `none` on a model that must think is a 400.
- `ModelFacts.efforts` is empty for Mistral's models without reasoning, which refuse even `none`, and `[.none]` for Claude Haiku 4.5 and for OpenRouter's models that never think.
- One-model lookups: OpenRouter has `GET v1/model/{id}`, in the singular. Local servers are asked for their list instead, since I expect many can't look up one model (not checked beyond the owner's, which can).
- OpenAI's catalog does give a shutdown date, read as `isDeprecated`. All four cloud providers give a date, so one could be added to `ModelInfo` later.
- On Anthropic, `facts.maxOutputTokens` also replaces the built-in guess for the required `max_tokens`.
- `audioInput` and `audioOutput` are reported but not checked until Phase 7 adds audio to requests.
- Live check: `swift test --filter 'PublicLiveTests.*catalog'` with the settings from section 16. Passed on all six models.

Found while implementing Phase 7 (before Phase 6, as agreed). These replace section 9 where they differ:

- **Streamed audio is in**, as `Event.audio(Data)`. The plan left it out, but OpenRouter speaks only in a stream, so the reader was needed anyway. Adding the event case later would break callers who switch over every event.
- `pcm16` is streamed. OpenAI refuses to stream WAV and MP3, so those requests wait for the whole reply, and the timeout covers all of it.
- **OpenAI's audio streams never give a finish reason**, not even for a tool call or a cut-off reply. `[DONE]` now completes a stream that has content, and a clip that used its whole token limit is reported as `.maxTokens`.
- **Which OpenAI API depends on the model.** Spoken replies and models with `audio` in their name go to Chat Completions. Other models go to Responses, where gpt-6.3-astra takes clips (as `audio_url`, also in tool results). gpt-audio-1.5 isn't on Responses, and gpt-6-luna takes no audio on either.
- The history keeps a spoken reply as its transcript, in a text block. Observed to be enough for a second turn.
- **OpenRouter drops audio from tool results** without a word (seen with Gemini), so that is an error before sending. gpt-audio-1.5 refuses it and Mistral takes it.
- Every Mistral model tried hears audio, though the catalog denies it for mistral-5-flash and mistral-large-2512. Its `audioInput` is therefore `true` or unknown, never `false` (owner agreed to change the Phase 5 test).
- Voxtral's `prompt_tokens` leaves out the audio, which is added back from the total.
- The local server answers in text when asked to speak, which is now a warning on the reply.
- gpt-audio-1.5 declines to read out some harmless lines, such as "The code word is marmalade". Counting to three works.
- The live image check is unreliable on mistral-5-flash: it named the wrong colour in 3 of 10 identical requests, with the same bytes Phase 5 sent.
- Live check: `swift test --filter AudioLive` with the keys exported. Passed on gpt-audio-1.5, gpt-6.3-astra, Gemini 3.8 Flash and gpt-audio through OpenRouter, mistral-5-flash and Voxtral Small.

Found while implementing Phase 6:

- **The answer types, which section 3 left open:** `Answer` has an `id` and a `value`, one of `.probability`, `.choice`, `.score`, `.refusal` or `.unknown(JSONValue)`. The accessors throw `AnswerError` (missing, refused or another kind) rather than `APIError`, since the request itself worked.
- `DecisionResponse` also has a `requestID`, as `Response` does.
- No questions, repeated ids and repeated options are refused before sending. System One keys them by name, so a server would keep only one of two. Every other limit is left to the server.
- **OpenAI takes only text, an object or an array of objects as the state.** Anything else is `.unsupported` before sending, following Goodall's measurements.
- What yes and no mean goes into OpenAI's instructions in the spelling Goodall measured. In the live test, gpt-6-luna gave identical answers directly and through OpenRouter, both descriptions included.
- **Mistral has neither API** (404 on both paths, observed). System One is still tried there, so its own answer is what callers see.
- `detail` errors, and a bare `message`, are now read from any failed request in the new API. Mistral's gateway errors used to come back as raw JSON.
- The members of a state object are sent sorted, since `JSONValue` doesn't keep their order.
- Left out, and additive later: OpenRouter's cost and serving host, a list of decision models (`models()` omits them), images, `box` and `multi_choice` questions, and OpenAI's conversations as input.
- A refusal has never been drawn live; that mapping rests on OpenAI's documentation, as read by Goodall.
- Live check: `swift test --filter DecisionLive` with the settings from section 16. Passed on gpt-6-luna, Jev 1.14 and gpt-6-luna-decisions through OpenRouter, and the local Qwen. `scripts/probe-providers.py --save decisions` records the fixtures.

Found on Linux, and while writing the migration guide (the first half of Phase 8):

- **Linux hadn't built since before this work.** One import no longer resolved, and `llm-cli` used C's `stderr`, which Swift 6 refuses there. Both fixed.
- **Linux garbled characters split between two chunks, and never split Windows line endings.** The line splitter worked on text; it now works on bytes.
- `LinuxStreamTests` runs both APIs against a real local server. The live tests pass from Linux too, apart from the local model, which a container can't reach as `localhost`.
- `scripts/test-linux.sh` uses Apple's `container`, installed with Homebrew. The owner doesn't want Docker.
- Fixed on 2026-12-20: on Linux, a stream that sent nothing for 90 seconds failed, whatever `timeout` said. `Transport/LinuxClient.swift` is now our own client, for whole replies too. Unlike URLSession there, it ignores proxy environment variables.
- `Request.init(conversation:provider:)`, promised in section 5 and missed until now, is public. It reuses the original API's choices, so a tier and its settings arrive as they would have been sent.

## 15. Handoff notes

Context from the planning session that is not stated elsewhere:

- **Why:** callers now pick exact models, so the tiers feel prescriptive. The owner also has a separate voice assistant project that needs light audio testing, so Phase 7 can move earlier.
- **Operator comes after LLM.** It tracks LLM's `main`, so anything pushed there reaches it at once. Build Operator against the working tree before pushing. The owner is open to moving functionality into it; this plan advises against that.
- **Adding enum cases:** the owner said consumers do not switch exhaustively, but Operator does (section 1). The owner has been told.
- **Test consent** covers only the five Mistral assertions (three in `MistralTests.swift`, two in `MistralIntegrationTests.swift`). Any other change to an existing test needs asking first.
- **Paid tests** are allowed with the keys in `.env` (git-ignored: OpenAI, Anthropic, OpenRouter, Mistral). No cap was given, so keep them small and opt-in, and never print keys.
- **`scripts/probe-providers.py`** re-checks provider behaviour: `reasoning`, `openai`, `audio`, `anthropic`, `openrouter`, `mistral`. The `reasoning` probe also needs the owner's Qwen server on port 8080.
- **References:** clone `bensyverson/goodall` and `bensyverson/Operator` into a scratch directory. Anthropic's details are in the `claude-api` skill, `shared/model-migration.md`.

Mistral stream deltas, observed on `mistral-large-latest` and `mistral-5-flash`:

```json
{"content": [{"type": "thinking", "thinking": [{"type": "text", "text": "The user is asking"}]}]}
{"content": [{"type": "text", "text": "17 times "}]}
{"content": "23 equals 391."}
```

The first line is verbatim. The other two show the shapes: the visible answer starts in array parts and can switch to plain strings partway through, and both must be joined in order.

To reproduce the bug through the library, stream "What is 17*23?" with `.mistral` and `modelType: .flagship`: no text arrives and there is no error. `streamChat` is actor-isolated, so call it with `await`.

## 16. What is next

Phases 0 to 7, the Linux fixes and the migration guide are on `main`, pushed on 2026-12-20. Later pushes still need asking. The new API is public: `LLM+Send.swift`, `Core/`, `Decisions/`, and the guides.

### Next

> **Update, 2026-12-20:** item 1 is done on Operator's local `main`, awaiting review and a push. OperativeKit has to move too. See `project/2026-12-20-handoff.md` in Operator.

1. Move Operator to the new API, as its own project. Start it by setting up the shared rules there (the owner asked, 2026-12-20): `agents init github.com/bensyverson/agents-md`, enable the modules LLM uses, then cut its `AGENTS.md` head down to what is specific to Operator, as LLM's commit `7c2ad14` did.
2. Deprecation warnings, once Operator has moved. Try them on a small part first (section 12).

> **Update, 2026-12-20:** both are done, and OperativeKit has moved too. Only the calls are deprecated (`chat`, `start`/`continueConversation`, the `stream*` methods, `request(for:)`, `Provider.model(type:inference:)`), not the data types section 5 lists. Deprecating `Conversation` would warn on decoding a stored one, which is the first step of migrating it, and `ModelType` still picks the embedding model. The `ModelName` fact properties stay as they are: their replacement, `modelInfo(for:)`, needs a network call. Swift Testing refuses tests marked deprecated, so the tests reach the old calls through `Tests/LLMTests/Support/OriginalAPI.swift`.

The optional half of Phase 8, rebuilding the original API on the new core, is recommended against.

### Checks

Build first, then run the rest side by side.

```sh
swift build --build-tests
swift test --skip-build --quiet
scripts/check-operator.sh
scripts/test-linux.sh         # add LLM_LIVE_TESTS=1 for the live tests
swiftformat . --lint
LLM_LIVE_TESTS=1 LLM_LOCAL_PORT=8080 swift test --filter Live   # paid; needs the keys from .env exported
```


### Still open

- Refusals are tested offline only; see `project/backlog.md`. (Images and PDFs passed live on Responses and Messages, 2026-12-20.)
