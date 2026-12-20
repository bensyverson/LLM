//
//  AudioReplyTests.swift
//  LLMTests
//
//  Spoken replies, whole and streamed, through the public API.
//

import Foundation
@testable import LLM
import Testing

@Suite("Reading audio")
struct AudioReplyTests {
    private let openAI = LLM.Provider.openAI(apiKey: "k")

    private func request(_ format: LLM.AudioFormat = .pcm16, limit: Int? = nil) -> LLM.Request {
        LLM.Request(model: "gpt-audio-1.5", user: "Count", maxOutputTokens: limit, audio: LLM.AudioOutput(voice: "alloy", format: format))
    }

    private func events(_ request: LLM.Request, _ provider: LLM.Provider, _ transport: FakeTransport) async throws -> [LLM.Event] {
        let llm = LLM(provider: provider)
        await llm.use(transport)
        var events: [LLM.Event] = []
        for try await event in llm.stream(request) {
            events.append(event)
        }
        return events
    }

    private func response(_ request: LLM.Request, _ provider: LLM.Provider, _ body: String) async throws -> LLM.Response {
        let llm = LLM(provider: provider)
        await llm.use(FakeTransport(.init(body: body)))
        return try await llm.send(request)
    }

    /// Wraps deltas as OpenAI streams them with audio on: no finish reason, ever.
    private func stream(_ deltas: String..., done: Bool = true) -> String {
        let chunks = deltas.map { #"data: {"model":"m","choices":[{"index":0,"delta":\#($0),"finish_reason":null}]}"# + "\n\n" }
        let usage = #"data: {"choices":[],"usage":{"prompt_tokens":5,"completion_tokens":60}}"# + "\n\n"
        return chunks.joined() + usage + (done ? "data: [DONE]\n\n" : "")
    }

    private let spokenDelta = #"{"audio":{"id":"a","transcript":"Hi","data":"AAEC"}}"#

    // MARK: - Recorded replies

    @Test func `a whole reply has a clip, and its transcript as text`() async throws {
        let transport = try FakeTransport(.init(body: recording("audio_gpt-audio-1.5_whole.json")))
        let llm = LLM(provider: openAI)
        await llm.use(transport)
        let response = try await llm.send(request(.wav))
        let said = "Sure, here goes: one, two, three."
        #expect(response.audio?.format == .wav)
        #expect(response.audio?.data.count == 172_844)
        #expect(response.audio?.data.prefix(4) == Data("RIFF".utf8))
        #expect(response.audio?.transcript == said)
        #expect(response.text == said)
        #expect(response.message == LLM.Message(role: .assistant, content: [.text(said)]), "The history holds what was said, not the sound")
        #expect(response.stopReason == .endTurn)
        #expect(response.usage.outputTokens == 93)
        #expect(response.warnings == [])
        #expect(try transport.bodies().first?["stream"] == nil, "OpenAI refuses to stream a WAV")
    }

    @Test func `a streamed reply passes on sound and words as they arrive`() async throws {
        let transport = try FakeTransport(.init(body: recording("audio_gpt-audio-1.5_stream.txt")))
        let events = try await events(request(), openAI, transport)
        var sound = Data(), words = "", pieces = 0
        for event in events {
            switch event {
            case let .audio(data): sound += data; pieces += 1
            case let .text(text, _): words += text
            default: break
            }
        }
        guard case let .completed(response) = events.last else {
            Issue.record("Not completed")
            return
        }
        #expect(pieces == 10)
        #expect(words == "Sure thing! One, two, three.")
        #expect(response.audio == LLM.AudioClip(data: sound, format: .pcm16, transcript: words))
        #expect(sound.count == 177_600)
        #expect(response.text == words)
        #expect(response.usage.outputTokens == 93)
        #expect(try transport.bodies().first?["stream"] == .bool(true))
    }

    // MARK: - Whole or streamed

    @Test(arguments: [
        (LLM.Provider.openAI(apiKey: "k"), LLM.AudioFormat.mp3, false), (.openAI(apiKey: "k"), .pcm16, true),
        (.openRouter(apiKey: "k"), .pcm16, true), (.openRouter(apiKey: "k"), .wav, true), // it gives no audio unless streaming
    ])
    func `audio is streamed where it can be`(provider: LLM.Provider, format: LLM.AudioFormat, streams: Bool) async throws {
        let transport = FakeTransport()
        _ = try? await events(request(format), provider, transport)
        #expect(try transport.bodies().first?["stream"] == (streams ? .bool(true) : nil))
    }

    @Test func `a reply that can't be streamed still arrives as events`() async throws {
        let body = #"""
        {"model":"m","choices":[{"finish_reason":"tool_calls","message":{"role":"assistant","content":null,"reasoning":"Hm",
        "audio":{"id":"a","data":"AAEC","transcript":"One moment"},
        "tool_calls":[{"id":"1","type":"function","function":{"name":"f","arguments":"{}"}}]}}]}
        """#
        let events = try await events(request(.mp3), openAI, FakeTransport(.init(body: body)))
        #expect(events.dropLast() == [
            .reasoning("Hm"), .text("One moment"), .toolCall(LLM.ToolCallDelta(index: 0, id: "1", name: "f", argumentsFragment: "{}")),
            .audio(Data([0, 1, 2])),
        ])
        guard case let .completed(response) = events.last else {
            Issue.record("Not completed")
            return
        }
        #expect(response.audio?.format == .mp3)
        #expect(response.stopReason == .toolUse)
    }

    // MARK: - How streams end

    @Test func `a stream without a finish reason is complete once it says it's done`() async throws {
        let spoken = try await response(request(), openAI, stream(spokenDelta))
        #expect(spoken.stopReason == .endTurn)
        #expect(spoken.audio?.data == Data([0, 1, 2]))

        let call = #"{"tool_calls":[{"index":0,"id":"1","function":{"name":"f","arguments":"{}"}}]}"#
        let calling = try await response(request(), openAI, stream(call))
        #expect(calling.stopReason == .toolUse)
        #expect(calling.audio == nil)
        #expect(calling.warnings == [])
    }

    @Test func `a stream that breaks off isn't complete`() async {
        for body in [stream(spokenDelta, done: false), "data: [DONE]\n\n"] {
            await #expect(throws: LLM.APIError.self) { try await response(request(), openAI, body) }
        }
    }

    @Test(arguments: [(60, LLM.StopReason.maxTokens), (61, .endTurn), (nil, .endTurn)] as [(Int?, LLM.StopReason)])
    func `a clip that used up its tokens was cut off`(limit: Int?, reason: LLM.StopReason) async throws {
        #expect(try await response(request(limit: limit), openAI, stream(spokenDelta)).stopReason == reason)
    }

    // MARK: - Oddities

    @Test func `a server that answers in text alone gets a warning`() async throws {
        let body = #"data: {"choices":[{"delta":{"content":"Hi"},"finish_reason":"stop"}]}"# + "\n\ndata: [DONE]\n\n"
        let silent = try await response(request(), .lmStudio, body)
        #expect(silent.text == "Hi")
        #expect(silent.audio == nil)
        #expect(silent.warnings == ["The reply has no audio, though the request asked for it."])
        #expect(try await response(LLM.Request(model: "m", user: "Hi"), .lmStudio, body).warnings == [])
    }

    @Test func `sound that can't be decoded is malformed`() async {
        for (format, body) in [
            (LLM.AudioFormat.wav, #"{"choices":[{"message":{"audio":{"data":"*","transcript":"Hi"}},"finish_reason":"stop"}]}"#),
            (.pcm16, stream(#"{"audio":{"data":"*"}}"#)),
        ] {
            do {
                _ = try await response(request(format), openAI, body)
                Issue.record("It was accepted")
            } catch {
                #expect((error as? LLM.APIError)?.kind == .malformedResponse)
            }
        }
    }

    /// Voxtral's prompt count covers the text alone; its total covers everything.
    @Test(arguments: [(402, 391), (27, 16)])
    func `audio input is counted once`(total: Int, input: Int) async throws {
        let usage = #"{"prompt_tokens":16,"completion_tokens":11,"total_tokens":\#(total),"prompt_tokens_details":{"cached_tokens":0,"audio_tokens":375}}"#
        let body = #"data: {"choices":[{"delta":{"content":"Hi"},"finish_reason":"stop"}],"usage":\#(usage)}"# + "\n\n"
        #expect(try await response(LLM.Request(model: "m", user: "Hi"), .mistral(apiKey: "k"), body).usage.totalInputTokens == input)
    }
}
