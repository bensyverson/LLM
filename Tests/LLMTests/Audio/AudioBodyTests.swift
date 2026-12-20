//
//  AudioBodyTests.swift
//  LLMTests
//
//  How clips and requests for spoken replies are written in each format.
//

import Foundation
@testable import LLM
import Testing

@Suite("Writing audio")
struct AudioBodyTests {
    private let clip = LLM.Block.audio(data: Data("abc".utf8), format: .wav)
    private let call = LLM.OpenAICompatibleAPI.ToolCall(id: "1", function: .init(name: "f", arguments: "{}"))

    private func body(_ request: LLM.Request, _ provider: LLM.Provider) throws -> JSONValue {
        try JSONDecoder().decode(JSONValue.self, from: LLM.body(for: request, provider: provider))
    }

    private func failure(_ request: LLM.Request, _ provider: LLM.Provider) -> LLM.APIError? {
        do {
            _ = try LLM.body(for: request, provider: provider)
            return nil
        } catch {
            return error as? LLM.APIError
        }
    }

    private static let chatProviders: [LLM.Provider] = [
        .openAI(apiKey: "k"), .openRouter(apiKey: "k"), .mistral(apiKey: "k"), .localhost(port: 1),
    ]

    @Test(arguments: chatProviders)
    func `a clip is an input_audio part on Chat Completions`(provider: LLM.Provider) throws {
        let body = try body(LLM.Request(model: "gpt-audio-1.5", messages: [.user([clip, .text("What is this?")])]), provider)
        #expect(try body["messages"] == parsed("""
        [{"role":"user","content":[
            {"type":"input_audio","input_audio":{"data":"YWJj","format":"wav"}},{"type":"text","text":"What is this?"}]}]
        """))
        #expect(body["modalities"] == nil)
        #expect(body["audio"] == nil)
    }

    @Test(arguments: chatProviders)
    func `a spoken reply is asked for with its voice and format`(provider: LLM.Provider) throws {
        let request = LLM.Request(model: "gpt-audio-1.5", user: "Hi", audio: LLM.AudioOutput(voice: "alloy", format: .pcm16))
        let body = try body(request, provider)
        #expect(try body["modalities"] == parsed(#"["text","audio"]"#))
        #expect(try body["audio"] == parsed(#"{"voice":"alloy","format":"pcm16"}"#))
    }

    @Test(arguments: [
        (LLM.AudioFormat.wav, "data:audio/wav;base64,YWJj"), (.mp3, "data:audio/mpeg;base64,YWJj"),
        (LLM.AudioFormat(rawValue: "ogg"), "data:audio/ogg;base64,YWJj"),
    ])
    func `a clip is a data URL on Responses, in tool results too`(format: LLM.AudioFormat, url: String) throws {
        let clip = LLM.Block.audio(data: Data("abc".utf8), format: format)
        let request = LLM.Request(model: "gpt-6.3-astra", messages: [
            .user([clip]), LLM.Message(role: .assistant, content: [.toolCall(call)]),
            .toolResults([LLM.ToolResult(id: "1", content: [clip])]),
        ])
        let input = try body(request, .openAI(apiKey: "k"))["input"]?.arrayValue
        let part = try parsed(#"[{"type":"input_audio","audio_url":"\#(url)"}]"#)
        #expect(input?.first?["content"] == part)
        #expect(input?.last?["output"] == part)
    }

    // MARK: - Choosing OpenAI's API

    @Test func `OpenAI's audio models and spoken replies use Chat Completions, and other models Responses`() throws {
        let openAI = LLM.Provider.openAI(apiKey: "k")
        let spoken = LLM.AudioOutput(voice: "alloy", format: .wav)
        #expect(try body(LLM.Request(model: "gpt-audio-1.5", messages: [.user([clip])]), openAI)["messages"] != nil)
        #expect(try body(LLM.Request(model: "gpt-9", user: "Hi", audio: spoken), openAI)["messages"] != nil)
        #expect(try body(LLM.Request(model: "gpt-6.3-astra", messages: [.user([clip])]), openAI)["input"] != nil)
        #expect(try body(LLM.Request(model: "gpt-audio-1.5", messages: [.user([clip])], wire: .responses), openAI)["input"] != nil)
    }

    // MARK: - What can't be sent

    @Test func `Anthropic takes and gives no audio`() {
        let provider = LLM.Provider.anthropic(apiKey: "k")
        let result = LLM.Message.toolResults([LLM.ToolResult(id: "1", content: [clip])])
        for request in [
            LLM.Request(model: "m", messages: [.user([clip])]), LLM.Request(model: "m", messages: [result]),
            LLM.Request(model: "m", user: "Hi", audio: LLM.AudioOutput(voice: "v", format: .wav)),
        ] {
            #expect(failure(request, provider) == LLM.APIError(kind: .unsupported, message: "Anthropic's Messages API doesn't offer audio."))
        }
    }

    @Test func `Responses gives no audio`() {
        let request = LLM.Request(model: "m", user: "Hi", audio: LLM.AudioOutput(voice: "v", format: .wav), wire: .responses)
        #expect(failure(request, .openAI(apiKey: "k"))?.kind == .unsupported)
    }

    /// OpenRouter drops the clip there without a word, and the model answers as if the tool had returned nothing.
    @Test func `a clip in a tool result is refused on OpenRouter and passed on elsewhere`() throws {
        let request = LLM.Request(model: "m", messages: [.toolResults([LLM.ToolResult(id: "1", content: [clip])])])
        #expect(failure(request, .openRouter(apiKey: "k"))?.kind == .unsupported)
        let sent = try body(request, .mistral(apiKey: "k"))["messages"]?.arrayValue?.first?["content"]?.arrayValue
        #expect(sent?.first?["type"] == .string("input_audio"))
    }

    @Test func `facts can rule audio out, each way on its own`() {
        let local = LLM.Provider.lmStudio
        var heard = LLM.Request(model: "m", messages: [.toolResults([LLM.ToolResult(id: "1", content: [clip])])])
        var spoken = LLM.Request(model: "m", user: "Hi", audio: LLM.AudioOutput(voice: "v", format: .wav))
        heard.facts = LLM.ModelFacts(audioInput: false)
        spoken.facts = LLM.ModelFacts(audioOutput: false)
        #expect(failure(heard, local) == LLM.APIError(kind: .unsupported, message: "m doesn't accept audio."))
        #expect(failure(spoken, local) == LLM.APIError(kind: .unsupported, message: "m can't answer in audio."))
        heard.facts = LLM.ModelFacts(audioOutput: false)
        spoken.facts = LLM.ModelFacts(audioInput: false)
        #expect(failure(heard, local) == nil)
        #expect(failure(spoken, local) == nil)
    }

    @Test func `a stored clip reads back`() throws {
        let stored = try JSONEncoder().encode(LLM.Message.user([clip]))
        #expect(try JSONDecoder().decode(LLM.Message.self, from: stored) == .user([clip]))
        #expect(try parsed(String(decoding: stored, as: UTF8.self))["content"]?.arrayValue?.first
            == parsed(#"{"type":"audio","data":"YWJj","format":"wav"}"#))
    }
}
