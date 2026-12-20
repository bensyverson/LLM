//
//  AudioLiveTests.swift
//  LLMTests
//
//  A spoken reply, then other models listening to it. PAID, and off unless asked for:
//  LLM_LIVE_TESTS=1 OPENAI_API_KEY=... OPENROUTER_API_KEY=... MISTRAL_API_KEY=... swift test --filter AudioLive
//

import Foundation
import LLM
import Testing

private func key(_ name: String) -> String? {
    let environment = ProcessInfo.processInfo.environment
    return environment["LLM_LIVE_TESTS"] == "1" ? environment[name] : nil
}

@Suite("Live audio", .enabled(if: key("OPENAI_API_KEY") != nil))
struct AudioLiveTests {
    private func hasNumbers(_ text: String?) -> Bool {
        let text = text?.lowercased() ?? ""
        return [("1", "one"), ("2", "two"), ("3", "three")].allSatisfy { text.contains($0) || text.contains($1) }
    }

    @Test func `a spoken reply is heard by every provider that listens`() async throws {
        let openAI = try LLM(provider: .openAI(apiKey: #require(key("OPENAI_API_KEY"))))
        var request = LLM.Request(
            model: "gpt-audio-1.5", user: "Count from one to three.", audio: LLM.AudioOutput(voice: "alloy", format: .mp3),
        )
        let spoken = try await openAI.send(request)
        let clip = try #require(spoken.audio)
        #expect(hasNumbers(spoken.text))
        #expect(spoken.warnings == [])

        // A second turn, with the first replayed as text.
        request.messages += [spoken.message, .user("Which number came last? Say only that.")]
        let second = try await openAI.send(request)
        #expect(second.text?.lowercased().contains("three") == true || second.text?.contains("3") == true)

        var listeners: [(LLM, LLM.OpenAICompatibleAPI.ModelName)] = [(openAI, "gpt-audio-1.5"), (openAI, "gpt-6.3-astra")]
        if let key = key("OPENROUTER_API_KEY") {
            listeners.append((LLM(provider: .openRouter(apiKey: key)), "google/gemini-3.8-flash"))
        }
        if let key = key("MISTRAL_API_KEY") {
            let mistral = LLM(provider: .mistral(apiKey: key))
            listeners += [(mistral, "mistral-5-flash"), (mistral, "voxtral-small-latest")]
        }
        try await withThrowingTaskGroup(of: Void.self) { group in
            for (llm, model) in listeners {
                group.addTask {
                    let heard = try await llm.send(LLM.Request(model: model, messages: [
                        .user([.audio(data: clip.data, format: clip.format), .text("Which numbers are spoken? Only list them.")]),
                    ]))
                    print("[live] \(model.rawValue) heard \(heard.text ?? "nothing"), \(heard.usage)")
                    #expect(hasNumbers(heard.text), "\(model.rawValue)")
                }
            }
            try await group.waitForAll()
        }
    }

    @Test(arguments: [("OPENAI_API_KEY", "gpt-audio-1.5"), ("OPENROUTER_API_KEY", "openai/gpt-audio")])
    func `speech streams, and a limit cuts it off`(name: String, model: String) async throws {
        guard let key = key(name) else { return }
        let llm = LLM(provider: name == "OPENAI_API_KEY" ? .openAI(apiKey: key) : .openRouter(apiKey: key))
        var request = LLM.Request(model: model, user: "Count from one to three.")
        request.audio = LLM.AudioOutput(voice: "alloy", format: .pcm16)
        var sound = Data(), pieces = 0, completed: LLM.Response?
        for try await event in llm.stream(request) {
            switch event {
            case let .audio(piece): sound += piece; pieces += 1
            case let .completed(response): completed = response
            default: break
            }
        }
        let response = try #require(completed)
        #expect(pieces > 1)
        #expect(response.audio?.data == sound)
        #expect(hasNumbers(response.text))
        #expect(response.stopReason == .endTurn)
        print("[live] \(model) spoke \(sound.count) bytes in \(pieces) pieces: \(response.text ?? "")")

        request.messages = [.user("Tell me a long story about a fox.")]
        request.maxOutputTokens = 60
        #expect(try await llm.send(request).stopReason == .maxTokens)
    }
}
