//
//  SSEEvent+Chunks.swift
//  LLM
//

import Foundation

extension LLM.OpenAICompatibleAPI.SSEEvent {
    /// The JSON chunks in this event of a Chat Completions stream.
    ///
    /// Usually there is one, on one line. OpenRouter sometimes puts several in an event, on a line each,
    /// and the format lets a server spread one over several lines. A line that makes no sense is passed on alone.
    var chunks: [String] {
        let lines = data.split(separator: "\n").map(String.init)
        guard lines.count > 1 else { return lines }

        var chunks: [String] = []
        var pending: [String] = []
        for line in lines {
            pending.append(line)
            let text = pending.joined(separator: "\n")
            if text == "[DONE]" || (try? JSONDecoder().decode(JSONValue.self, from: Data(text.utf8))) != nil {
                chunks.append(text)
                pending = []
            }
        }
        return chunks + pending
    }
}
