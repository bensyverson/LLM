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
        var depth = 0
        for line in lines {
            pending.append(line)
            // Counting brackets finds where a chunk may end. Decoding after every line would take
            // far longer for a chunk of many lines.
            let change = Self.nesting(of: line)
            depth += change ?? 0
            guard change == nil || depth <= 0 else { continue }
            chunks += Self.joined(pending)
            pending = []
            depth = 0
        }
        return chunks + pending
    }

    /// The lines as one chunk if they make one, or else as they are.
    private static func joined(_ lines: [String]) -> [String] {
        guard lines.count > 1 else { return lines }
        let text = lines.joined(separator: "\n")
        return (try? JSONDecoder().decode(JSONValue.self, from: Data(text.utf8))) == nil ? lines : [text]
    }

    /// How many more brackets a line opens than it closes, or `nil` if it breaks off inside a string,
    /// which JSON never continues on another line.
    private static func nesting(of line: String) -> Int? {
        var depth = 0
        var isInString = false, isEscaped = false
        for byte in line.utf8 {
            if isEscaped {
                isEscaped = false
            } else if isInString {
                isEscaped = byte == UInt8(ascii: "\\")
                isInString = byte != UInt8(ascii: "\"")
            } else {
                switch byte {
                case UInt8(ascii: "\""): isInString = true
                case UInt8(ascii: "{"), UInt8(ascii: "["): depth += 1
                case UInt8(ascii: "}"), UInt8(ascii: "]"): depth -= 1
                default: break
                }
            }
        }
        return isInString ? nil : depth
    }
}
