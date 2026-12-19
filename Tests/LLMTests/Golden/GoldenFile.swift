//
//  GoldenFile.swift
//  LLMTests
//
//  Compares encoded JSON with fixtures recorded from a known-good build.
//

import Foundation
import Testing

/// A fixture holding one `name<TAB>JSON` line per case, so a change shows up as a one-line diff.
///
/// To re-record after an intended change, run
/// `LLM_RECORD_GOLDEN=1 swift test --filter Golden` and review the diff.
struct GoldenFile {
    let name: String

    static let isRecording: Bool = ProcessInfo.processInfo.environment["LLM_RECORD_GOLDEN"] == "1"

    /// Sorted keys, as the library itself uses, so output is stable byte for byte.
    static let encoder: JSONEncoder = {
        let encoder = JSONEncoder()
        encoder.outputFormatting = .sortedKeys
        return encoder
    }()

    private var sourceURL: URL {
        URL(filePath: #filePath)
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .appending(path: "Fixtures/golden/\(name)")
    }

    func load() throws -> [String: String] {
        let text = try String(contentsOf: sourceURL, encoding: .utf8)
        var entries: [String: String] = [:]
        for line in text.split(separator: "\n") {
            let parts = line.split(separator: "\t", maxSplits: 1)
            try #require(parts.count == 2, "Malformed golden line in \(name)")
            entries[String(parts[0])] = String(parts[1])
        }
        return entries
    }

    /// Checks every case against the fixture, or rewrites the fixture when recording.
    func verify(_ actual: [String: String]) throws {
        if Self.isRecording {
            let lines = actual.sorted { $0.key < $1.key }.map { "\($0.key)\t\($0.value)\n" }
            try lines.joined().write(to: sourceURL, atomically: true, encoding: .utf8)
            return
        }
        let expected = try load()
        #expect(Set(actual.keys) == Set(expected.keys))
        for (key, value) in actual.sorted(by: { $0.key < $1.key }) {
            #expect(value == expected[key], "\(name): \(key)")
        }
    }
}
