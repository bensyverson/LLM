//
//  CommandLineProbes.swift
//  LLMTests
//
//  Runs the built llm-cli with arguments it can't honor. None of these may reach a provider.
//

#if os(macOS)
    import Foundation
    import Testing

    /// Finds the test bundle, which is built beside llm-cli.
    private final class TestBundle {}

    @Suite("Review: llm-cli", .timeLimit(.minutes(1)))
    struct CommandLineProbes {
        /// What can't be honored, after a complete set of arguments, and what llm-cli says about it.
        private static let refused: [(extra: String, complaint: String)] = [
            ("--message Again", "--message was given twice"),
            ("--system --json", "--system needs a value"),
            ("--cache-ttl 1h --no-cache", "--cache-ttl has no effect"),
            ("--cache-ttl 1h", "--cache-ttl has no effect"),
            ("--max-tokens 1.5", "--max-tokens takes a whole number"),
            ("--tier fast", "Name a model with --model"),
            ("--verbose", "Unknown argument '--verbose'"),
        ]

        @Test(arguments: refused)
        func `an argument is refused rather than dropped`(extra: String, complaint: String) throws {
            let result = try run("--provider local --model m --message Hi \(extra)".split(separator: " ").map(String.init))
            #expect(result.status == 2)
            #expect(result.output.isEmpty)
            #expect(result.errors.contains(complaint), "\(result.errors)")
        }

        @Test func `values that start with a dash still work`() throws {
            // The unreadable file is reported only after every argument was accepted.
            let result = try run([
                "--provider", "local", "--model", "m", "--message", "-- is a dash", "--temperature", "-1", "--system", "/nowhere",
            ])
            #expect(result.status == 5, "\(result.errors)")
        }

        private func run(_ arguments: [String]) throws -> (status: Int32, output: String, errors: String) {
            let process = Process(), output = Pipe(), errors = Pipe()
            process.executableURL = Bundle(for: TestBundle.self).bundleURL.deletingLastPathComponent().appending(path: "llm-cli")
            process.arguments = arguments
            process.standardOutput = output
            process.standardError = errors
            try process.run()
            // What it writes here fits in a pipe, so reading one after the other can't block it.
            let written = output.fileHandleForReading.readDataToEndOfFile()
            let complaints = errors.fileHandleForReading.readDataToEndOfFile()
            process.waitUntilExit()
            return (process.terminationStatus, String(decoding: written, as: UTF8.self), String(decoding: complaints, as: UTF8.self))
        }
    }
#endif
