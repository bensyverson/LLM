//
//  LLM+Request+FactCheck.swift
//  LLM
//

import Foundation

extension LLM.Request {
    /// Throws if the request asks for something its ``facts`` rule out. Unknown facts rule out nothing.
    ///
    /// Sizes aren't checked: counting tokens takes the provider, and some accept more than they list.
    func checkFacts() throws {
        guard let facts else { return }

        if let effort, let efforts = facts.efforts, !efforts.contains(effort) {
            guard let last = efforts.last else {
                throw unsupported("doesn't accept an effort")
            }
            let others = efforts.dropLast().map(Self.name).joined(separator: ", ")
            let list = others.isEmpty ? Self.name(last) : "\(others) or \(Self.name(last))"
            throw unsupported("accepts effort \(list), not \(Self.name(effort))")
        }
        if audio != nil, facts.audioOutput == false {
            throw unsupported("can't answer in audio")
        }
        for block in messages.flatMap(\.content) {
            try check(block, against: facts)
        }
        if !tools.isEmpty, facts.tools == false {
            throw unsupported("doesn't accept tools")
        }
        if facts.forcedToolChoice == false {
            switch toolChoice {
            case .required, .tool: throw unsupported("can't be made to call a tool")
            case .auto, .some(.none), nil: break
            }
        }
        if temperature != nil || topP != nil, facts.sampling == false {
            throw unsupported("doesn't accept temperature or topP")
        }
    }

    /// How an effort is written in the message: as the caller writes it, `.off`, rather than as it is sent.
    private static func name(_ effort: LLM.Effort) -> String {
        effort == .off ? "off" : effort.rawValue
    }

    private func check(_ block: LLM.Block, against facts: LLM.ModelFacts) throws {
        switch block {
        case .image where facts.imageInput == false: throw unsupported("doesn't accept images")
        case .document where facts.pdfInput == false: throw unsupported("doesn't accept documents")
        case .audio where facts.audioInput == false: throw unsupported("doesn't accept audio")
        case let .toolResult(result):
            for block in result.content {
                try check(block, against: facts)
            }
        case .text, .image, .document, .audio, .toolCall, .reasoning, .opaque, .unrecognized: break
        }
    }

    private func unsupported(_ problem: String) -> LLM.APIError {
        LLM.APIError(kind: .unsupported, message: "\(model.rawValue) \(problem).")
    }
}
