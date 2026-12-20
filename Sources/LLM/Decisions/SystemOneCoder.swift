//
//  SystemOneCoder.swift
//  LLM
//

import Foundation

/// TypeSafe's System One format, which OpenRouter and local servers share. Questions, options and
/// answers are objects keyed by name, and a yes-or-no question is called a noul.
enum SystemOneCoder: DecisionCoder {
    static let path = "v1/systemone"

    static func body(for request: LLM.DecisionRequest) throws -> Data {
        try OrderedJSON.object([
            ("state", .value(request.state)),
            ("model", .string(request.model.rawValue)),
            ("questions", .object(request.questions.map { ($0.id, question($0.kind)) })),
        ]).data()
    }

    private static func question(_ kind: LLM.Question.Kind) -> OrderedJSON {
        func question(_ type: String, _ instructions: String, _ criteria: OrderedJSON?) -> OrderedJSON {
            .object([("type", .string(type)), ("instructions", .string(instructions))] + (criteria.map { [("criteria", $0)] } ?? []))
        }
        switch kind {
        case let .predicate(instructions, whenTrue, whenFalse):
            let criteria = [("true", whenTrue), ("false", whenFalse)].compactMap { name, text in
                text.map { (name, OrderedJSON.string($0)) }
            }
            return question("noul", instructions, criteria.isEmpty ? nil : .object(criteria))
        case let .choice(instructions, options):
            return question("choice", instructions, .object(options.map { option in
                (option.key, option.description.map(OrderedJSON.string) ?? .value(.null))
            }))
        case let .score(instructions, levels):
            return question("score", instructions, .array(levels.map(OrderedJSON.string)))
        }
    }

    static func answer(to id: String, in answers: JSONValue) -> JSONValue? {
        answers[id]
    }

    static func value(of answer: JSONValue) -> LLM.Answer.Value? {
        let probabilities = answer["probabilities"]?.objectValue?.compactMapValues(\.doubleValue) ?? [:]
        let confidence = answer["confidence"]?.doubleValue
        switch answer["type"]?.stringValue {
        case "noul":
            return answer["noul"]?.doubleValue.map { .probability($0) }
        case "choice":
            return answer["choice"]?.stringValue.map {
                .choice(LLM.Answer.Choice(key: $0, probabilities: probabilities, confidence: confidence))
            }
        case "score":
            let levels = Dictionary(probabilities.compactMap { key, value in Int(key).map { ($0, value) } }) { first, _ in first }
            return answer["score"]?.doubleValue.map {
                .score(LLM.Answer.Score(value: $0, levels: levels, confidence: confidence))
            }
        case "refusal":
            return .refusal
        default:
            return .unknown(answer)
        }
    }
}

extension LLM.Answer.Score {
    /// Puts the probabilities of numbered levels in order, or leaves them out if a level is missing.
    init(value: Double, levels: [Int: Double], confidence: Double?) {
        let ordered = (0 ..< levels.count).compactMap { levels[$0] }
        self.init(value: value, probabilities: ordered.count == levels.count ? ordered : [], confidence: confidence)
    }
}
