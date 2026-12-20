//
//  OpenAIDecisionCoder.swift
//  LLM
//

import Foundation

/// OpenAI's Decisions API, which has the same questions as System One and writes them as arrays.
enum OpenAIDecisionCoder: DecisionCoder {
    static let path = "v1/decisions"

    static func body(for request: LLM.DecisionRequest) throws -> Data {
        try OrderedJSON.object([
            ("model", .string(request.model.rawValue)),
            ("input", input(request.state)),
            ("questions", .array(request.questions.map(question))),
        ]).data()
    }

    /// Anything but these shapes is a 400. Rewriting the rest to fit would change what the model
    /// reads, so that is left to the caller.
    private static func input(_ state: JSONValue) throws -> OrderedJSON {
        switch state {
        case .string:
            return .value(state)
        case .object:
            break
        case let .array(elements) where elements.allSatisfy { $0.objectValue != nil }:
            break
        default:
            throw LLM.APIError(
                kind: .unsupported,
                message: "OpenAI takes a decision's state as text, an object or an array of objects. "
                    + "Send anything else as text, or inside an object whose member names say what it is.",
            )
        }
        return .array([.object([
            ("type", .string("message")), ("role", .string("user")),
            ("content", .array([.object([("type", .string("input_json")), ("data", .value(state))])])),
        ])])
    }

    private static func question(_ question: LLM.Question) -> OrderedJSON {
        func members(_ type: String, _ instructions: String) -> [(String, OrderedJSON)] {
            [("type", .string(type)), ("name", .string(question.id)), ("instructions", .string(instructions))]
        }
        switch question.kind {
        case let .predicate(instructions, whenTrue, whenFalse):
            // There is no member for these. Goodall measured several spellings, and this one gives
            // the same answers as OpenRouter does for the same question, so don't change it lightly.
            let criteria = [whenTrue.map { "True: \($0)" }, whenFalse.map { "False: \($0)" }].compactMap(\.self)
            let folded = criteria.isEmpty ? instructions : instructions + "\n\n" + criteria.joined(separator: "\n")
            return .object(members("predicate", folded))
        case let .choice(instructions, options):
            return .object(members("choice", instructions) + [("choices", .array(options.map { option in
                .object([("value", .string(option.key))] + (option.description.map { [("description", .string($0))] } ?? []))
            }))])
        case let .score(instructions, levels):
            return .object(members("score", instructions) + [("levels", .array(levels.map { .object([("label", .string($0))]) }))])
        }
    }

    static func answer(to id: String, in answers: JSONValue) -> JSONValue? {
        answers.arrayValue?.first { $0["name"]?.stringValue == id }
    }

    static func value(of answer: JSONValue) -> LLM.Answer.Value? {
        let probabilities = answer["probabilities"]?.arrayValue ?? []
        let confidence = answer["confidence"]?.doubleValue
        switch answer["type"]?.stringValue {
        case "predicate":
            return answer["probability"]?.doubleValue.map { .probability($0) }
        case "choice":
            let options = probabilities.compactMap { entry -> (String, Double)? in
                guard let key = entry["value"]?.stringValue, let probability = entry["probability"]?.doubleValue else { return nil }
                return (key, probability)
            }
            return answer["choice"]?.stringValue.map {
                .choice(LLM.Answer.Choice(
                    key: $0, probabilities: Dictionary(options) { first, _ in first }, confidence: confidence,
                ))
            }
        case "score":
            let levels = probabilities.compactMap { entry -> (Int, Double)? in
                guard let level = entry["value"]?.intValue, let probability = entry["probability"]?.doubleValue else { return nil }
                return (level, probability)
            }
            return answer["score"]?.doubleValue.map {
                .score(LLM.Answer.Score(value: $0, levels: Dictionary(levels) { first, _ in first }, confidence: confidence))
            }
        case "refusal":
            return .refusal
        default:
            return .unknown(answer)
        }
    }
}
