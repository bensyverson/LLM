//
//  OrderedJSON.swift
//  LLM
//

import Foundation

/// JSON whose members stay in the order they are written.
///
/// `JSONEncoder` either sorts members or leaves their order to chance, and the order of the
/// options in a question can change a model's answer.
indirect enum OrderedJSON {
    /// Any other JSON, with its members sorted.
    case value(JSONValue)
    case object([(String, OrderedJSON)])
    case array([OrderedJSON])

    static func string(_ text: String) -> OrderedJSON {
        .value(.string(text))
    }

    func data() throws -> Data {
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys, .withoutEscapingSlashes]
        var data = Data()
        try write(to: &data, with: encoder)
        return data
    }

    private func write(to data: inout Data, with encoder: JSONEncoder) throws {
        switch self {
        case let .value(value):
            try data.append(encoder.encode(value))
        case let .object(members):
            data.append(UInt8(ascii: "{"))
            for (index, (name, value)) in members.enumerated() {
                if index > 0 {
                    data.append(UInt8(ascii: ","))
                }
                try data.append(encoder.encode(name))
                data.append(UInt8(ascii: ":"))
                try value.write(to: &data, with: encoder)
            }
            data.append(UInt8(ascii: "}"))
        case let .array(elements):
            data.append(UInt8(ascii: "["))
            for (index, element) in elements.enumerated() {
                if index > 0 {
                    data.append(UInt8(ascii: ","))
                }
                try element.write(to: &data, with: encoder)
            }
            data.append(UInt8(ascii: "]"))
        }
    }
}
