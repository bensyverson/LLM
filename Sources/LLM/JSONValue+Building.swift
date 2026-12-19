//
//  JSONValue+Building.swift
//  LLM
//

import Foundation

extension JSONValue {
    /// Represents any encodable value as JSON.
    init(encoding value: some Encodable) throws {
        self = try JSONDecoder().decode(JSONValue.self, from: JSONEncoder().encode(value))
    }

    var objectValue: [String: JSONValue]? {
        if case let .object(members) = self {
            members
        } else {
            nil
        }
    }

    var arrayValue: [JSONValue]? {
        if case let .array(elements) = self {
            elements
        } else {
            nil
        }
    }

    /// A member of an object, or `nil` if this isn't an object or has no such member.
    subscript(key: String) -> JSONValue? {
        objectValue?[key]
    }
}
