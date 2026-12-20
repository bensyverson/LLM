//
//  MessagesCoder+ExactInput.swift
//  LLM
//
//  Sends a tool call's arguments as the model wrote them, where JSONValue would round their numbers.
//

import Foundation

extension MessagesCoder {
    /// Whether a call's arguments may hold a number with more digits than ``JSONValue`` keeps.
    static func isPrecise(_ arguments: String) -> Bool {
        arguments.contains(/[0-9][0-9.]{15}/)
    }

    /// Stands in for such arguments, which must be a JSON object, until the body is written.
    static func placeholder(for arguments: String) -> JSONValue {
        // Base64's slash would be escaped in the body.
        .string(marker + Data(strict(arguments)).base64EncodedString().replacing("/", with: "_"))
    }

    /// Replaces every placeholder in a body with the arguments it holds.
    static func restoringExactInput(in body: Data) -> Data {
        let opening = Data("\"\(marker)".utf8)
        var restored = Data()
        var rest = body[...]
        while let start = rest.range(of: opening), let end = rest[start.upperBound...].firstIndex(of: UInt8(ascii: "\"")) {
            let encoded = String(decoding: rest[start.upperBound ..< end], as: UTF8.self).replacing("_", with: "/")
            restored += rest[..<start.lowerBound]
            restored += Data(base64Encoded: encoded) ?? Data("{}".utf8)
            rest = rest[(end + 1)...]
        }
        return restored + rest
    }

    /// Random, so that no text in a request can be mistaken for a placeholder. It never leaves the process.
    private static let marker = "llm-exact-input-\(UUID().uuidString):"

    /// Leaves out what `JSONDecoder` forgives but JSON doesn't have: trailing commas and a byte order mark.
    private static func strict(_ arguments: String) -> [UInt8] {
        let byteOrderMark: [UInt8] = [0xEF, 0xBB, 0xBF]
        let bytes = Array(arguments.utf8)
        var output: [UInt8] = []
        output.reserveCapacity(bytes.count)
        var comma: Int?
        var isInString = false, isEscaped = false

        for byte in bytes.starts(with: byteOrderMark) ? bytes.dropFirst(byteOrderMark.count) : bytes[...] {
            if isInString {
                if isEscaped {
                    isEscaped = false
                } else if byte == UInt8(ascii: "\\") {
                    isEscaped = true
                } else if byte == UInt8(ascii: "\"") {
                    isInString = false
                }
            } else {
                switch byte {
                case UInt8(ascii: " "), UInt8(ascii: "\t"), UInt8(ascii: "\r"), UInt8(ascii: "\n"):
                    break
                case UInt8(ascii: ","):
                    comma = output.count
                case UInt8(ascii: "}"), UInt8(ascii: "]"):
                    if let comma {
                        output.remove(at: comma)
                    }
                    comma = nil
                default:
                    comma = nil
                    isInString = byte == UInt8(ascii: "\"")
                }
            }
            output.append(byte)
        }
        return output
    }
}
