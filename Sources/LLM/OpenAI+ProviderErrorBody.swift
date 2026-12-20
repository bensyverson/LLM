//
//  OpenAI+ProviderErrorBody.swift
//  LLM
//

import Foundation

extension LLM.OpenAICompatibleAPI {
    /// An error a provider reported in a JSON body, in any of the shapes seen so far:
    /// `{"error": {"code" or "type", "message"}}`, `{"error": "message"}`,
    /// or `{"object": "error", "message": …}`.
    struct ProviderErrorBody: Friendly {
        /// The provider's code, or else its type.
        let code: String?
        /// The kind of error, which can be familiar when the code isn't.
        let type: String?
        let message: String

        var asOpenAIError: OpenAIError {
            .providerError(code: code, message: message)
        }

        /// Returns the error a JSON value reports, or `nil` if it reports none.
        init?(reportedBy value: JSONValue) {
            guard case let .object(body) = value else { return nil }
            let details: JSONValue
            if let error = body["error"] {
                details = error
            } else if body["object"] == .string("error") || body["type"] == .string("error") {
                details = value
            } else {
                return nil
            }

            switch details {
            case let .string(text) where !text.isEmpty:
                code = nil
                type = nil
                message = text
            case let .object(fields) where !fields.isEmpty:
                type = Self.text(fields["type"])
                code = Self.text(fields["code"]) ?? type
                message = Self.text(fields["message"]) ?? Self.json(details)
            default:
                return nil // null or empty: some servers always include the field
            }
        }

        /// Returns the error a response body reports, or `nil` if it reports none.
        static func find(in data: Data) -> ProviderErrorBody? {
            guard let value = try? JSONDecoder().decode(JSONValue.self, from: data) else { return nil }
            return ProviderErrorBody(reportedBy: value)
        }

        /// Returns the error the body of a failed request reports, or `nil` if it reports none.
        ///
        /// This also reads shapes that would prove nothing in a successful reply: `{"message": …}`, and
        /// `{"detail": …}` with a text, an object with a message, or a list naming each bad member.
        static func find(inFailure data: Data) -> ProviderErrorBody? {
            guard let value = try? JSONDecoder().decode(JSONValue.self, from: data) else { return nil }
            if let reported = ProviderErrorBody(reportedBy: value) {
                return reported
            }
            let detail = value["detail"]
            let problems = detail?.arrayValue?.compactMap { problem -> String? in
                guard let message = problem["msg"]?.stringValue else { return nil }
                let place = problem["loc"]?.arrayValue?.compactMap(text).joined(separator: ".") ?? ""
                return place.isEmpty ? message : "\(place): \(message)"
            }
            let message = detail?.stringValue ?? detail?["message"]?.stringValue ?? problems?.joined(separator: "; ")
                ?? value["message"]?.stringValue
            return message.flatMap { $0.isEmpty ? nil : ProviderErrorBody(code: nil, message: $0) }
        }

        private init(code: String?, message: String) {
            self.code = code
            type = nil
            self.message = message
        }

        private static func text(_ value: JSONValue?) -> String? {
            switch value {
            case let .string(text): text
            case let .integer(number): String(number)
            default: nil
            }
        }

        private static func json(_ value: JSONValue) -> String {
            (try? JSONEncoder().encode(value)).map { String(decoding: $0, as: UTF8.self) } ?? "Unknown error"
        }
    }
}
