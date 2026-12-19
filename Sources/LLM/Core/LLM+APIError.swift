//
//  LLM+APIError.swift
//  LLM
//

import Foundation

extension LLM {
    /// A failed request, in the provider's own words where it gave any.
    struct APIError: Error, Friendly {
        enum Kind: String, Friendly {
            case rateLimited, overloaded, unauthorized, invalidRequest, contextLength,
                 unsupported, notFound, server, transport, malformedResponse, unknown
        }

        var kind: Kind
        var message: String
        /// The HTTP status, or `nil` if the error was raised locally or inside a successful reply.
        var status: Int?
        var providerCode: String?
        var requestID: String?
        var retryAfter: Duration?
        var body: String?

        /// Whether the same request might succeed later.
        var isRetryable: Bool {
            switch kind {
            case .rateLimited, .overloaded, .server, .transport: true
            default: false
            }
        }
    }
}

extension LLM.APIError {
    /// An unsuccessful HTTP reply.
    init(reply: HTTPReply, body: Data) {
        let reported = LLM.OpenAICompatibleAPI.ProviderErrorBody.find(in: body)
        let text = String(decoding: body, as: UTF8.self)
        self.init(
            kind: Kind(status: reply.status, code: reported?.code, message: reported?.message),
            message: reported?.message ?? (text.isEmpty ? "HTTP \(reply.status)" : String(text.prefix(500))),
            status: reply.status,
            providerCode: reported?.code,
            requestID: reply.requestID,
            retryAfter: reply["retry-after"].flatMap(Double.init).map { .seconds($0) },
            body: text,
        )
    }

    /// An error reported inside a successful HTTP reply.
    init(reported: LLM.OpenAICompatibleAPI.ProviderErrorBody, reply: HTTPReply) {
        self.init(
            kind: Kind(code: reported.code) ?? .unknown,
            message: reported.message,
            providerCode: reported.code,
            requestID: reply.requestID,
        )
    }
}

private extension LLM.APIError.Kind {
    init(status: Int, code: String?, message: String?) {
        // Anthropic has no code for this.
        if status == 400, message?.hasPrefix("prompt is too long") == true {
            self = .contextLength
            return
        }
        // A code says more than the status when both are known, as with a 400 for length.
        if let known = Self(code: code), status == 400 {
            self = known
            return
        }
        self = switch status {
        case 400, 413, 422: .invalidRequest
        case 401, 403: .unauthorized
        case 404: .notFound
        case 429: .rateLimited
        case 503, 529: .overloaded
        case 500...: .server
        default: .unknown
        }
    }

    init?(code: String?) {
        switch code {
        case "context_length_exceeded": self = .contextLength
        case "rate_limit_exceeded", "rate_limit_error": self = .rateLimited
        case "overloaded_error", "server_is_overloaded": self = .overloaded
        case "server_error", "api_error", "timeout_error": self = .server
        case "invalid_request_error", "invalid_prompt", "request_too_large": self = .invalidRequest
        case "authentication_error", "permission_error": self = .unauthorized
        case "not_found_error": self = .notFound
        default: return nil
        }
    }
}
