//
//  LLM+APIError.swift
//  LLM
//

import Foundation

public extension LLM {
    /// A failed request, in the provider's own words where it gave any.
    ///
    /// ``send(_:)``, ``stream(_:)``, ``decide(_:)``, ``models()`` and ``modelInfo(for:)`` report every failure this way,
    /// apart from cancellation, which is a `CancellationError`.
    struct APIError: Error, Friendly {
        /// What went wrong, in terms that don't depend on the provider.
        public enum Kind: String, Friendly {
            /// Too many requests or tokens. See ``APIError/retryAfter``.
            case rateLimited
            /// The provider is too busy.
            case overloaded
            /// The API key is missing, wrong or not allowed to do this.
            case unauthorized
            /// The provider refused the request as written.
            case invalidRequest
            /// The conversation is too long for the model.
            case contextLength
            /// The API has no way to do this, or ``Request/facts`` rule it out. Nothing was sent.
            case unsupported
            /// No such model or endpoint.
            case notFound
            /// The provider failed.
            case server
            /// The network failed, or the reply broke off.
            case transport
            /// The reply wasn't in the expected format.
            case malformedResponse
            /// Something else. See ``APIError/message``.
            case unknown
        }

        /// What went wrong.
        public var kind: Kind
        /// The provider's explanation, or the library's if the provider gave none.
        public var message: String
        /// The HTTP status, or `nil` if the error was raised locally or inside a successful reply.
        public var status: Int?
        /// The provider's own code for the error.
        public var providerCode: String?
        /// The provider's id for the request, for support and logs.
        public var requestID: String?
        /// How long the provider asks you to wait before trying again.
        public var retryAfter: Duration?
        /// The whole reply, for debugging.
        public var body: String?

        /// Creates an error, for tests and previews.
        public init(
            kind: Kind,
            message: String,
            status: Int? = nil,
            providerCode: String? = nil,
            requestID: String? = nil,
            retryAfter: Duration? = nil,
            body: String? = nil,
        ) {
            self.kind = kind
            self.message = message
            self.status = status
            self.providerCode = providerCode
            self.requestID = requestID
            self.retryAfter = retryAfter
            self.body = body
        }

        /// Whether the same request might succeed later.
        public var isRetryable: Bool {
            switch kind {
            // OpenAI reports an empty account like a rate limit, but waiting doesn't help.
            case .rateLimited: providerCode != "insufficient_quota"
            case .overloaded, .server, .transport: true
            default: false
            }
        }
    }
}

extension LLM.APIError: LocalizedError {
    /// The same as ``message``.
    public var errorDescription: String? {
        message
    }
}

extension LLM.APIError {
    /// An unsuccessful HTTP reply.
    init(reply: HTTPReply, body: Data) {
        let reported = LLM.OpenAICompatibleAPI.ProviderErrorBody.find(inFailure: body)
        let text = String(decoding: body, as: UTF8.self)
        self.init(
            kind: Kind(status: reply.status, code: reported?.code, type: reported?.type, message: reported?.message),
            message: Redirects.refusal(status: reply.status, location: reply["location"]) ?? reported?.message ?? (text.isEmpty ? "HTTP \(reply.status)" : String(text.prefix(500))),
            status: reply.status,
            providerCode: reported?.code,
            requestID: reply.requestID,
            retryAfter: reply["retry-after"].flatMap { Self.delay($0) },
            body: text,
        )
    }

    /// An error reported inside a successful HTTP reply.
    init(reported: LLM.OpenAICompatibleAPI.ProviderErrorBody, reply: HTTPReply) {
        let kind = Kind(code: reported.code) ?? Kind(code: reported.type) ?? .unknown
        let isTooLong = [.unknown, .invalidRequest].contains(kind) && Kind.describesLength(reported.message)
        self.init(
            kind: isTooLong ? .contextLength : kind,
            message: reported.message,
            providerCode: reported.code,
            requestID: reply.requestID,
        )
    }

    /// A successful HTTP reply that should have been a stream of events, but has none.
    init(insteadOfStream body: Data, reply: HTTPReply) {
        if let reported = LLM.OpenAICompatibleAPI.ProviderErrorBody.find(in: body) {
            self.init(reported: reported, reply: reply)
        } else {
            self.init(kind: .malformedResponse, message: "The reply isn't a stream of events.", requestID: reply.requestID)
        }
        self.body = String(decoding: body, as: UTF8.self)
    }

    /// Reads a `Retry-After` header, which holds either seconds or a date.
    private static func delay(_ header: String) -> Duration? {
        if let seconds = Double(header) {
            // Anything else is a mistake, and some of it would crash `Duration`.
            return (0 ... 1e9).contains(seconds) ? .seconds(seconds) : nil
        }
        let formatter = DateFormatter()
        formatter.locale = Locale(identifier: "en_US_POSIX")
        formatter.timeZone = TimeZone(secondsFromGMT: 0)
        formatter.dateFormat = "EEE, dd MMM yyyy HH:mm:ss zzz"
        return formatter.date(from: header).map { .seconds(max(0, $0.timeIntervalSinceNow)) }
    }
}

private extension LLM.APIError.Kind {
    init(status: Int, code: String?, type: String?, message: String?) {
        // Anthropic has no code for this, nor do OpenRouter and vLLM.
        if status == 400, let message, Self.describesLength(message) {
            self = .contextLength
            return
        }
        // A code says more than the status when both are known, as with a 400 for length.
        if status == 400, let known = Self(code: code) ?? Self(code: type) {
            self = known
            return
        }
        self = switch status {
        case 400, 413, 422: .invalidRequest
        case 401, 403: .unauthorized
        case 404: .notFound
        case 429: .rateLimited
        case 503, 529: .overloaded
        case 408, 500...: .server
        default: .unknown
        }
    }

    static func describesLength(_ message: String) -> Bool {
        message.hasPrefix("prompt is too long") || message.contains("maximum context length")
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
        default:
            // OpenRouter gives an HTTP status as the code of an error inside a successful reply.
            guard let status = code.flatMap(Int.init), (400 ..< 600).contains(status) else { return nil }
            self.init(status: status, code: nil, type: nil, message: nil)
        }
    }
}
