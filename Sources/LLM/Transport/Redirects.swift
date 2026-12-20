//
//  Redirects.swift
//  LLM
//

import Foundation

/// Decides which redirects are followed.
///
/// A request holds the API key and the user's messages, so it only ever goes to the server it was meant for.
enum Redirects {
    /// Whether a redirect stays on the same host and port, and is as secure as before.
    ///
    /// Moving from http to https on their usual ports counts as the same server.
    static func allow(from origin: URL, to target: URL) -> Bool {
        guard let scheme = target.scheme?.lowercased(), scheme == "https" || scheme == "http",
              scheme == "https" || origin.scheme?.lowercased() == "http",
              let host = origin.host()?.lowercased(), host == target.host()?.lowercased()
        else { return false }
        let ports = (port(of: origin), port(of: target))
        return ports.0 == ports.1 || (ports == (80, 443) && scheme == "https")
    }

    private static func port(of url: URL) -> Int {
        url.port ?? (url.scheme?.lowercased() == "https" ? 443 : 80)
    }

    /// What to tell the caller about a reply that is a redirect, or `nil` if it isn't one.
    static func refusal(status: Int, location: String?) -> String? {
        guard (300 ..< 400).contains(status), let location else { return nil }
        return "The server redirects to \(location). Requests hold your key and messages, so they are never sent on to another server."
    }
}

#if !canImport(AsyncHTTPClient)
    /// Follows a URLSession task's redirects within the same server. Any other is returned as the reply.
    final class RedirectGuard: NSObject, URLSessionTaskDelegate {
        func urlSession(
            _: URLSession, task: URLSessionTask, willPerformHTTPRedirection response: HTTPURLResponse,
            newRequest request: URLRequest, completionHandler: @escaping @Sendable (URLRequest?) -> Void,
        ) {
            guard let origin = response.url, let target = request.url, Redirects.allow(from: origin, to: target) else {
                return completionHandler(nil)
            }
            // Foundation can drop the key, even when the server is the same.
            var request = request
            for name in ["Authorization", "x-api-key"] {
                if let value = task.originalRequest?.value(forHTTPHeaderField: name) {
                    request.setValue(value, forHTTPHeaderField: name)
                }
            }
            completionHandler(request)
        }
    }
#endif
