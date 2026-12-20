//
//  Array+DroppingReasoning.swift
//  LLM
//

public extension [LLM.Message] {
    /// The history without any reasoning, or messages that held nothing else.
    ///
    /// Providers can tie reasoning to the exact history before it, and refuse a request that
    /// replays it after that history was edited. Dropping all of it makes the history valid
    /// again, at the cost of the model's earlier thoughts.
    func droppingReasoning() -> [LLM.Message] {
        compactMap { message in
            var message = message
            message.content.removeAll { block in
                if case .reasoning = block {
                    true
                } else {
                    false
                }
            }
            return message.content.isEmpty ? nil : message
        }
    }
}
