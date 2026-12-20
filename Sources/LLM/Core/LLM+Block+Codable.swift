//
//  LLM+Block+Codable.swift
//  LLM
//
//  A stable, type-tagged form, so stored conversations outlive changes to the enum.
//

import Foundation

extension LLM.Block: Codable {
    private enum Kind: String, Codable {
        case text, image, document, audio, toolCall, toolResult, reasoning, opaque
    }

    private enum CodingKeys: String, CodingKey {
        case type, text, phase, data, mediaType, title, format, toolCall, toolResult, replay, opaque
    }

    /// Keeps a block from a newer version of the library as ``LLM/Block/unrecognized(_:)``. A damaged one still throws.
    public init(from decoder: Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        guard let kind = try Kind(rawValue: container.decode(String.self, forKey: .type)),
              !Self.namesUnknownWire(container, forKey: kind == .opaque ? .opaque : .replay)
        else {
            self = try .unrecognized(JSONValue(from: decoder))
            return
        }
        switch kind {
        case .text:
            self = try .text(
                container.decode(String.self, forKey: .text),
                phase: container.decodeIfPresent(LLM.Phase.self, forKey: .phase),
            )
        case .image:
            self = try .image(
                data: container.decode(Data.self, forKey: .data),
                mediaType: container.decode(String.self, forKey: .mediaType),
            )
        case .document:
            self = try .document(
                data: container.decode(Data.self, forKey: .data),
                mediaType: container.decode(String.self, forKey: .mediaType),
                title: container.decodeIfPresent(String.self, forKey: .title),
            )
        case .audio:
            self = try .audio(
                data: container.decode(Data.self, forKey: .data),
                format: container.decode(LLM.AudioFormat.self, forKey: .format),
            )
        case .toolCall:
            self = try .toolCall(container.decode(LLM.OpenAICompatibleAPI.ToolCall.self, forKey: .toolCall))
        case .toolResult:
            self = try .toolResult(container.decode(LLM.ToolResult.self, forKey: .toolResult))
        case .reasoning:
            self = try .reasoning(
                text: container.decode(String.self, forKey: .text),
                replay: container.decodeIfPresent(LLM.Opaque.self, forKey: .replay),
            )
        case .opaque:
            self = try .opaque(container.decode(LLM.Opaque.self, forKey: .opaque))
        }
    }

    private enum OpaqueKeys: String, CodingKey {
        case wire
    }

    private static func namesUnknownWire(_ container: KeyedDecodingContainer<CodingKeys>, forKey key: CodingKeys) -> Bool {
        let opaque = try? container.nestedContainer(keyedBy: OpaqueKeys.self, forKey: key)
        guard let wire = try? opaque?.decode(String.self, forKey: .wire) else { return false }
        return LLM.Wire(rawValue: wire) == nil
    }

    public func encode(to encoder: Encoder) throws {
        // This has to come first, because asking for a container settles the shape.
        if case let .unrecognized(json) = self {
            return try json.encode(to: encoder)
        }
        var container = encoder.container(keyedBy: CodingKeys.self)
        switch self {
        case let .text(text, phase):
            try container.encode(Kind.text, forKey: .type)
            try container.encode(text, forKey: .text)
            try container.encodeIfPresent(phase, forKey: .phase)
        case let .image(data, mediaType):
            try container.encode(Kind.image, forKey: .type)
            try container.encode(data, forKey: .data)
            try container.encode(mediaType, forKey: .mediaType)
        case let .document(data, mediaType, title):
            try container.encode(Kind.document, forKey: .type)
            try container.encode(data, forKey: .data)
            try container.encode(mediaType, forKey: .mediaType)
            try container.encodeIfPresent(title, forKey: .title)
        case let .audio(data, format):
            try container.encode(Kind.audio, forKey: .type)
            try container.encode(data, forKey: .data)
            try container.encode(format, forKey: .format)
        case let .toolCall(call):
            try container.encode(Kind.toolCall, forKey: .type)
            try container.encode(call, forKey: .toolCall)
        case let .toolResult(result):
            try container.encode(Kind.toolResult, forKey: .type)
            try container.encode(result, forKey: .toolResult)
        case let .reasoning(text, replay):
            try container.encode(Kind.reasoning, forKey: .type)
            try container.encode(text, forKey: .text)
            try container.encodeIfPresent(replay, forKey: .replay)
        case let .opaque(opaque):
            try container.encode(Kind.opaque, forKey: .type)
            try container.encode(opaque, forKey: .opaque)
        case .unrecognized:
            break
        }
    }
}
