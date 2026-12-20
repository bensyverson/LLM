//
//  LLM+Audio.swift
//  LLM
//

import Foundation

public extension LLM {
    /// How audio is encoded. Providers differ in what they take and give.
    ///
    /// Use `AudioFormat(rawValue:)` for a format that isn't listed here.
    struct AudioFormat: RawRepresentable, Friendly {
        /// The format as providers spell it.
        public var rawValue: String

        /// Creates a format from a provider's own name for it.
        public init(rawValue: String) {
            self.rawValue = rawValue
        }

        /// A WAV file.
        public static let wav = AudioFormat(rawValue: "wav")
        /// An MP3 file.
        public static let mp3 = AudioFormat(rawValue: "mp3")
        /// Bare 16-bit little-endian samples, with no header. OpenAI's are mono, 24,000 a second.
        ///
        /// The only format that arrives piece by piece, and the only one OpenRouter gives.
        public static let pcm16 = AudioFormat(rawValue: "pcm16")
    }

    /// Asks for a spoken reply.
    struct AudioOutput: Friendly {
        /// The voice to speak in, by the provider's name for it, such as `alloy`.
        public var voice: String
        /// The format to reply in.
        public var format: AudioFormat

        /// Creates a request for a spoken reply.
        public init(voice: String, format: AudioFormat) {
            self.voice = voice
            self.format = format
        }
    }

    /// A spoken reply.
    struct AudioClip: Friendly {
        /// The sound, encoded as ``format`` says.
        public var data: Data
        /// How the sound is encoded.
        public var format: AudioFormat
        /// What is said, if the provider wrote it down.
        public var transcript: String?

        /// Creates a clip.
        public init(data: Data, format: AudioFormat, transcript: String? = nil) {
            self.data = data
            self.format = format
            self.transcript = transcript
        }
    }
}
