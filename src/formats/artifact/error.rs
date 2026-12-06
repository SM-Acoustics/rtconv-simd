// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! Error type returned when parsing or decoding a FIR filter artifact.

use core::fmt;

/// Errors produced while parsing or decoding a FIR artifact.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FirError {
    /// The byte slice is empty or ends before a required header field or chunk.
    Truncated,
    /// The RIFF/WAVE structure is malformed (missing `fmt ` or `data`, bad block alignment).
    MalformedWav,
    /// The WAV format tag / bit depth combination is not supported.
    UnsupportedWavFormat {
        /// `wFormatTag` (or the `SubFormat` code for `WAVE_FORMAT_EXTENSIBLE`).
        format_tag: u16,
        /// `wBitsPerSample`.
        bits_per_sample: u16,
    },
    /// The artifact contains no samples.
    Empty,
    /// A headerless binary could not be classified as `f32` or `f64` with confidence (this
    /// includes all-zero bytes, which carry no evidence of the encoding or of the length).
    UnrecognizedBinary,
    /// A headerless binary is plausible both as `f32` and as `f64` and the bytes do not say which
    /// (for example `f32` `[0.0, 1.0]` is `f64` `0.0078125`, and `f32` `[0.5, 0.5]` is `f64`
    /// `3.0517585287270776e-5`). Open it with [`super::Fir::parse_raw`] (explicit encoding) or
    /// [`super::Fir::parse_raw_float_with_policy`] (explicit tie-breaking policy).
    AmbiguousRaw,
    /// The byte length is not a multiple of the frame size for the requested raw layout.
    MisalignedRaw {
        /// Bytes per frame (`channels * bytes_per_sample`).
        frame_bytes: usize,
        /// Total byte length provided.
        len: usize,
    },
    /// A text line could not be parsed, or has a different column count than the first line.
    InvalidText {
        /// 1-based line number.
        line: usize,
    },
    /// Requested channel does not exist.
    ChannelOutOfRange {
        /// Requested channel index.
        channel: usize,
        /// Channels present in the artifact.
        channels: usize,
    },
    /// Output slice is shorter than the number of frames.
    OutputTooSmall {
        /// Frames that must be written.
        required: usize,
        /// Length of the provided output slice.
        provided: usize,
    },
    /// A floating-point sample is `NaN` or infinite.
    NonFiniteSample {
        /// Frame index of the first non-finite sample.
        frame: usize,
    },
    /// Zero channels requested for a raw layout.
    InvalidChannelCount,
}

impl fmt::Display for FirError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Truncated => write!(f, "FIR artifact is truncated"),
            Self::MalformedWav => write!(f, "malformed RIFF/WAVE structure"),
            Self::UnsupportedWavFormat {
                format_tag,
                bits_per_sample,
            } => write!(
                f,
                "unsupported WAV format tag {format_tag:#06x} with {bits_per_sample} bits per sample"
            ),
            Self::Empty => write!(f, "FIR artifact contains no samples"),
            Self::UnrecognizedBinary => {
                write!(
                    f,
                    "headerless binary is not recognizable as f32 or f64 data"
                )
            }
            Self::AmbiguousRaw => write!(
                f,
                "headerless binary is valid as both f32 and f64; open it with an explicit encoding"
            ),
            Self::MisalignedRaw { frame_bytes, len } => write!(
                f,
                "raw length {len} is not a multiple of the {frame_bytes}-byte frame size"
            ),
            Self::InvalidText { line } => write!(f, "invalid numeric text at line {line}"),
            Self::ChannelOutOfRange { channel, channels } => {
                write!(f, "channel {channel} out of range ({channels} channels)")
            }
            Self::OutputTooSmall { required, provided } => write!(
                f,
                "output too small: {required} frames required, {provided} provided"
            ),
            Self::NonFiniteSample { frame } => write!(f, "non-finite sample at frame {frame}"),
            Self::InvalidChannelCount => write!(
                f,
                "channel count must be at least 1 and small enough for a frame to fit in memory"
            ),
        }
    }
}

impl core::error::Error for FirError {}
