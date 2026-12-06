// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! Zero-copy, `#![no_std]`, allocation-free decoding of FIR filter artifacts.
//!
//! Accepts the file layouts produced by FIR design tools such as rePhase, REW, or a DAW
//! export, directly from a byte slice (for example `include_bytes!("filter.wav")`, a flash
//! partition, or a buffer read from an SD card):
//!
//! | Container | Encodings | Channels |
//! | :--- | :--- | :--- |
//! | RIFF/WAVE (`WAVE_FORMAT_PCM`, `WAVE_FORMAT_IEEE_FLOAT`, `WAVE_FORMAT_EXTENSIBLE`) | PCM `u8`, `i16`, `i24`, `i32`; IEEE `f32`, `f64` | any (interleaved) |
//! | Headerless raw binary (`.bin`, `.raw`, `.dbl`) | `f32`, `f64` (auto-detected) or explicit `i16`/`i24`/`i32`/`f32`/`f64` | explicit (default mono) |
//! | Text (`.txt`, `.csv`) | decimal numbers, one frame per line, columns = channels | any |
//!
//! All multi-byte values are little-endian (the RIFF and x86/ARM/RISC-V convention).
//!
//! Nothing is copied or allocated by [`Fir::parse`]; samples are decoded on demand into
//! caller-provided `&mut [f32]` (floating-point engines), `&mut [i16]` (Q1.15) or `&mut [i32]`
//! (Q1.31).
//!
//! ## Integer-only fixed-point path
//! Parsing ([`Fir::parse`] and friends), [`Fir::q15_headroom_shift`],
//! [`Fir::decode_q15`] and [`Fir::decode_q31`] execute **no floating-point
//! operation** for any container: IEEE samples are decomposed from their bits and text is
//! scaled with exact integer arithmetic (`crate::formats::numconv`), so FPU-less targets link neither
//! soft-float routines nor `core`'s decimal-to-float tables for them. Only
//! [`Fir::decode_f32`] and [`Fir::peak`] produce floating-point values; they are
//! linked only when called.
//!
//! Rounding into Q1.15 / Q1.31: IEEE and text sources round to nearest, ties to even
//! (IEEE Std 754-1985 §4.1, §5.4; ABNT NBR 5891:2014 §2.2–§2.4), exactly for text of any length.
//! Integer PCM sources keep their established round-half-away-from-zero rule (exact whenever
//! the destination is at least as wide as the source and no headroom shift is applied).
//!
//! ## Detection rules ([`Fir::parse`])
//! 1. `RIFF....WAVE` header → WAV (format tag and `SubFormat` GUID are validated).
//! 2. Printable ASCII containing numbers → text.
//! 3. Otherwise → headerless little-endian IEEE float, choosing `f32` or `f64` by a plausibility
//!    score (finite values with audio-range magnitudes). Any byte slice that is plausible as both
//!    `f32` and `f64` (whether its low 32-bit words are zero, like an exact `f64` Dirac, or
//!    non-zero, like `00 00 00 3F 00 00 00 3F` which reads as `f32 [0.5, 0.5]` and as
//!    `f64 [3.0517585287270776e-5]`) is refused as [`FirError::AmbiguousRaw`] by
//!    [`Fir::parse`] and [`Fir::parse_raw_float_auto`], never guessed. Callers
//!    that want a tie-breaking bias can use [`Fir::parse_raw_float_with_policy`] with
//!    [`RawFloatPolicy`]; raw integer files or known encodings should be opened with
//!    [`Fir::parse_raw`].
//!
//! rePhase's export dialog is not formally documented; the container/encoding matrix above
//! covers the formats it is known to write (IEEE 32/64-bit and PCM 16/24/32-bit WAV, mono or
//! stereo, raw 32/64-bit float `.bin`, and text), and every path is tested against synthetic
//! fixtures generated in `tests/artifact_formats.rs`.

mod decode;
mod error;
mod raw;
mod text;
mod wav;

pub use error::FirError;

use crate::formats::numconv::Decimal;
use text::looks_like_text;

/// Sample encoding of a binary FIR artifact (always little-endian).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SampleEncoding {
    /// Unsigned 8-bit PCM with offset `128` (WAV only).
    PcmU8,
    /// Signed 16-bit PCM (`Q1.15`).
    PcmI16,
    /// Signed 24-bit PCM packed in 3 bytes (`Q1.23`).
    PcmI24,
    /// Signed 32-bit PCM (`Q1.31`).
    PcmI32,
    /// IEEE-754 binary32.
    F32,
    /// IEEE-754 binary64.
    F64,
}

impl SampleEncoding {
    /// Bytes per sample.
    #[inline]
    pub const fn bytes(self) -> usize {
        match self {
            Self::PcmU8 => 1,
            Self::PcmI16 => 2,
            Self::PcmI24 => 3,
            Self::PcmI32 | Self::F32 => 4,
            Self::F64 => 8,
        }
    }

    /// `true` for IEEE floating-point encodings.
    #[inline]
    pub const fn is_float(self) -> bool {
        matches!(self, Self::F32 | Self::F64)
    }
}

/// Policy for classifying a headerless raw float binary when both `f32` and `f64` readings pass
/// the plausibility check.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RawFloatPolicy {
    /// Refuse any ambiguous raw binary with [`FirError::AmbiguousRaw`]. Used by
    /// [`Fir::parse`] and [`Fir::parse_raw_float_auto`].
    Strict,
    /// Prefer little-endian `f32` when both `f32` and `f64` are plausible (rePhase `.bin`
    /// convention).
    PreferF32,
    /// Prefer little-endian `f64` when both `f32` and `f64` are plausible.
    PreferF64,
}

/// Container the artifact was parsed from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Container {
    /// RIFF/WAVE file.
    Wav,
    /// Headerless binary.
    Raw,
    /// Numeric text.
    Text,
}

#[derive(Clone, Copy, Debug)]
pub(super) enum Payload<'a> {
    Binary(&'a [u8], SampleEncoding),
    Text(&'a str),
}

/// A parsed, borrowed view of a FIR artifact. Parsing never copies or allocates.
#[derive(Clone, Copy, Debug)]
pub struct Fir<'a> {
    pub(super) payload: Payload<'a>,
    pub(super) container: Container,
    pub(super) channels: usize,
    pub(super) frames: usize,
    pub(super) sample_rate: Option<u32>,
}

/// One undecoded sample, kept exact in its source representation so the fixed-point paths
/// need no FPU.
#[derive(Clone, Copy)]
pub(super) enum Sample<'a> {
    /// Signed integer with `frac_bits` fractional bits (value = `v / 2^frac_bits`).
    Int { v: i32, frac_bits: u32 },
    /// IEEE 754 binary32 bit pattern.
    F32(u32),
    /// IEEE 754 binary64 bit pattern.
    F64(u64),
    /// Validated decimal text token.
    Text(Decimal<'a>),
}

impl<'a> Fir<'a> {
    /// Detects the container automatically (WAV → text → raw float) and returns a view.
    pub fn parse(bytes: &'a [u8]) -> Result<Self, FirError> {
        if bytes.is_empty() {
            return Err(FirError::Empty);
        }
        if bytes.len() >= 12 && &bytes[0..4] == b"RIFF" && &bytes[8..12] == b"WAVE" {
            return Self::parse_wav(bytes);
        }
        if looks_like_text(bytes)
            && let Ok(text) = core::str::from_utf8(bytes)
        {
            return Self::parse_text(text);
        }
        Self::parse_raw_float_auto(bytes)
    }

    /// Container the artifact was parsed from.
    #[inline]
    pub const fn container(&self) -> Container {
        self.container
    }

    /// Binary sample encoding (`None` for text).
    #[inline]
    pub const fn encoding(&self) -> Option<SampleEncoding> {
        match self.payload {
            Payload::Binary(_, e) => Some(e),
            Payload::Text(_) => None,
        }
    }

    /// Number of interleaved channels (1 = mono, 2 = stereo).
    #[inline]
    pub const fn channels(&self) -> usize {
        self.channels
    }

    /// Number of frames, i.e. FIR taps per channel.
    #[inline]
    pub const fn frames(&self) -> usize {
        self.frames
    }

    /// Sample rate from the WAV header (`None` for raw and text).
    #[inline]
    pub const fn sample_rate(&self) -> Option<u32> {
        self.sample_rate
    }
}
