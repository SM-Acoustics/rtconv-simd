// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! Headerless raw binary parsers and FPU-free `f32`/`f64` plausibility classifier for [`Fir`].

use super::decode::read_sample;
use super::{Container, Fir, FirError, Payload, RawFloatPolicy, Sample, SampleEncoding};

const F32_PLAUSIBLE_MIN_BITS: u32 = {
    let t = 1e-15f64 as f32;
    if (t as f64) < 1e-15 {
        t.to_bits() + 1
    } else {
        t.to_bits()
    }
};
const F32_PLAUSIBLE_MAX_BITS: u32 = 1e4f32.to_bits();
const F64_PLAUSIBLE_MIN_BITS: u64 = 1e-15f64.to_bits();
const F64_PLAUSIBLE_MAX_BITS: u64 = 1e4f64.to_bits();

fn raw_float_score(bytes: &[u8], enc: SampleEncoding) -> (usize, usize) {
    let w = enc.bytes();
    let mut implausible = 0usize;
    let mut nonzero = 0usize;
    for chunk in bytes.chunks_exact(w) {
        let (zero, plausible) = match read_sample(chunk, enc) {
            Sample::F32(b) => {
                let a = b & 0x7FFF_FFFF;
                (
                    a == 0,
                    (F32_PLAUSIBLE_MIN_BITS..=F32_PLAUSIBLE_MAX_BITS).contains(&a),
                )
            }
            Sample::F64(b) => {
                let a = b & 0x7FFF_FFFF_FFFF_FFFF;
                (
                    a == 0,
                    (F64_PLAUSIBLE_MIN_BITS..=F64_PLAUSIBLE_MAX_BITS).contains(&a),
                )
            }
            _ => (false, false),
        };
        if zero {
            continue;
        }
        nonzero += 1;
        if !plausible {
            implausible += 1;
        }
    }
    (implausible, nonzero)
}

impl<'a> Fir<'a> {
    /// Parses a headerless little-endian binary with an explicit encoding and interleaved
    /// channel count (`1` for the mono `.bin` files written by rePhase).
    pub fn parse_raw(
        bytes: &'a [u8],
        encoding: SampleEncoding,
        channels: usize,
    ) -> Result<Self, FirError> {
        if channels == 0 {
            return Err(FirError::InvalidChannelCount);
        }
        if bytes.is_empty() {
            return Err(FirError::Empty);
        }
        let frame_bytes = channels
            .checked_mul(encoding.bytes())
            .ok_or(FirError::InvalidChannelCount)?;
        if !bytes.len().is_multiple_of(frame_bytes) {
            return Err(FirError::MisalignedRaw {
                frame_bytes,
                len: bytes.len(),
            });
        }
        Ok(Self {
            payload: Payload::Binary(bytes, encoding),
            container: Container::Raw,
            channels,
            frames: bytes.len() / frame_bytes,
            sample_rate: None,
        })
    }

    /// Classifies a headerless mono binary as little-endian `f32` or `f64` under
    /// [`RawFloatPolicy::Strict`].
    pub fn parse_raw_float_auto(bytes: &'a [u8]) -> Result<Self, FirError> {
        Self::parse_raw_float_with_policy(bytes, RawFloatPolicy::Strict)
    }

    /// Classifies a headerless mono binary as little-endian `f32` or `f64`, resolving ties
    /// (`f32` and `f64` both plausible) according to `policy`.
    pub fn parse_raw_float_with_policy(
        bytes: &'a [u8],
        policy: RawFloatPolicy,
    ) -> Result<Self, FirError> {
        let fits = |enc: SampleEncoding| -> bool {
            if !bytes.len().is_multiple_of(enc.bytes()) {
                return false;
            }
            let (bad, nonzero) = raw_float_score(bytes, enc);
            nonzero > 0 && bad * 100 <= nonzero
        };
        let f32_ok = fits(SampleEncoding::F32);
        let f64_ok = fits(SampleEncoding::F64);
        let enc = match (f32_ok, f64_ok) {
            (true, false) => SampleEncoding::F32,
            (false, true) => SampleEncoding::F64,
            (true, true) => match policy {
                RawFloatPolicy::Strict => return Err(FirError::AmbiguousRaw),
                RawFloatPolicy::PreferF32 => SampleEncoding::F32,
                RawFloatPolicy::PreferF64 => SampleEncoding::F64,
            },
            (false, false) => return Err(FirError::UnrecognizedBinary),
        };
        Self::parse_raw(bytes, enc, 1)
    }
}
