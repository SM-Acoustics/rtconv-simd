// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! Sample decoders (`f32`, `q31`, `q15`), headroom analysis, and visitor helpers for [`Fir`].

use super::text::{for_each_token, is_data_line};
use super::{Fir, FirError, Payload, Sample, SampleEncoding};
use crate::formats::numconv::{
    Decimal, Ieee, dyadic_floor, ieee_exceeds_q15_headroom, ieee_to_fixed_rne,
};

#[inline]
pub(super) fn read_sample(bytes: &[u8], enc: SampleEncoding) -> Sample<'static> {
    match enc {
        SampleEncoding::PcmU8 => Sample::Int {
            v: bytes[0] as i32 - 128,
            frac_bits: 7,
        },
        SampleEncoding::PcmI16 => Sample::Int {
            v: i16::from_le_bytes([bytes[0], bytes[1]]) as i32,
            frac_bits: 15,
        },
        SampleEncoding::PcmI24 => Sample::Int {
            v: i32::from_le_bytes([0, bytes[0], bytes[1], bytes[2]]) >> 8,
            frac_bits: 23,
        },
        SampleEncoding::PcmI32 => Sample::Int {
            v: i32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]),
            frac_bits: 31,
        },
        SampleEncoding::F32 => {
            Sample::F32(u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]))
        }
        SampleEncoding::F64 => Sample::F64(u64::from_le_bytes([
            bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], bytes[6], bytes[7],
        ])),
    }
}

fn decimal_to_f64(d: &Decimal<'_>) -> f64 {
    let tok = d.token();
    let mut buf = [0u8; 64];
    let text = if tok.contains(&b',') {
        let n = tok.len().min(buf.len());
        for (dst, &src) in buf.iter_mut().zip(&tok[..n]) {
            *dst = if src == b',' { b'.' } else { src };
        }
        core::str::from_utf8(&buf[..n])
    } else {
        core::str::from_utf8(tok)
    };
    match text.map(str::parse::<f64>) {
        Ok(Ok(v)) => v,
        _ => f64::NAN,
    }
}

#[inline]
fn round_shift_i64(v: i64, shift: u32) -> i64 {
    if shift == 0 {
        return v;
    }
    let half = 1i64 << (shift - 1);
    if v >= 0 {
        (v + half) >> shift
    } else {
        -((-v + half) >> shift)
    }
}

impl Sample<'_> {
    #[inline]
    fn to_f64(self) -> f64 {
        match self {
            Self::Int { v, frac_bits } => v as f64 / (1u64 << frac_bits) as f64,
            Self::F32(b) => f32::from_bits(b) as f64,
            Self::F64(b) => f64::from_bits(b),
            Self::Text(d) => decimal_to_f64(&d),
        }
    }

    #[inline]
    fn to_fixed(self, frac: u32, shift: u32, min: i64, max: i64) -> Option<(i64, bool)> {
        let shift = shift.min(31);
        let k = frac as i32 - shift as i32;
        match self {
            Self::Int { v, frac_bits } => {
                let v = v as i64;
                let q = if frac_bits <= frac {
                    round_shift_i64(v << (frac - frac_bits), shift)
                } else {
                    round_shift_i64(v, frac_bits - frac + shift)
                };
                let c = q.clamp(min, max);
                Some((c, c != q))
            }
            Self::F32(b) => ieee_to_fixed_rne(Ieee::from_f32_bits(b), k, min, max),
            Self::F64(b) => ieee_to_fixed_rne(Ieee::from_f64_bits(b), k, min, max),
            Self::Text(d) => d.to_fixed_rne(k, min, max),
        }
    }

    #[inline]
    fn is_non_finite(self) -> bool {
        match self {
            Self::Int { .. } => false,
            Self::F32(b) => matches!(Ieee::from_f32_bits(b), Ieee::NonFinite { .. }),
            Self::F64(b) => matches!(Ieee::from_f64_bits(b), Ieee::NonFinite { .. }),
            Self::Text(d) => d.is_non_finite(),
        }
    }

    #[inline]
    fn exceeds_q15_headroom(self, shift: u32) -> bool {
        match self {
            Self::Int { v, frac_bits } => {
                let mag = (v as i64).unsigned_abs();
                let e = 15 - frac_bits as i32 - shift as i32;
                let (fl, inexact) = dyadic_floor(mag, e);
                fl > 32767 || (fl == 32767 && inexact)
            }
            Self::F32(b) => ieee_exceeds_q15_headroom(Ieee::from_f32_bits(b), shift),
            Self::F64(b) => ieee_exceeds_q15_headroom(Ieee::from_f64_bits(b), shift),
            Self::Text(d) => d.exceeds_q15_headroom(shift),
        }
    }
}

impl<'a> Fir<'a> {
    fn check_channel(&self, channel: usize) -> Result<(), FirError> {
        if channel >= self.channels {
            Err(FirError::ChannelOutOfRange {
                channel,
                channels: self.channels,
            })
        } else {
            Ok(())
        }
    }

    fn visit<F: FnMut(usize, Sample<'a>) -> Result<(), FirError>>(
        &self,
        channel: usize,
        mut f: F,
    ) -> Result<(), FirError> {
        self.check_channel(channel)?;
        match self.payload {
            Payload::Binary(bytes, enc) => {
                let w = enc.bytes();
                let stride = w * self.channels;
                for (frame, chunk) in bytes.chunks_exact(stride).enumerate() {
                    f(
                        frame,
                        read_sample(&chunk[channel * w..channel * w + w], enc),
                    )?;
                }
            }
            Payload::Text(text) => {
                let mut frame = 0usize;
                for (idx, line) in text.lines().enumerate() {
                    if !is_data_line(line) {
                        continue;
                    }
                    let mut col = 0usize;
                    let mut value = None;
                    for_each_token(line, |tok| {
                        if col == channel {
                            value = Decimal::parse(tok.as_bytes());
                            return false;
                        }
                        col += 1;
                        true
                    });
                    let v = value.ok_or(FirError::InvalidText { line: idx + 1 })?;
                    f(frame, Sample::Text(v))?;
                    frame += 1;
                }
            }
        }
        Ok(())
    }

    /// Largest absolute sample value of `channel` (full scale = `1.0`).
    pub fn peak(&self, channel: usize) -> Result<f64, FirError> {
        let mut peak = 0.0f64;
        self.visit(channel, |frame, s| {
            let v = s.to_f64();
            if !v.is_finite() {
                return Err(FirError::NonFiniteSample { frame });
            }
            let a = v.abs();
            if a > peak {
                peak = a;
            }
            Ok(())
        })?;
        Ok(peak)
    }

    /// Decodes `channel` into `out[..frames()]` as `f32` (full scale = `1.0`), verbatim:
    /// no normalization, windowing, or gain change. Returns the number of frames written.
    pub fn decode_f32(&self, channel: usize, out: &mut [f32]) -> Result<usize, FirError> {
        self.check_channel(channel)?;
        if out.len() < self.frames {
            return Err(FirError::OutputTooSmall {
                required: self.frames,
                provided: out.len(),
            });
        }
        self.visit(channel, |frame, s| {
            let v = match s {
                Sample::Int { v, frac_bits } if frac_bits <= 23 => {
                    v as f32 / (1u32 << frac_bits) as f32
                }
                Sample::F32(b) => f32::from_bits(b),
                other => other.to_f64() as f32,
            };
            if !v.is_finite() {
                return Err(FirError::NonFiniteSample { frame });
            }
            out[frame] = v;
            Ok(())
        })?;
        Ok(self.frames)
    }

    /// Smallest right shift `s` such that `peak(channel) * 2^-s` fits Q1.15 without clipping
    /// (`<= 32767/32768`, or exactly `-1.0` for PCM), capped at `31`. Integer PCM always returns
    /// `0`.
    pub fn q15_headroom_shift(&self, channel: usize) -> Result<u32, FirError> {
        if let Payload::Binary(_, enc) = self.payload
            && !enc.is_float()
        {
            self.check_channel(channel)?;
            return Ok(0);
        }
        let mut s = 0u32;
        self.visit(channel, |frame, smp| {
            if smp.is_non_finite() {
                return Err(FirError::NonFiniteSample { frame });
            }
            while s < 31 && smp.exceeds_q15_headroom(s) {
                s += 1;
            }
            Ok(())
        })?;
        Ok(s)
    }

    pub(crate) fn for_each_q31<F: FnMut(usize, i32)>(
        &self,
        channel: usize,
        shift: u32,
        mut f: F,
    ) -> Result<usize, FirError> {
        let mut saturated = 0usize;
        self.visit(channel, |frame, s| {
            let (v, sat) = s
                .to_fixed(31, shift, i32::MIN as i64, i32::MAX as i64)
                .ok_or(FirError::NonFiniteSample { frame })?;
            if sat {
                saturated += 1;
            }
            f(frame, v as i32);
            Ok(())
        })?;
        Ok(saturated)
    }

    /// Decodes `channel` into Q1.31 (`out[..frames()]`) as `round(x * 2^-shift * 2^31)` with
    /// saturation, returning the number of saturated samples.
    pub fn decode_q31(
        &self,
        channel: usize,
        shift: u32,
        out: &mut [i32],
    ) -> Result<usize, FirError> {
        self.check_channel(channel)?;
        if out.len() < self.frames {
            return Err(FirError::OutputTooSmall {
                required: self.frames,
                provided: out.len(),
            });
        }
        self.for_each_q31(channel, shift, |frame, v| out[frame] = v)
    }

    /// Decodes `channel` into Q1.15 (`out[..frames()]`) as `round(x * 2^-shift * 32768)` with
    /// saturation, returning the number of saturated samples.
    pub fn decode_q15(
        &self,
        channel: usize,
        shift: u32,
        out: &mut [i16],
    ) -> Result<usize, FirError> {
        self.check_channel(channel)?;
        if out.len() < self.frames {
            return Err(FirError::OutputTooSmall {
                required: self.frames,
                provided: out.len(),
            });
        }
        let mut saturated = 0usize;
        self.visit(channel, |frame, s| {
            let (v, sat) = s
                .to_fixed(15, shift, i16::MIN as i64, i16::MAX as i64)
                .ok_or(FirError::NonFiniteSample { frame })?;
            if sat {
                saturated += 1;
            }
            out[frame] = v as i16;
            Ok(())
        })?;
        Ok(saturated)
    }
}
