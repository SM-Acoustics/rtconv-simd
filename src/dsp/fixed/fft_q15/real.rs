// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! Monolithic forward and inverse Q1.15 BFP real FFT entry points.

use super::stages::{cfft_radix2_bfp, normalize_shift, scale_pow2};
use super::{
    LEGACY_STACK_MAX_FFT, fixed_fft_scratch_len_i32, fixed_fft_supports_size,
};
use crate::dsp::fft::FftSize;
use crate::dsp::fixed::q15::sat_i16_from_i32;
use crate::error::ConvError;

/// Computes forward real-to-complex Q1.15 BFP FFT (`N = 64 ..= 2048`) inside caller-owned
/// `scratch` (`scratch.len() >= 2 * N`, zero large stack arrays), returning the block exponent
/// `exp` such that `X[k] ≈ ((spec_re[k] + j * spec_im[k]) / 32768.0) * 2^exp`.
pub fn rfft_q15_bfp_with_scratch(
    size: FftSize,
    time_in: &[i16],
    spec_re: &mut [i16],
    spec_im: &mut [i16],
    scratch: &mut [i32],
) -> Result<i8, ConvError> {
    let n = size.len();
    if !fixed_fft_supports_size(size) {
        return Err(ConvError::UnsupportedFftSize { fft_size: n });
    }
    let bins = size.spectrum_bins();
    if time_in.len() != n || spec_re.len() != bins || spec_im.len() != bins {
        return Err(ConvError::MismatchedBufferLength {
            expected: n,
            actual: time_in.len(),
        });
    }
    let req_scratch = fixed_fft_scratch_len_i32(size);
    if scratch.len() < req_scratch {
        return Err(ConvError::WorkspaceTooSmall {
            required: req_scratch,
            provided: scratch.len(),
        });
    }

    let mut peak = 0u32;
    for &v in time_in {
        peak = peak.max((v as i32).unsigned_abs());
    }
    if peak == 0 {
        spec_re.fill(0);
        spec_im.fill(0);
        return Ok(0);
    }
    let pre_shift = normalize_shift(peak);

    let (re, im) = scratch[..req_scratch].split_at_mut(n);
    for i in 0..n {
        re[i] = (time_in[i] as i32) << pre_shift;
    }
    im.fill(0);

    let stage_exp = cfft_radix2_bfp(re, im, size, false) as i32;
    let exp = (stage_exp - pre_shift as i32).clamp(i8::MIN as i32, i8::MAX as i32) as i8;

    for k in 0..bins {
        spec_re[k] = sat_i16_from_i32(re[k]);
        spec_im[k] = sat_i16_from_i32(im[k]);
    }
    spec_im[0] = 0;
    spec_im[bins - 1] = 0;

    Ok(exp)
}

/// Computes normalized inverse complex-to-real Q1.15 BFP FFT (`N = 64 ..= 2048`) inside
/// caller-owned `scratch` (`scratch.len() >= 2 * N`, zero large stack arrays), applying `1 / N`
/// normalization in the block exponent and returning the number of saturated output samples.
pub fn irfft_q15_bfp_with_scratch(
    size: FftSize,
    spec_re: &[i16],
    spec_im: &[i16],
    exponent: i8,
    time_out: &mut [i16],
    scratch: &mut [i32],
) -> Result<u64, ConvError> {
    let n = size.len();
    if !fixed_fft_supports_size(size) {
        return Err(ConvError::UnsupportedFftSize { fft_size: n });
    }
    let half = size.half_len();
    let bins = size.spectrum_bins();
    if spec_re.len() != bins || spec_im.len() != bins || time_out.len() != n {
        return Err(ConvError::MismatchedBufferLength {
            expected: n,
            actual: time_out.len(),
        });
    }
    let req_scratch = fixed_fft_scratch_len_i32(size);
    if scratch.len() < req_scratch {
        return Err(ConvError::WorkspaceTooSmall {
            required: req_scratch,
            provided: scratch.len(),
        });
    }

    let mut peak = (spec_re[0] as i32)
        .unsigned_abs()
        .max((spec_re[half] as i32).unsigned_abs());
    for k in 1..half {
        peak = peak
            .max((spec_re[k] as i32).unsigned_abs())
            .max((spec_im[k] as i32).unsigned_abs());
    }
    if peak == 0 {
        time_out.fill(0);
        return Ok(0);
    }
    let pre_shift = normalize_shift(peak);

    let (re, im) = scratch[..req_scratch].split_at_mut(n);
    im[0] = 0;
    im[half] = 0;
    re[0] = (spec_re[0] as i32) << pre_shift;
    re[half] = (spec_re[half] as i32) << pre_shift;
    for k in 1..half {
        let r = (spec_re[k] as i32) << pre_shift;
        let i = (spec_im[k] as i32) << pre_shift;
        re[k] = r;
        im[k] = i;
        re[n - k] = r;
        im[n - k] = -i;
    }

    let inv_exp = cfft_radix2_bfp(re, im, size, true);
    let net_exp = (exponent as i32) + (inv_exp as i32) - (pre_shift as i32) - (size.log2() as i32);

    let mut sat_count = 0u64;
    for (dst, &v) in time_out.iter_mut().zip(re.iter()) {
        let scaled = scale_pow2(v as i64, net_exp);
        if scaled > i16::MAX as i64 {
            *dst = i16::MAX;
            sat_count = sat_count.saturating_add(1);
        } else if scaled < i16::MIN as i64 {
            *dst = i16::MIN;
            sat_count = sat_count.saturating_add(1);
        } else {
            *dst = scaled as i16;
        }
    }
    Ok(sat_count)
}

/// Stack-backed convenience wrapper for `N64`/`N128`/`N256` (`2 KiB` stack).
///
/// For `N512..=N2048` or MCU ISRs with tight stack budgets, use [`rfft_q15_bfp_with_scratch`].
pub fn rfft_q15_bfp(
    size: FftSize,
    time_in: &[i16],
    spec_re: &mut [i16],
    spec_im: &mut [i16],
) -> Result<i8, ConvError> {
    if size.len() > LEGACY_STACK_MAX_FFT {
        return Err(ConvError::UnsupportedFftSize {
            fft_size: size.len(),
        });
    }
    let mut scratch = [0i32; LEGACY_STACK_MAX_FFT * 2];
    rfft_q15_bfp_with_scratch(size, time_in, spec_re, spec_im, &mut scratch)
}

/// Stack-backed convenience wrapper for `N64`/`N128`/`N256` (`2 KiB` stack).
///
/// For `N512..=N2048` or MCU ISRs with tight stack budgets, use [`irfft_q15_bfp_with_scratch`].
pub fn irfft_q15_bfp(
    size: FftSize,
    spec_re: &[i16],
    spec_im: &[i16],
    exponent: i8,
    time_out: &mut [i16],
) -> Result<u64, ConvError> {
    if size.len() > LEGACY_STACK_MAX_FFT {
        return Err(ConvError::UnsupportedFftSize {
            fft_size: size.len(),
        });
    }
    let mut scratch = [0i32; LEGACY_STACK_MAX_FFT * 2];
    irfft_q15_bfp_with_scratch(size, spec_re, spec_im, exponent, time_out, &mut scratch)
}
