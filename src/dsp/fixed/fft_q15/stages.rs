// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! Radix-2 BFP-16 butterfly stages and twiddle/normalization helpers.

use super::MAX_FIXED_FFT;
use crate::dsp::fft::FftSize;
use crate::dsp::fixed::block_float::{
    bfp_downscale_i32_stage, round_shift_even_i32, round_shift_even_i64,
};
use crate::dsp::fixed::fft_q15_tables::{Q15_TW_QUARTER, TWIDDLE_COS_Q_2048};

#[inline]
pub(super) const fn bit_reverse(x: usize, bits: u32) -> usize {
    x.reverse_bits() >> (usize::BITS - bits)
}

/// Returns `(cos, sin)` of `2*pi*idx/2048` in Q1.15 held in `i32` (`idx in 0..1024`),
/// with exact unit values `cos(0) = 1` and `sin(pi/2) = 1` represented as `32768`.
#[inline(always)]
fn twiddle_q15(idx: usize) -> (i32, i32) {
    if idx == 0 {
        (32768, 0)
    } else if idx == Q15_TW_QUARTER {
        (0, 32768)
    } else if idx < Q15_TW_QUARTER {
        (
            TWIDDLE_COS_Q_2048[idx] as i32,
            TWIDDLE_COS_Q_2048[Q15_TW_QUARTER - idx] as i32,
        )
    } else {
        let rem = idx - Q15_TW_QUARTER;
        (
            -(TWIDDLE_COS_Q_2048[Q15_TW_QUARTER - rem] as i32),
            TWIDDLE_COS_Q_2048[rem] as i32,
        )
    }
}

/// Left shift that brings `peak` (`> 0`) into `[16384, 32767]` (full 15-bit mantissa).
/// Returns `0` when `peak` already uses 15 or more bits.
#[inline(always)]
pub(super) const fn normalize_shift(peak: u32) -> u32 {
    let bits = 32 - peak.leading_zeros();
    15u32.saturating_sub(bits)
}

/// Scales `v * 2^shift` with convergent rounding for negative shifts (saturating in `i64`).
#[inline(always)]
pub(super) fn scale_pow2(v: i64, shift: i32) -> i64 {
    if shift > 0 {
        v.saturating_mul(1i64 << (shift as u32).min(40))
    } else if shift < 0 {
        let s = ((-shift) as u32).min(62);
        round_shift_even_i64(v, s)
    } else {
        v
    }
}

/// Executes one radix-2 DIT butterfly stage (`half = 1, 2, ..., n/2`) on `re[0..n]`, `im[0..n]`
/// plus per-stage BFP downscaling, returning the BFP right-shift applied (`0..=2`).
#[inline]
pub(super) fn cfft_radix2_bfp_stage(
    re: &mut [i32],
    im: &mut [i32],
    n: usize,
    half: usize,
    inverse: bool,
) -> i32 {
    let step = half << 1;
    let tw_stride = MAX_FIXED_FFT / step;

    let mut base = 0usize;
    while base < n {
        for k in 0..half {
            let (wr, ws) = twiddle_q15(k * tw_stride);
            let wi = if inverse { ws } else { -ws };

            let i0 = base + k;
            let i1 = i0 + half;
            let ar = re[i0];
            let ai = im[i0];
            let br = re[i1];
            let bi = im[i1];

            // Complex multiply W * B in Q1.15 -> i32 with convergent rounding.
            // Stage inputs satisfy |br|,|bi| <= 32768 and |W| <= 1, so
            // |wr*br - wi*bi| <= sqrt(2) * 2^30 < 2^31 (no i32 overflow).
            let tr = round_shift_even_i32(wr * br - wi * bi, 15);
            let ti = round_shift_even_i32(wr * bi + wi * br, 15);

            re[i0] = ar + tr;
            im[i0] = ai + ti;
            re[i1] = ar - tr;
            im[i1] = ai - ti;
        }
        base += step;
    }

    // Per-stage BFP downscaling guarantees |re|, |im| <= 32767 before next stage.
    bfp_downscale_i32_stage(&mut re[..n], &mut im[..n]) as i32
}

/// Core in-place radix-2 DIT complex FFT on `re[0..n]`, `im[0..n]` in `i32` with per-stage
/// BFP downscaling. `inverse = false` uses `exp(-j 2*pi*k/N)`; `inverse = true` uses
/// `exp(+j 2*pi*k/N)` (unnormalized; caller subtracts `log2(N)` from the block exponent).
pub(super) fn cfft_radix2_bfp(re: &mut [i32], im: &mut [i32], size: FftSize, inverse: bool) -> i8 {
    let n = size.len();
    let bits = size.log2();

    // Bit-reversal permutation
    for i in 0..n {
        let j = bit_reverse(i, bits);
        if i < j {
            re.swap(i, j);
            im.swap(i, j);
        }
    }

    let mut total_exp: i32 = 0;
    let mut half = 1usize;
    while half < n {
        total_exp += cfft_radix2_bfp_stage(re, im, n, half, inverse);
        half <<= 1;
    }

    total_exp.clamp(i8::MIN as i32, i8::MAX as i32) as i8
}
