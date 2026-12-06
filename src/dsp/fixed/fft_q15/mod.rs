// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! Pure Rust `#![no_std]` Q1.15 Block-Floating-Point (BFP) real FFT/IFFT for `N = 64 ..= 2048`.
//!
//! Zero heap allocation, `#![forbid(unsafe_code)]`, zero C/FFI, FPU-free integer arithmetic.
//! Uses a single pre-computed Q1.15 quarter-wave twiddle ROM (`1,026 B`) and true
//! block-floating-point scaling:
//!
//! 1. **Input normalization** — the input block is left-shifted until its peak occupies the full
//!    15-bit mantissa (negative block exponent). Without this step a quiet block is transformed
//!    with only a few significant bits and the SNR collapses with signal level, which is exactly
//!    the fixed-point behaviour BFP is meant to avoid (Kalliojärvi & Astola, *Roundoff errors in
//!    block-floating-point systems*, IEEE Trans. SP 44(4), 1996).
//! 2. **Per-stage conditional down-scaling** — after each radix-2 stage the block is shifted right
//!    only when the peak exceeds 15 bits (Welch 1969; TI SPRA948), with convergent rounding
//!    (round-to-nearest-even) and shifts accumulated in the block exponent.
//! 3. **Exact unit twiddles** — `W^0 = 1` and `W^{N/4} = -j` are applied as exact `±32768` in the
//!    `i32` butterfly instead of the `32767` stored in the `i16` ROM table.
//! 4. **Caller-supplied scratch** — [`rfft_q15_bfp_with_scratch`] and
//!    [`irfft_q15_bfp_with_scratch`] operate strictly inside a caller-owned `&mut [i32]` scratch
//!    slice of length `2 * N` (`< 256 B` peak stack for all sizes up to `N = 2048`).
//!
//! This module is the public stand-alone Q1.15 transform API (16-bit mantissas, `N`-point
//! complex transform of real data). The convolution engines use the 32-bit-mantissa,
//! real-packed core in `crate::dsp::fixed::fft_q31` (internal) instead.

mod real;
mod staged;
mod stages;

use crate::dsp::fft::FftSize;
use crate::dsp::fixed::fft_q15_tables::{FIXED_FFT_ROM_BYTES, MAX_Q15_FFT_SIZE};

pub use real::{
    irfft_q15_bfp, irfft_q15_bfp_with_scratch, rfft_q15_bfp, rfft_q15_bfp_with_scratch,
};
pub use staged::{irfft_q15_bfp_step_with_scratch, rfft_q15_bfp_step_with_scratch};

/// Maximum FFT length supported by the Q1.15 BFP FFT (`2048` samples, block size `1024`).
pub const MAX_FIXED_FFT: usize = MAX_Q15_FFT_SIZE;

const LEGACY_STACK_MAX_FFT: usize = 256;

/// Returns `true` if `size` is supported by the Q1.15 BFP FFT (`N64` through `N2048`).
#[inline]
pub const fn fixed_fft_supports_size(size: FftSize) -> bool {
    size.len() <= MAX_FIXED_FFT
}

/// Required `&mut [i32]` scratch length for [`rfft_q15_bfp_with_scratch`] and
/// [`irfft_q15_bfp_with_scratch`] (`2 * N` `i32` elements: `re[0..N]` + `im[0..N]`).
#[inline]
pub const fn fixed_fft_scratch_len_i32(size: FftSize) -> usize {
    size.len() * 2
}

/// Exact read-only twiddle table size in bytes for the Q1.15 FFT (`1,026 B`).
#[inline]
pub const fn fixed_fft_rom_bytes() -> usize {
    FIXED_FFT_ROM_BYTES
}

/// Number of bounded-cost radix-2 BFP stages for time-distributed Q1.15 FFT/IFFT (`log2(N)`).
#[inline]
pub const fn fixed_fft_staged_steps(size: FftSize) -> usize {
    size.log2() as usize
}

/// Compact per-stage state carried across calls to [`rfft_q15_bfp_step_with_scratch`] or
/// [`irfft_q15_bfp_step_with_scratch`] (zero heap, 8 bytes).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Q15StagedFftState {
    exp_acc: i32,
    is_zero: bool,
}

impl Q15StagedFftState {
    /// Creates a clean initial staged BFP transform state.
    #[inline]
    pub const fn new() -> Self {
        Self {
            exp_acc: 0,
            is_zero: false,
        }
    }
}
