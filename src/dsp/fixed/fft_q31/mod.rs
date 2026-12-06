// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! 32-bit-mantissa Q1.31 block-floating-point (BFP-32) real FFT/IFFT for `N = 64 ..= 2048`
//! (`q31-fft`).
//!
//! Zero heap allocation, `#![forbid(unsafe_code)]`, FPU-free integer arithmetic.
//! Shared internally with the Q1.31 and opt-in Q1.15 convolution engines with a single
//! quarter-wave twiddle ROM (`2,052 B`).
//!
//! ## Block-Floating-Point Contract & Scaling
//! - **Time domain:** signed Q1.31 samples (`i32`) representing `x[n] = sample[n] / 2^31` in
//!   `[-1.0, 1.0)`.
//! - **Frequency domain (`rfft_q31_bfp_*`):** non-redundant split-complex bins `k = 0..=N/2`
//!   (`spec_re`, `spec_im` of length `size.spectrum_bins()`, with `spec_im[0] == 0` and
//!   `spec_im[N / 2] == 0`) paired with a shared block exponent `exp: i32`:
//!
//!   `X[k] = ((spec_re[k] + j * spec_im[k]) / 2^31) * 2^exp`
//!
//!   The forward transform is unnormalized (`X[k] = sum_{n=0}^{N-1} x[n] * exp(-j 2*pi*n*k / N)`).
//!   An all-zero input produces all-zero bins and `exp = 0`.
//! - **Inverse (`irfft_q31_bfp_*`):** applies the `1 / N` factor in the block exponent and
//!   rounds each reconstructed sample once (round-to-nearest-even) back to Q1.31 with symmetric
//!   saturation to `[-i32::MAX, +i32::MAX]` (`±(2^31 - 1)`), returning the saturation count.
//! - **Monolithic vs staged:** [`rfft_q31_bfp_with_scratch`] and [`irfft_q31_bfp_with_scratch`]
//!   execute the exact `log2(N)` steps of [`rfft_q31_bfp_step_with_scratch`] and
//!   [`irfft_q31_bfp_step_with_scratch`] back to back, so burst and time-distributed execution
//!   are bit-identical by construction.
//!
//! ## Arithmetic & Real-Input Packing
//! - **Mantissas `i32`, twiddles Q1.31** from a single quarter-wave ROM
//!   (`TWIDDLE_COS_Q31_2048`, `513 × 4 = 2,052 B`). Each real product is `i32 × i32 → i64`
//!   and each complex product is rounded back to `i32` once with round-to-nearest-even (`>> 31`).
//!   Unit twiddles `W^0 = 1` and `W^{N/4} = ∓j` are exact.
//! - **Per-stage headroom detection:** the OR of output magnitudes is tracked per pass; the next
//!   pass right-shifts inputs (RNE, fused into loads) **only when** they could overflow
//!   (`|v| <= 2^29` before radix-2 stages, `|v| <= 2^28` before doubled (un)tangling). Inputs are
//!   normalized to full headroom on entry so quiet signals preserve ~29 significant bits
//!   (Kalliojärvi & Astola, IEEE Trans. SP 44(4), 1996).
//! - **Real-input packing** (Sorensen, Jones, Heideman & Burrus, IEEE Trans. ASSP 35(6), 1987,
//!   §II, Eqs. 6–9): `N/2`-point complex FFT plus Hermitian untangling/tangling, halving the
//!   butterfly count relative to an `N`-point complex transform of real data.

mod bfp;
#[cfg(rtconv_fft_q31)]
mod conv;
#[cfg(rtconv_fft_q31)]
mod public;
mod stages;
#[cfg(test)]
mod tests;

#[cfg(rtconv_fft_q31)]
use crate::dsp::fft::FftSize;
#[cfg(rtconv_fft_q31)]
use crate::dsp::fixed::fft_q31_tables::FFT_Q31_ROM_BYTES;
use crate::dsp::fixed::fft_q31_tables::MAX_Q31_FFT_SIZE;

#[cfg(test)]
pub(crate) use bfp::Words32;
#[cfg(any(rtconv_q31, feature = "q15-fft"))]
pub(crate) use bfp::acc_i64_to_q31_spectrum_in_place;
#[cfg(rtconv_q31)]
pub(crate) use bfp::q31_spectrum_to_i32;
#[cfg(feature = "q15-fft")]
pub(crate) use bfp::q31_spectrum_to_q15;
#[cfg(any(rtconv_q31, feature = "q15-fft"))]
pub(crate) use bfp::scale_rne_sat;
#[cfg(rtconv_fft_q31)]
pub use conv::{
    f32_to_q31, f64_to_q31, q31_to_f32, q31_to_f64, round_even_sat_q31_from_i64, sat_q31_sym,
};
#[cfg(rtconv_fft_q31)]
pub use public::{
    irfft_q31_bfp_step_with_scratch, irfft_q31_bfp_with_scratch, rfft_q31_bfp_step_with_scratch,
    rfft_q31_bfp_with_scratch,
};
#[cfg(any(rtconv_q31, feature = "q15-fft", test))]
pub(crate) use stages::{q31_irfft_sample, q31_irfft_step, q31_rfft_step};

/// Smallest supported real FFT length (`64` samples).
pub const MIN_FFT_Q31_SIZE: usize = 64;
/// Largest supported real FFT length (`2048` samples, ROM-limited).
pub const MAX_FFT_Q31_SIZE: usize = MAX_Q31_FFT_SIZE;

/// Fractional bit shift for Q1.31 (`31`).
#[cfg(rtconv_fft_q31)]
pub const Q31_SHIFT: u32 = 31;
/// Scale factor `2^31` as `f32`.
#[cfg(rtconv_fft_q31)]
pub const Q31_SCALE_F32: f32 = 2_147_483_648.0;
/// Scale factor `2^31` as `f64`.
#[cfg(rtconv_fft_q31)]
pub const Q31_SCALE_F64: f64 = 2_147_483_648.0;

#[cfg(test)]
pub(crate) const Q31_FFT_MIN: usize = MIN_FFT_Q31_SIZE;
#[cfg(test)]
pub(crate) const Q31_FFT_MAX: usize = MAX_FFT_Q31_SIZE;

/// Input bound of a radix-2 stage (`|v| <= 2^29`).
const STAGE_LIMIT_BITS: u32 = 29;
/// Input bound of the doubled (un)tangling pass (`|v| <= 2^28`).
const PAIR_LIMIT_BITS: u32 = 28;

/// Block exponent marking an all-zero spectrum (never the maximum of a product exponent set).
pub(crate) const ZERO_SPECTRUM_EXP: i32 = i16::MIN as i32;

/// Returns `true` if `size` is supported by the Q1.31 BFP-32 real FFT (`N64` through `N2048`).
#[cfg(rtconv_fft_q31)]
#[inline]
pub const fn fft_q31_supports_size(size: FftSize) -> bool {
    let n = size.len();
    n >= MIN_FFT_Q31_SIZE && n <= MAX_FFT_Q31_SIZE
}

/// Exact read-only quarter-wave twiddle table size in bytes for the Q1.31 FFT (`2,052 B`).
#[cfg(rtconv_fft_q31)]
#[inline]
pub const fn fft_q31_rom_bytes() -> usize {
    FFT_Q31_ROM_BYTES
}

/// Number of bounded-cost steps for one staged forward or inverse Q1.31 real FFT (`log2(N)`).
#[cfg(rtconv_fft_q31)]
#[inline]
pub const fn fft_q31_staged_steps(size: FftSize) -> usize {
    size.log2() as usize
}

/// Required `&mut [i32]` scratch length for forward Q1.31 real FFT (`N + 2` `i32` words).
#[cfg(rtconv_fft_q31)]
#[inline]
pub const fn rfft_q31_scratch_len_i32(size: FftSize) -> usize {
    q31_rfft_words(size.len())
}

/// Required `&mut [i32]` scratch length for inverse Q1.31 real FFT (`2 * N + 2` `i32` words).
///
/// A single scratch buffer of this length also suffices for forward transforms of the same size.
#[cfg(rtconv_fft_q31)]
#[inline]
pub const fn irfft_q31_scratch_len_i32(size: FftSize) -> usize {
    q31_irfft_words(size.len())
}

/// `true` if `n` is a supported real FFT length (power of two in `64..=2048`).
#[inline]
pub(crate) const fn q31_fft_supports(n: usize) -> bool {
    n.is_power_of_two() && n >= MIN_FFT_Q31_SIZE && n <= MAX_FFT_Q31_SIZE
}

/// Number of bounded steps of one forward or inverse transform (`log2(N)`).
#[inline]
pub(crate) const fn q31_fft_steps(n: usize) -> usize {
    n.trailing_zeros() as usize
}

/// `i32` words of the forward buffer: `re[0..=M]`, `im[0..=M]` (`N + 2`).
#[inline]
pub(crate) const fn q31_rfft_words(n: usize) -> usize {
    n + 2
}

/// `i32` words of the inverse buffer: spectrum (`N + 2`) followed by the packed time sequence
/// (`N`).
#[inline]
pub(crate) const fn q31_irfft_words(n: usize) -> usize {
    2 * n + 2
}

/// Compact per-transform state carried across calls to [`rfft_q31_bfp_step_with_scratch`] or
/// [`irfft_q31_bfp_step_with_scratch`] (`#![no_std]`, zero heap, 12 bytes).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Q31StagedFftState {
    exp: i32,
    or_abs: u32,
    zero: bool,
}

impl Q31StagedFftState {
    /// Creates a clean initial staged Q1.31 BFP transform state.
    #[inline]
    pub const fn new() -> Self {
        Self {
            exp: 0,
            or_abs: 0,
            zero: false,
        }
    }
}

/// Internal alias retained for existing engine call sites.
pub(crate) type Q31FftState = Q31StagedFftState;
