// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! Precomputed `f64`-derived twiddle ROMs for `SimdFixedFftBackend`, rounded to `f32` under
//! round-to-nearest-even (IEEE Std 754-1985 §4.1 and §5.3; see `build.rs`).
//!
//! Two ROM profiles are supported:
//! - Default (`not(feature = "compact-fft-rom")`): contiguous per-stage first-quadrant cosine and
//!   sine tables (`TW_W1_COS` and `TW_W1_SIN`, `8,188` `f32` values each = `65,504 B` total) for
//!   stages `s = 4, 8, ..., 4096` (offset `s - 4`, length `s`, angle `2*pi*k / (4*s)`). Enables
//!   unit-stride SIMD loads across Stockham Radix-4 passes, staged DIT passes, and R2C/C2R
//!   untangling.
//! - Compact (`feature = "compact-fft-rom"`): single quarter-wave cosine table (`TW_COS_Q`,
//!   `4,097` `f32` values = `16,388 B` total) shared across `N = 64 ..= 16384` via power-of-two
//!   striding, for Flash-constrained FPU microcontrollers.

use fearless_simd::{Simd, f32x4, f32x8, prelude::*};

include!(concat!(env!("OUT_DIR"), "/simd_fft_tables_gen.rs"));

/// Exact ROM size in bytes of the `SimdFixedFftBackend` twiddle tables.
#[cfg(feature = "compact-fft-rom")]
pub(crate) const SIMD_FFT_ROM_BYTES: usize = (TW_QUARTER + 1) * core::mem::size_of::<f32>();

/// Exact ROM size in bytes of the `SimdFixedFftBackend` twiddle tables (`65,504 B`).
#[cfg(not(feature = "compact-fft-rom"))]
pub(crate) const SIMD_FFT_ROM_BYTES: usize = 2 * TW_W1_LEN * core::mem::size_of::<f32>();

/// Exact `cos(pi/4) = sin(pi/4) = sqrt(2)/2`, IEEE 754 f64->f32 RNE (`0x3f3504f3`).
pub(crate) const FRAC_1_SQRT_2_F32: f32 = f32::from_bits(0x3f35_04f3);

/// Contiguous first-quadrant `(cos, sin)` slices of length `stage_s` for `W_{4*stage_s}^k`
/// (`k = 0..stage_s`, `stage_s` a power of two in `4..=4096`).
#[cfg(not(feature = "compact-fft-rom"))]
#[inline(always)]
pub(crate) fn tw_w1_slices(stage_s: usize) -> (&'static [f32], &'static [f32]) {
    let off = stage_s - 4;
    (
        &TW_W1_COS[off..off + stage_s],
        &TW_W1_SIN[off..off + stage_s],
    )
}

/// Scalar first-quadrant `(cos, sin)` lookup for `W_{4*stage_s}^k` (`k < stage_s`).
#[inline(always)]
pub(crate) fn twiddle_w1_scalar(stage_s: usize, k: usize) -> (f32, f32) {
    #[cfg(not(feature = "compact-fft-rom"))]
    {
        let idx = (stage_s - 4) + k;
        (TW_W1_COS[idx], TW_W1_SIN[idx])
    }
    #[cfg(feature = "compact-fft-rom")]
    {
        let stride = TW_QUARTER / stage_s;
        let idx = k * stride;
        (TW_COS_Q[idx], TW_COS_Q[TW_QUARTER - idx])
    }
}

/// Loads `S::f32s::LEN` consecutive first-quadrant `(cos, sin)` twiddles for `W_{4*stage_s}^k`
/// starting at `k` (`k + S::f32s::LEN <= stage_s`).
#[cfg(feature = "compact-fft-rom")]
#[inline(always)]
pub(crate) fn load_w1_vec<S: Simd>(simd: S, stage_s: usize, k: usize) -> (S::f32s, S::f32s) {
    let lanes = S::f32s::LEN;
    let stride = TW_QUARTER / stage_s;
    let mut wr_buf = [0.0f32; 16];
    let mut wi_buf = [0.0f32; 16];
    let mut idx = k * stride;
    let mut l = 0;
    while l < lanes {
        wr_buf[l] = TW_COS_Q[idx];
        wi_buf[l] = TW_COS_Q[TW_QUARTER - idx];
        idx += stride;
        l += 1;
    }
    (
        S::f32s::from_slice(simd, &wr_buf[..lanes]),
        S::f32s::from_slice(simd, &wi_buf[..lanes]),
    )
}

/// Loads 4 consecutive first-quadrant `(cos, sin)` twiddles for `W_{4*stage_s}^k`
/// starting at `k` (`k + 4 <= stage_s`).
#[inline(always)]
pub(crate) fn load_w1_f32x4<S: Simd>(simd: S, stage_s: usize, k: usize) -> (f32x4<S>, f32x4<S>) {
    #[cfg(not(feature = "compact-fft-rom"))]
    {
        let off = (stage_s - 4) + k;
        (
            f32x4::from_slice(simd, &TW_W1_COS[off..off + 4]),
            f32x4::from_slice(simd, &TW_W1_SIN[off..off + 4]),
        )
    }
    #[cfg(feature = "compact-fft-rom")]
    {
        let stride = TW_QUARTER / stage_s;
        let idx0 = k * stride;
        let idx1 = idx0 + stride;
        let idx2 = idx1 + stride;
        let idx3 = idx2 + stride;
        let wr = [
            TW_COS_Q[idx0],
            TW_COS_Q[idx1],
            TW_COS_Q[idx2],
            TW_COS_Q[idx3],
        ];
        let wi = [
            TW_COS_Q[TW_QUARTER - idx0],
            TW_COS_Q[TW_QUARTER - idx1],
            TW_COS_Q[TW_QUARTER - idx2],
            TW_COS_Q[TW_QUARTER - idx3],
        ];
        (f32x4::from_slice(simd, &wr), f32x4::from_slice(simd, &wi))
    }
}

/// Loads 8 consecutive first-quadrant `(cos, sin)` twiddles for `W_{4*stage_s}^k`
/// starting at `k` (`k + 8 <= stage_s`).
#[inline(always)]
pub(crate) fn load_w1_f32x8<S: Simd>(simd: S, stage_s: usize, k: usize) -> (f32x8<S>, f32x8<S>) {
    #[cfg(not(feature = "compact-fft-rom"))]
    {
        let off = (stage_s - 4) + k;
        (
            f32x8::from_slice(simd, &TW_W1_COS[off..off + 8]),
            f32x8::from_slice(simd, &TW_W1_SIN[off..off + 8]),
        )
    }
    #[cfg(feature = "compact-fft-rom")]
    {
        let (c0, s0) = load_w1_f32x4(simd, stage_s, k);
        let (c1, s1) = load_w1_f32x4(simd, stage_s, k + 4);
        (c0.combine(c1), s0.combine(s1))
    }
}
