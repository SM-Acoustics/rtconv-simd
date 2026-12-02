// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! Embedded `#![no_std]`, zero-allocation SIMD FFT backend (`SimdFixedFftBackend`)
//! for `N = 64 ..= 16384` using `fearless_simd 1.3.0`.
//!
//! ## Design
//! - Computes `N`-point RFFT and `N`-point normalized C2R IFFT via an inner
//!   `M = N / 2`-point split-complex (SoA) complex FFT (`M = 32 ..= 8192`), halving
//!   the complex transform work compared to a full `N`-point complex IFFT.
//! - Uses caller-provided external scratch (`N` floats = `re[0..M]` + `im[0..M]`),
//!   avoiding large stack allocations on microcontrollers.
//! - Uses precomputed `f64`-derived IEEE 754 RNE twiddle ROM (`65,504 B` contiguous
//!   per-stage tables by default, or `16,388 B` single quarter-wave table under
//!   `--features compact-fft-rom`).
//! - All butterfly stages, R2C/C2R boundary untangling, and output interleaving use
//!   safe `fearless_simd 1.3.0` vector operations (`#![forbid(unsafe_code)]`), with
//!   clean scalar fallbacks when `SimdBackend::scalar()` is selected or on targets
//!   without SIMD support (e.g. RISC-V).

use crate::dsp::backend::SimdBackend;
use crate::dsp::fft::{FftBackend, FftSize};
use crate::dsp::simd_fft_stockham::{
    stockham_r4_final_inv_interleave_scalar, stockham_r4_final_inv_interleave_simd,
    stockham_r4_pass0_split_inv_scalar, stockham_r4_pass0_split_inv_simd,
    stockham_r4_pass0_time_scalar, stockham_r4_pass0_time_simd, stockham_r4_stage_scalar,
    stockham_r4_stage_simd, stockham_r8_pass0_split_inv_scalar, stockham_r8_pass0_split_inv_simd,
    stockham_r8_pass0_time_scalar, stockham_r8_pass0_time_simd,
};
#[cfg(feature = "compact-fft-rom")]
use crate::dsp::simd_fft_tables::load_w1_vec;
#[cfg(not(feature = "compact-fft-rom"))]
use crate::dsp::simd_fft_tables::tw_w1_slices;
use crate::dsp::simd_fft_tables::{
    FRAC_1_SQRT_2_F32, SIMD_FFT_ROM_BYTES, load_w1_f32x4, load_w1_f32x8, twiddle_w1_scalar,
};
use crate::error::ConvError;
use fearless_simd::{Simd, dispatch, f32x4, f32x8, prelude::*};
use fearless_simd_macros::simd;

/// Allocation-free, `#![no_std]` SIMD FFT backend supporting `N = 64 ..= 16384`.
#[derive(Clone, Copy, Debug)]
pub struct SimdFixedFftBackend {
    backend: SimdBackend,
}

impl SimdFixedFftBackend {
    /// Creates a new `SimdFixedFftBackend` bound to a pre-validated [`SimdBackend`].
    #[inline]
    pub const fn new(backend: SimdBackend) -> Self {
        Self { backend }
    }

    /// Returns the configured [`SimdBackend`].
    #[inline]
    pub const fn simd_backend(&self) -> SimdBackend {
        self.backend
    }

    /// Exact read-only twiddle table size in bytes (`65,504 B` contiguous per-stage ROM by
    /// default; `16,388 B` single quarter-wave ROM under `compact-fft-rom`; `0 B` bit-reversal ROM).
    #[inline]
    pub const fn rom_table_bytes() -> usize {
        SIMD_FFT_ROM_BYTES
    }
}

/// Reverses all 4 lanes of an `f32x4` (`[a, b, c, d] -> [d, c, b, a]`).
#[inline(always)]
fn reverse_f32x4<S: Simd>(simd: S, v: f32x4<S>) -> f32x4<S> {
    let a = *v;
    f32x4::from_slice(simd, &[a[3], a[2], a[1], a[0]])
}

/// Fused scalar radix-4 pass covering stages `half = 1` and `half = 2` (multiplication-free).
#[inline(always)]
fn radix4_stage01_scalar(re: &mut [f32], im: &mut [f32], m: usize, inverse: bool) {
    if !inverse {
        for (rc, ic) in re[..m]
            .as_chunks_mut::<4>()
            .0
            .iter_mut()
            .zip(im[..m].as_chunks_mut::<4>().0.iter_mut())
        {
            let (r0, i0) = (rc[0], ic[0]);
            let (r1, i1) = (rc[1], ic[1]);
            let (r2, i2) = (rc[2], ic[2]);
            let (r3, i3) = (rc[3], ic[3]);

            let (a0r, a0i) = (r0 + r1, i0 + i1);
            let (a1r, a1i) = (r0 - r1, i0 - i1);
            let (a2r, a2i) = (r2 + r3, i2 + i3);
            let (a3r, a3i) = (r2 - r3, i2 - i3);

            // Forward W_4^1 = -j: (-j) * (a3r + j*a3i) = a3i - j*a3r
            rc[0] = a0r + a2r;
            ic[0] = a0i + a2i;
            rc[2] = a0r - a2r;
            ic[2] = a0i - a2i;
            rc[1] = a1r + a3i;
            ic[1] = a1i - a3r;
            rc[3] = a1r - a3i;
            ic[3] = a1i + a3r;
        }
    } else {
        for (rc, ic) in re[..m]
            .as_chunks_mut::<4>()
            .0
            .iter_mut()
            .zip(im[..m].as_chunks_mut::<4>().0.iter_mut())
        {
            let (r0, i0) = (rc[0], ic[0]);
            let (r1, i1) = (rc[1], ic[1]);
            let (r2, i2) = (rc[2], ic[2]);
            let (r3, i3) = (rc[3], ic[3]);

            let (a0r, a0i) = (r0 + r1, i0 + i1);
            let (a1r, a1i) = (r0 - r1, i0 - i1);
            let (a2r, a2i) = (r2 + r3, i2 + i3);
            let (a3r, a3i) = (r2 - r3, i2 - i3);

            // Inverse W_4^{-1} = +j: (+j) * (a3r + j*a3i) = -a3i + j*a3r
            rc[0] = a0r + a2r;
            ic[0] = a0i + a2i;
            rc[2] = a0r - a2r;
            ic[2] = a0i - a2i;
            rc[1] = a1r - a3i;
            ic[1] = a1i + a3r;
            rc[3] = a1r + a3i;
            ic[3] = a1i - a3r;
        }
    }
}

/// Fused 4-wide SIMD radix-4 pass covering stages `half = 1` and `half = 2`
/// (4 independent butterflies in parallel via 4x4 register transpose, multiplication-free).
#[inline(always)]
fn radix4_stage01_simd<S: Simd>(simd: S, re: &mut [f32], im: &mut [f32], m: usize, inverse: bool) {
    if !inverse {
        for (rc, ic) in re[..m]
            .as_chunks_mut::<16>()
            .0
            .iter_mut()
            .zip(im[..m].as_chunks_mut::<16>().0.iter_mut())
        {
            let [r0, r1, r2, r3] = f32x4::load_four_interleaved(simd, rc);
            let [i0, i1, i2, i3] = f32x4::load_four_interleaved(simd, ic);

            let a0r = r0 + r1;
            let a0i = i0 + i1;
            let a1r = r0 - r1;
            let a1i = i0 - i1;
            let a2r = r2 + r3;
            let a2i = i2 + i3;
            let a3r = r2 - r3;
            let a3i = i2 - i3;

            f32x4::store_four_interleaved([a0r + a2r, a1r + a3i, a0r - a2r, a1r - a3i], rc);
            f32x4::store_four_interleaved([a0i + a2i, a1i - a3r, a0i - a2i, a1i + a3r], ic);
        }
    } else {
        for (rc, ic) in re[..m]
            .as_chunks_mut::<16>()
            .0
            .iter_mut()
            .zip(im[..m].as_chunks_mut::<16>().0.iter_mut())
        {
            let [r0, r1, r2, r3] = f32x4::load_four_interleaved(simd, rc);
            let [i0, i1, i2, i3] = f32x4::load_four_interleaved(simd, ic);

            let a0r = r0 + r1;
            let a0i = i0 + i1;
            let a1r = r0 - r1;
            let a1i = i0 - i1;
            let a2r = r2 + r3;
            let a2i = i2 + i3;
            let a3r = r2 - r3;
            let a3i = i2 - i3;

            f32x4::store_four_interleaved([a0r + a2r, a1r - a3i, a0r - a2r, a1r + a3i], rc);
            f32x4::store_four_interleaved([a0i + a2i, a1i + a3r, a0i - a2i, a1i - a3r], ic);
        }
    }
}

/// Scalar butterfly stage for any `half >= 4`, keeping `base` as the outer loop for L1d locality.
#[inline(always)]
fn stage_scalar(re: &mut [f32], im: &mut [f32], m: usize, half: usize, inverse: bool) {
    let step = half * 2;
    let q_half = half / 2;
    if half == 4 {
        let c1 = FRAC_1_SQRT_2_F32;
        let tw_c = [1.0f32, c1, 0.0, -c1];
        let tw_s = [0.0f32, c1, 1.0, c1];
        for (br, bi) in re[..m]
            .as_chunks_mut::<8>()
            .0
            .iter_mut()
            .zip(im[..m].as_chunks_mut::<8>().0.iter_mut())
        {
            let (ur, vr) = br.split_at_mut(4);
            let (ui, vi) = bi.split_at_mut(4);
            for j in 0..4 {
                let (wr, wi) = (tw_c[j], tw_s[j]);
                let (u_r, u_i, v_r, v_i) = (ur[j], ui[j], vr[j], vi[j]);
                let (tr, ti) = if !inverse {
                    (v_r * wr + v_i * wi, v_i * wr - v_r * wi)
                } else {
                    (v_r * wr - v_i * wi, v_r * wi + v_i * wr)
                };
                ur[j] = u_r + tr;
                ui[j] = u_i + ti;
                vr[j] = u_r - tr;
                vi[j] = u_i - ti;
            }
        }
        return;
    }

    if !inverse {
        for (br, bi) in re[..m]
            .chunks_exact_mut(step)
            .zip(im[..m].chunks_exact_mut(step))
        {
            let (ur, vr) = br.split_at_mut(half);
            let (ui, vi) = bi.split_at_mut(half);
            let (ur1, ur2) = ur.split_at_mut(q_half);
            let (vr1, vr2) = vr.split_at_mut(q_half);
            let (ui1, ui2) = ui.split_at_mut(q_half);
            let (vi1, vi2) = vi.split_at_mut(q_half);
            for j in 0..q_half {
                let (wr, wi) = twiddle_w1_scalar(q_half, j);
                let (u_r, u_i, v_r, v_i) = (ur1[j], ui1[j], vr1[j], vi1[j]);
                let tr = v_r * wr + v_i * wi;
                let ti = v_i * wr - v_r * wi;
                ur1[j] = u_r + tr;
                ui1[j] = u_i + ti;
                vr1[j] = u_r - tr;
                vi1[j] = u_i - ti;

                // Quadrant 2: W_{2*half}^{j + q_half} = (-sin, cos)
                let (u_r2, u_i2, v_r2, v_i2) = (ur2[j], ui2[j], vr2[j], vi2[j]);
                let wr2 = -wi;
                let wi2 = wr;
                let tr2 = v_r2 * wr2 + v_i2 * wi2;
                let ti2 = v_i2 * wr2 - v_r2 * wi2;
                ur2[j] = u_r2 + tr2;
                ui2[j] = u_i2 + ti2;
                vr2[j] = u_r2 - tr2;
                vi2[j] = u_i2 - ti2;
            }
        }
    } else {
        for (br, bi) in re[..m]
            .chunks_exact_mut(step)
            .zip(im[..m].chunks_exact_mut(step))
        {
            let (ur, vr) = br.split_at_mut(half);
            let (ui, vi) = bi.split_at_mut(half);
            let (ur1, ur2) = ur.split_at_mut(q_half);
            let (vr1, vr2) = vr.split_at_mut(q_half);
            let (ui1, ui2) = ui.split_at_mut(q_half);
            let (vi1, vi2) = vi.split_at_mut(q_half);
            for j in 0..q_half {
                let (wr, wi) = twiddle_w1_scalar(q_half, j);
                let (u_r, u_i, v_r, v_i) = (ur1[j], ui1[j], vr1[j], vi1[j]);
                let tr = v_r * wr - v_i * wi;
                let ti = v_r * wi + v_i * wr;
                ur1[j] = u_r + tr;
                ui1[j] = u_i + ti;
                vr1[j] = u_r - tr;
                vi1[j] = u_i - ti;

                let (u_r2, u_i2, v_r2, v_i2) = (ur2[j], ui2[j], vr2[j], vi2[j]);
                let wr2 = -wi;
                let wi2 = wr;
                let tr2 = v_r2 * wr2 - v_i2 * wi2;
                let ti2 = v_r2 * wi2 + v_i2 * wr2;
                ur2[j] = u_r2 + tr2;
                ui2[j] = u_i2 + ti2;
                vr2[j] = u_r2 - tr2;
                vi2[j] = u_i2 - ti2;
            }
        }
    }
}

/// 4-wide SIMD butterfly stage (`half == 4`), bounds-check-free via `chunks_exact_mut`.
#[inline(always)]
fn stage_half4_simd<S: Simd>(simd: S, re: &mut [f32], im: &mut [f32], m: usize, inverse: bool) {
    let c1 = FRAC_1_SQRT_2_F32;
    let wr = f32x4::from_slice(simd, &[1.0f32, c1, 0.0f32, -c1]);
    let wi = f32x4::from_slice(simd, &[0.0f32, c1, 1.0f32, c1]);
    if !inverse {
        for (br, bi) in re[..m]
            .as_chunks_mut::<8>()
            .0
            .iter_mut()
            .zip(im[..m].as_chunks_mut::<8>().0.iter_mut())
        {
            let (u_r, v_r) = br.split_at_mut(4);
            let (u_i, v_i) = bi.split_at_mut(4);
            let ur = f32x4::from_slice(simd, u_r);
            let ui = f32x4::from_slice(simd, u_i);
            let vr = f32x4::from_slice(simd, v_r);
            let vi = f32x4::from_slice(simd, v_i);

            let tr = vr.mul_add(wr, vi * wi);
            let ti = vi.mul_sub(wr, vr * wi);

            (ur + tr).store_slice(u_r);
            (ui + ti).store_slice(u_i);
            (ur - tr).store_slice(v_r);
            (ui - ti).store_slice(v_i);
        }
    } else {
        for (br, bi) in re[..m]
            .as_chunks_mut::<8>()
            .0
            .iter_mut()
            .zip(im[..m].as_chunks_mut::<8>().0.iter_mut())
        {
            let (u_r, v_r) = br.split_at_mut(4);
            let (u_i, v_i) = bi.split_at_mut(4);
            let ur = f32x4::from_slice(simd, u_r);
            let ui = f32x4::from_slice(simd, u_i);
            let vr = f32x4::from_slice(simd, v_r);
            let vi = f32x4::from_slice(simd, v_i);

            let tr = vr.mul_sub(wr, vi * wi);
            let ti = vr.mul_add(wi, vi * wr);

            (ur + tr).store_slice(u_r);
            (ui + ti).store_slice(u_i);
            (ur - tr).store_slice(v_r);
            (ui - ti).store_slice(v_i);
        }
    }
}

/// Register-hoisted SIMD butterfly stage for `half == 8`: loads all 8 twiddles once outside the
/// sequential `base` loop (1 `f32x8` vector on AVX2/AVX-512, 2 `f32x4` vectors on 4-lane targets).
#[inline(always)]
fn stage_half8_simd<S: Simd>(simd: S, re: &mut [f32], im: &mut [f32], m: usize, inverse: bool) {
    let (wr0, wi0) = load_w1_f32x4(simd, 4, 0);
    let wr1 = -wi0;
    let wi1 = wr0;

    if S::f32s::LEN >= 8 {
        let wr = wr0.combine(wr1);
        let wi = wi0.combine(wi1);
        if !inverse {
            for (br, bi) in re[..m]
                .as_chunks_mut::<16>()
                .0
                .iter_mut()
                .zip(im[..m].as_chunks_mut::<16>().0.iter_mut())
            {
                let (u_r, v_r) = br.split_at_mut(8);
                let (u_i, v_i) = bi.split_at_mut(8);
                let ur = f32x8::from_slice(simd, u_r);
                let ui = f32x8::from_slice(simd, u_i);
                let vr = f32x8::from_slice(simd, v_r);
                let vi = f32x8::from_slice(simd, v_i);

                let tr = vr.mul_add(wr, vi * wi);
                let ti = vi.mul_sub(wr, vr * wi);

                (ur + tr).store_slice(u_r);
                (ui + ti).store_slice(u_i);
                (ur - tr).store_slice(v_r);
                (ui - ti).store_slice(v_i);
            }
        } else {
            for (br, bi) in re[..m]
                .as_chunks_mut::<16>()
                .0
                .iter_mut()
                .zip(im[..m].as_chunks_mut::<16>().0.iter_mut())
            {
                let (u_r, v_r) = br.split_at_mut(8);
                let (u_i, v_i) = bi.split_at_mut(8);
                let ur = f32x8::from_slice(simd, u_r);
                let ui = f32x8::from_slice(simd, u_i);
                let vr = f32x8::from_slice(simd, v_r);
                let vi = f32x8::from_slice(simd, v_i);

                let tr = vr.mul_sub(wr, vi * wi);
                let ti = vr.mul_add(wi, vi * wr);

                (ur + tr).store_slice(u_r);
                (ui + ti).store_slice(u_i);
                (ur - tr).store_slice(v_r);
                (ui - ti).store_slice(v_i);
            }
        }
        return;
    }

    if !inverse {
        for (br, bi) in re[..m]
            .as_chunks_mut::<16>()
            .0
            .iter_mut()
            .zip(im[..m].as_chunks_mut::<16>().0.iter_mut())
        {
            let (u_r, v_r) = br.split_at_mut(8);
            let (u_i, v_i) = bi.split_at_mut(8);
            let (ur0_s, ur1_s) = u_r.split_at_mut(4);
            let (vr0_s, vr1_s) = v_r.split_at_mut(4);
            let (ui0_s, ui1_s) = u_i.split_at_mut(4);
            let (vi0_s, vi1_s) = v_i.split_at_mut(4);

            let ur0 = f32x4::from_slice(simd, ur0_s);
            let ui0 = f32x4::from_slice(simd, ui0_s);
            let vr0 = f32x4::from_slice(simd, vr0_s);
            let vi0 = f32x4::from_slice(simd, vi0_s);
            let tr0 = vr0.mul_add(wr0, vi0 * wi0);
            let ti0 = vi0.mul_sub(wr0, vr0 * wi0);
            (ur0 + tr0).store_slice(ur0_s);
            (ui0 + ti0).store_slice(ui0_s);
            (ur0 - tr0).store_slice(vr0_s);
            (ui0 - ti0).store_slice(vi0_s);

            let ur1 = f32x4::from_slice(simd, ur1_s);
            let ui1 = f32x4::from_slice(simd, ui1_s);
            let vr1 = f32x4::from_slice(simd, vr1_s);
            let vi1 = f32x4::from_slice(simd, vi1_s);
            let tr1 = vr1.mul_add(wr1, vi1 * wi1);
            let ti1 = vi1.mul_sub(wr1, vr1 * wi1);
            (ur1 + tr1).store_slice(ur1_s);
            (ui1 + ti1).store_slice(ui1_s);
            (ur1 - tr1).store_slice(vr1_s);
            (ui1 - ti1).store_slice(vi1_s);
        }
    } else {
        for (br, bi) in re[..m]
            .as_chunks_mut::<16>()
            .0
            .iter_mut()
            .zip(im[..m].as_chunks_mut::<16>().0.iter_mut())
        {
            let (u_r, v_r) = br.split_at_mut(8);
            let (u_i, v_i) = bi.split_at_mut(8);
            let (ur0_s, ur1_s) = u_r.split_at_mut(4);
            let (vr0_s, vr1_s) = v_r.split_at_mut(4);
            let (ui0_s, ui1_s) = u_i.split_at_mut(4);
            let (vi0_s, vi1_s) = v_i.split_at_mut(4);

            let ur0 = f32x4::from_slice(simd, ur0_s);
            let ui0 = f32x4::from_slice(simd, ui0_s);
            let vr0 = f32x4::from_slice(simd, vr0_s);
            let vi0 = f32x4::from_slice(simd, vi0_s);
            let tr0 = vr0.mul_sub(wr0, vi0 * wi0);
            let ti0 = vr0.mul_add(wi0, vi0 * wr0);
            (ur0 + tr0).store_slice(ur0_s);
            (ui0 + ti0).store_slice(ui0_s);
            (ur0 - tr0).store_slice(vr0_s);
            (ui0 - ti0).store_slice(vi0_s);

            let ur1 = f32x4::from_slice(simd, ur1_s);
            let ui1 = f32x4::from_slice(simd, ui1_s);
            let vr1 = f32x4::from_slice(simd, vr1_s);
            let vi1 = f32x4::from_slice(simd, vi1_s);
            let tr1 = vr1.mul_sub(wr1, vi1 * wi1);
            let ti1 = vr1.mul_add(wi1, vi1 * wr1);
            (ur1 + tr1).store_slice(ur1_s);
            (ui1 + ti1).store_slice(ui1_s);
            (ur1 - tr1).store_slice(vr1_s);
            (ui1 - ti1).store_slice(vi1_s);
        }
    }
}

/// Cache-friendly native-width SIMD butterfly stage for any `half >= 16`.
/// Keeps `base` as the outer loop (L1d spatial locality), loads contiguous twiddles directly
/// (unit-stride in default ROM mode), uses `chunks_exact_mut` + `split_at_mut` for bounds-check
/// elision, and handles `half == 16` on 16-lane (AVX-512) targets via `f32x8` without scalar fallback.
#[inline(always)]
fn stage_native_simd<S: Simd>(
    simd: S,
    re: &mut [f32],
    im: &mut [f32],
    m: usize,
    half: usize,
    inverse: bool,
) {
    let lanes = S::f32s::LEN;
    let q_half = half / 2;
    let step = half * 2;

    if q_half == 8 && lanes > 8 {
        // Handles `half == 16` on 16-lane (AVX-512) targets without falling back to scalar.
        let (wr1, wi1) = load_w1_f32x8(simd, 8, 0);
        let wr2 = -wi1;
        let wi2 = wr1;
        for (br, bi) in re[..m]
            .as_chunks_mut::<32>()
            .0
            .iter_mut()
            .zip(im[..m].as_chunks_mut::<32>().0.iter_mut())
        {
            let (ur, vr) = br.split_at_mut(16);
            let (ui, vi) = bi.split_at_mut(16);
            let (ur1_s, ur2_s) = ur.split_at_mut(8);
            let (vr1_s, vr2_s) = vr.split_at_mut(8);
            let (ui1_s, ui2_s) = ui.split_at_mut(8);
            let (vi1_s, vi2_s) = vi.split_at_mut(8);
            let (u1r, u1i) = (
                f32x8::from_slice(simd, ur1_s),
                f32x8::from_slice(simd, ui1_s),
            );
            let (v1r, v1i) = (
                f32x8::from_slice(simd, vr1_s),
                f32x8::from_slice(simd, vi1_s),
            );
            let (u2r, u2i) = (
                f32x8::from_slice(simd, ur2_s),
                f32x8::from_slice(simd, ui2_s),
            );
            let (v2r, v2i) = (
                f32x8::from_slice(simd, vr2_s),
                f32x8::from_slice(simd, vi2_s),
            );
            let (t1r, t1i, t2r, t2i) = if !inverse {
                (
                    v1r.mul_add(wr1, v1i * wi1),
                    v1i.mul_sub(wr1, v1r * wi1),
                    v2r.mul_add(wr2, v2i * wi2),
                    v2i.mul_sub(wr2, v2r * wi2),
                )
            } else {
                (
                    v1r.mul_sub(wr1, v1i * wi1),
                    v1r.mul_add(wi1, v1i * wr1),
                    v2r.mul_sub(wr2, v2i * wi2),
                    v2r.mul_add(wi2, v2i * wr2),
                )
            };
            (u1r + t1r).store_slice(ur1_s);
            (u1i + t1i).store_slice(ui1_s);
            (u1r - t1r).store_slice(vr1_s);
            (u1i - t1i).store_slice(vi1_s);
            (u2r + t2r).store_slice(ur2_s);
            (u2i + t2i).store_slice(ui2_s);
            (u2r - t2r).store_slice(vr2_s);
            (u2i - t2i).store_slice(vi2_s);
        }
        return;
    }

    if q_half < lanes || !q_half.is_multiple_of(lanes) || lanes > 16 {
        stage_scalar(re, im, m, half, inverse);
        return;
    }

    #[cfg(not(feature = "compact-fft-rom"))]
    let (tw_c, tw_s) = tw_w1_slices(q_half);

    if !inverse {
        for (br, bi) in re[..m]
            .chunks_exact_mut(step)
            .zip(im[..m].chunks_exact_mut(step))
        {
            let (ur, vr) = br.split_at_mut(half);
            let (ui, vi) = bi.split_at_mut(half);
            let (ur1, ur2) = ur.split_at_mut(q_half);
            let (vr1, vr2) = vr.split_at_mut(q_half);
            let (ui1, ui2) = ui.split_at_mut(q_half);
            let (vi1, vi2) = vi.split_at_mut(q_half);

            #[cfg(not(feature = "compact-fft-rom"))]
            for ((
                (((((u1r_s, u1i_s), (v1r_s, v1i_s)), (u2r_s, u2i_s)), (v2r_s, v2i_s)), wc_s),
                ws_s,
            ),) in ur1
                .chunks_exact_mut(lanes)
                .zip(ui1.chunks_exact_mut(lanes))
                .zip(vr1.chunks_exact_mut(lanes).zip(vi1.chunks_exact_mut(lanes)))
                .zip(ur2.chunks_exact_mut(lanes).zip(ui2.chunks_exact_mut(lanes)))
                .zip(vr2.chunks_exact_mut(lanes).zip(vi2.chunks_exact_mut(lanes)))
                .zip(tw_c.chunks_exact(lanes))
                .zip(tw_s.chunks_exact(lanes))
                .map(|x| (x,))
            {
                let wr = S::f32s::from_slice(simd, wc_s);
                let wi = S::f32s::from_slice(simd, ws_s);

                // Quadrant 1: W = (wr, wi)
                let u1r = S::f32s::from_slice(simd, u1r_s);
                let u1i = S::f32s::from_slice(simd, u1i_s);
                let v1r = S::f32s::from_slice(simd, v1r_s);
                let v1i = S::f32s::from_slice(simd, v1i_s);
                let t1r = v1r.mul_add(wr, v1i * wi);
                let t1i = v1i.mul_sub(wr, v1r * wi);
                (u1r + t1r).store_slice(u1r_s);
                (u1i + t1i).store_slice(u1i_s);
                (u1r - t1r).store_slice(v1r_s);
                (u1i - t1i).store_slice(v1i_s);

                // Quadrant 2: W = (-wi, wr)
                let u2r = S::f32s::from_slice(simd, u2r_s);
                let u2i = S::f32s::from_slice(simd, u2i_s);
                let v2r = S::f32s::from_slice(simd, v2r_s);
                let v2i = S::f32s::from_slice(simd, v2i_s);
                let t2r = v2i.mul_sub(wr, v2r * wi);
                let t2i = -(v2r.mul_add(wr, v2i * wi));
                (u2r + t2r).store_slice(u2r_s);
                (u2i + t2i).store_slice(u2i_s);
                (u2r - t2r).store_slice(v2r_s);
                (u2i - t2i).store_slice(v2i_s);
            }

            #[cfg(feature = "compact-fft-rom")]
            for (idx, ((((u1r_s, u1i_s), (v1r_s, v1i_s)), (u2r_s, u2i_s)), (v2r_s, v2i_s))) in ur1
                .chunks_exact_mut(lanes)
                .zip(ui1.chunks_exact_mut(lanes))
                .zip(vr1.chunks_exact_mut(lanes).zip(vi1.chunks_exact_mut(lanes)))
                .zip(ur2.chunks_exact_mut(lanes).zip(ui2.chunks_exact_mut(lanes)))
                .zip(vr2.chunks_exact_mut(lanes).zip(vi2.chunks_exact_mut(lanes)))
                .enumerate()
            {
                let (wr, wi) = load_w1_vec(simd, q_half, idx * lanes);

                let u1r = S::f32s::from_slice(simd, u1r_s);
                let u1i = S::f32s::from_slice(simd, u1i_s);
                let v1r = S::f32s::from_slice(simd, v1r_s);
                let v1i = S::f32s::from_slice(simd, v1i_s);
                let t1r = v1r.mul_add(wr, v1i * wi);
                let t1i = v1i.mul_sub(wr, v1r * wi);
                (u1r + t1r).store_slice(u1r_s);
                (u1i + t1i).store_slice(u1i_s);
                (u1r - t1r).store_slice(v1r_s);
                (u1i - t1i).store_slice(v1i_s);

                let u2r = S::f32s::from_slice(simd, u2r_s);
                let u2i = S::f32s::from_slice(simd, u2i_s);
                let v2r = S::f32s::from_slice(simd, v2r_s);
                let v2i = S::f32s::from_slice(simd, v2i_s);
                let t2r = v2i.mul_sub(wr, v2r * wi);
                let t2i = -(v2r.mul_add(wr, v2i * wi));
                (u2r + t2r).store_slice(u2r_s);
                (u2i + t2i).store_slice(u2i_s);
                (u2r - t2r).store_slice(v2r_s);
                (u2i - t2i).store_slice(v2i_s);
            }
        }
    } else {
        for (br, bi) in re[..m]
            .chunks_exact_mut(step)
            .zip(im[..m].chunks_exact_mut(step))
        {
            let (ur, vr) = br.split_at_mut(half);
            let (ui, vi) = bi.split_at_mut(half);
            let (ur1, ur2) = ur.split_at_mut(q_half);
            let (vr1, vr2) = vr.split_at_mut(q_half);
            let (ui1, ui2) = ui.split_at_mut(q_half);
            let (vi1, vi2) = vi.split_at_mut(q_half);

            #[cfg(not(feature = "compact-fft-rom"))]
            for ((
                (((((u1r_s, u1i_s), (v1r_s, v1i_s)), (u2r_s, u2i_s)), (v2r_s, v2i_s)), wc_s),
                ws_s,
            ),) in ur1
                .chunks_exact_mut(lanes)
                .zip(ui1.chunks_exact_mut(lanes))
                .zip(vr1.chunks_exact_mut(lanes).zip(vi1.chunks_exact_mut(lanes)))
                .zip(ur2.chunks_exact_mut(lanes).zip(ui2.chunks_exact_mut(lanes)))
                .zip(vr2.chunks_exact_mut(lanes).zip(vi2.chunks_exact_mut(lanes)))
                .zip(tw_c.chunks_exact(lanes))
                .zip(tw_s.chunks_exact(lanes))
                .map(|x| (x,))
            {
                let wr = S::f32s::from_slice(simd, wc_s);
                let wi = S::f32s::from_slice(simd, ws_s);

                // Inverse Q1: conj(W) = wr + j*wi
                let u1r = S::f32s::from_slice(simd, u1r_s);
                let u1i = S::f32s::from_slice(simd, u1i_s);
                let v1r = S::f32s::from_slice(simd, v1r_s);
                let v1i = S::f32s::from_slice(simd, v1i_s);
                let t1r = v1r.mul_sub(wr, v1i * wi);
                let t1i = v1r.mul_add(wi, v1i * wr);
                (u1r + t1r).store_slice(u1r_s);
                (u1i + t1i).store_slice(u1i_s);
                (u1r - t1r).store_slice(v1r_s);
                (u1i - t1i).store_slice(v1i_s);

                // Inverse Q2: conj(W2) = -wi + j*wr
                let u2r = S::f32s::from_slice(simd, u2r_s);
                let u2i = S::f32s::from_slice(simd, u2i_s);
                let v2r = S::f32s::from_slice(simd, v2r_s);
                let v2i = S::f32s::from_slice(simd, v2i_s);
                let t2r = -(v2r.mul_add(wi, v2i * wr));
                let t2i = v2r.mul_sub(wr, v2i * wi);
                (u2r + t2r).store_slice(u2r_s);
                (u2i + t2i).store_slice(u2i_s);
                (u2r - t2r).store_slice(v2r_s);
                (u2i - t2i).store_slice(v2i_s);
            }

            #[cfg(feature = "compact-fft-rom")]
            for (idx, ((((u1r_s, u1i_s), (v1r_s, v1i_s)), (u2r_s, u2i_s)), (v2r_s, v2i_s))) in ur1
                .chunks_exact_mut(lanes)
                .zip(ui1.chunks_exact_mut(lanes))
                .zip(vr1.chunks_exact_mut(lanes).zip(vi1.chunks_exact_mut(lanes)))
                .zip(ur2.chunks_exact_mut(lanes).zip(ui2.chunks_exact_mut(lanes)))
                .zip(vr2.chunks_exact_mut(lanes).zip(vi2.chunks_exact_mut(lanes)))
                .enumerate()
            {
                let (wr, wi) = load_w1_vec(simd, q_half, idx * lanes);

                let u1r = S::f32s::from_slice(simd, u1r_s);
                let u1i = S::f32s::from_slice(simd, u1i_s);
                let v1r = S::f32s::from_slice(simd, v1r_s);
                let v1i = S::f32s::from_slice(simd, v1i_s);
                let t1r = v1r.mul_sub(wr, v1i * wi);
                let t1i = v1r.mul_add(wi, v1i * wr);
                (u1r + t1r).store_slice(u1r_s);
                (u1i + t1i).store_slice(u1i_s);
                (u1r - t1r).store_slice(v1r_s);
                (u1i - t1i).store_slice(v1i_s);

                let u2r = S::f32s::from_slice(simd, u2r_s);
                let u2i = S::f32s::from_slice(simd, u2i_s);
                let v2r = S::f32s::from_slice(simd, v2r_s);
                let v2i = S::f32s::from_slice(simd, v2i_s);
                let t2r = -(v2r.mul_add(wi, v2i * wr));
                let t2i = v2r.mul_sub(wr, v2i * wi);
                (u2r + t2r).store_slice(u2r_s);
                (u2i + t2i).store_slice(u2i_s);
                (u2r - t2r).store_slice(v2r_s);
                (u2i - t2i).store_slice(v2i_s);
            }
        }
    }
}

#[inline(always)]
fn r2c_untangle_scalar(
    z_re: &[f32],
    z_im: &[f32],
    spec_re: &mut [f32],
    spec_im: &mut [f32],
    m: usize,
) {
    spec_re[0] = z_re[0] + z_im[0];
    spec_im[0] = 0.0;
    spec_re[m] = z_re[0] - z_im[0];
    spec_im[m] = 0.0;

    let half_m = m / 2;
    spec_re[half_m] = z_re[half_m];
    spec_im[half_m] = -z_im[half_m];

    let mut k = 1;
    while k < half_m {
        let mk = m - k;
        let a = z_re[k];
        let b = z_im[k];
        let c = z_re[mk];
        let d = z_im[mk];

        let a_re = 0.5 * (a + c);
        let a_im = 0.5 * (b - d);
        let b_re = 0.5 * (b + d);
        let b_im = 0.5 * (c - a);

        let (wc, ws) = twiddle_w1_scalar(half_m, k);
        let wb_re = wc * b_re + ws * b_im;
        let wb_im = wc * b_im - ws * b_re;

        spec_re[k] = a_re + wb_re;
        spec_im[k] = a_im + wb_im;
        spec_re[mk] = a_re - wb_re;
        spec_im[mk] = -a_im + wb_im;
        k += 1;
    }
}

/// Vectorized out-of-place R2C untangling (`f32x4` + 3-bin scalar tail; measured faster than
/// cross-lane `f32x8` reversal across all `N = 64..=16384`).
#[inline(always)]
fn r2c_untangle_simd<S: Simd>(
    simd: S,
    z_re: &[f32],
    z_im: &[f32],
    spec_re: &mut [f32],
    spec_im: &mut [f32],
    m: usize,
) {
    spec_re[0] = z_re[0] + z_im[0];
    spec_im[0] = 0.0;
    spec_re[m] = z_re[0] - z_im[0];
    spec_im[m] = 0.0;

    let half_m = m / 2;
    spec_re[half_m] = z_re[half_m];
    spec_im[half_m] = -z_im[half_m];

    let mut k = 1usize;
    let half_v4 = f32x4::splat(simd, 0.5);
    while k + 4 <= half_m {
        let mk_lo = m - k - 3;
        let a = f32x4::from_slice(simd, &z_re[k..k + 4]);
        let b = f32x4::from_slice(simd, &z_im[k..k + 4]);
        let c = reverse_f32x4(simd, f32x4::from_slice(simd, &z_re[mk_lo..mk_lo + 4]));
        let d = reverse_f32x4(simd, f32x4::from_slice(simd, &z_im[mk_lo..mk_lo + 4]));

        let a_re = half_v4 * (a + c);
        let a_im = half_v4 * (b - d);
        let b_re = half_v4 * (b + d);
        let b_im = half_v4 * (c - a);

        let (wc, ws) = load_w1_f32x4(simd, half_m, k);
        let wb_re = wc.mul_add(b_re, ws * b_im);
        let wb_im = wc.mul_sub(b_im, ws * b_re);

        (a_re + wb_re).store_slice(&mut spec_re[k..k + 4]);
        (a_im + wb_im).store_slice(&mut spec_im[k..k + 4]);
        reverse_f32x4(simd, a_re - wb_re).store_slice(&mut spec_re[mk_lo..mk_lo + 4]);
        reverse_f32x4(simd, wb_im - a_im).store_slice(&mut spec_im[mk_lo..mk_lo + 4]);
        k += 4;
    }

    while k < half_m {
        let mk = m - k;
        let (a, b, c, d) = (z_re[k], z_im[k], z_re[mk], z_im[mk]);
        let a_re = 0.5 * (a + c);
        let a_im = 0.5 * (b - d);
        let b_re = 0.5 * (b + d);
        let b_im = 0.5 * (c - a);
        let (wc, ws) = twiddle_w1_scalar(half_m, k);
        let wb_re = wc * b_re + ws * b_im;
        let wb_im = wc * b_im - ws * b_re;
        spec_re[k] = a_re + wb_re;
        spec_im[k] = a_im + wb_im;
        spec_re[mk] = a_re - wb_re;
        spec_im[mk] = wb_im - a_im;
        k += 1;
    }
}

/// Vectorized in-place R2C untangling for staged forward transforms.
#[inline(always)]
fn r2c_untangle_in_place_simd<S: Simd>(
    simd: S,
    spec_re: &mut [f32],
    spec_im: &mut [f32],
    m: usize,
) {
    let z0_re = spec_re[0];
    let z0_im = spec_im[0];
    spec_re[0] = z0_re + z0_im;
    spec_im[0] = 0.0;
    spec_re[m] = z0_re - z0_im;
    spec_im[m] = 0.0;

    let half_m = m / 2;
    spec_im[half_m] = -spec_im[half_m];

    let mut k = 1usize;
    let half_v4 = f32x4::splat(simd, 0.5);
    while k + 4 <= half_m {
        let mk_lo = m - k - 3;
        let a = f32x4::from_slice(simd, &spec_re[k..k + 4]);
        let b = f32x4::from_slice(simd, &spec_im[k..k + 4]);
        let c = reverse_f32x4(simd, f32x4::from_slice(simd, &spec_re[mk_lo..mk_lo + 4]));
        let d = reverse_f32x4(simd, f32x4::from_slice(simd, &spec_im[mk_lo..mk_lo + 4]));

        let a_re = half_v4 * (a + c);
        let a_im = half_v4 * (b - d);
        let b_re = half_v4 * (b + d);
        let b_im = half_v4 * (c - a);

        let (wc, ws) = load_w1_f32x4(simd, half_m, k);
        let wb_re = wc.mul_add(b_re, ws * b_im);
        let wb_im = wc.mul_sub(b_im, ws * b_re);

        (a_re + wb_re).store_slice(&mut spec_re[k..k + 4]);
        (a_im + wb_im).store_slice(&mut spec_im[k..k + 4]);
        reverse_f32x4(simd, a_re - wb_re).store_slice(&mut spec_re[mk_lo..mk_lo + 4]);
        reverse_f32x4(simd, wb_im - a_im).store_slice(&mut spec_im[mk_lo..mk_lo + 4]);
        k += 4;
    }

    while k < half_m {
        let mk = m - k;
        let (a, b, c, d) = (spec_re[k], spec_im[k], spec_re[mk], spec_im[mk]);
        let a_re = 0.5 * (a + c);
        let a_im = 0.5 * (b - d);
        let b_re = 0.5 * (b + d);
        let b_im = 0.5 * (c - a);
        let (wc, ws) = twiddle_w1_scalar(half_m, k);
        let wb_re = wc * b_re + ws * b_im;
        let wb_im = wc * b_im - ws * b_re;
        spec_re[k] = a_re + wb_re;
        spec_im[k] = a_im + wb_im;
        spec_re[mk] = a_re - wb_re;
        spec_im[mk] = wb_im - a_im;
        k += 1;
    }
}

/// Natural-order scalar C2R preprocess (no bit-reversal; feeds Stockham inverse FFT).
#[inline(always)]
fn c2r_preprocess_natural_scalar(
    spec_re: &[f32],
    spec_im: &[f32],
    re: &mut [f32],
    im: &mut [f32],
    m: usize,
) {
    let inv_n = 0.5 / (m as f32);
    let inv_m = 1.0 / (m as f32);

    re[0] = inv_n * (spec_re[0] + spec_re[m]);
    im[0] = inv_n * (spec_re[0] - spec_re[m]);

    let half_m = m / 2;
    re[half_m] = inv_m * spec_re[half_m];
    im[half_m] = -inv_m * spec_im[half_m];

    let mut k = 1;
    while k < half_m {
        let mk = m - k;
        let (xr1, xi1, xr2, xi2) = (spec_re[k], spec_im[k], spec_re[mk], spec_im[mk]);
        let e_re = inv_n * (xr1 + xr2);
        let e_im = inv_n * (xi1 - xi2);
        let d_re = inv_n * (xr1 - xr2);
        let d_im = inv_n * (xi1 + xi2);

        let (wc, ws) = twiddle_w1_scalar(half_m, k);
        let o_re = wc * d_re - ws * d_im;
        let o_im = wc * d_im + ws * d_re;

        re[k] = e_re - o_im;
        im[k] = e_im + o_re;
        re[mk] = e_re + o_im;
        im[mk] = o_re - e_im;
        k += 1;
    }
}

/// Vectorized natural-order C2R preprocess (no bit-reversal; feeds Stockham inverse FFT).
#[inline(always)]
fn c2r_preprocess_natural_simd<S: Simd>(
    simd: S,
    spec_re: &[f32],
    spec_im: &[f32],
    re: &mut [f32],
    im: &mut [f32],
    m: usize,
) {
    let inv_n = 0.5 / (m as f32);
    let inv_m = 1.0 / (m as f32);

    re[0] = inv_n * (spec_re[0] + spec_re[m]);
    im[0] = inv_n * (spec_re[0] - spec_re[m]);

    let half_m = m / 2;
    re[half_m] = inv_m * spec_re[half_m];
    im[half_m] = -inv_m * spec_im[half_m];

    let mut k = 1usize;
    let inv_n_v4 = f32x4::splat(simd, inv_n);
    while k + 4 <= half_m {
        let mk_lo = m - k - 3;
        let xr1 = f32x4::from_slice(simd, &spec_re[k..k + 4]);
        let xi1 = f32x4::from_slice(simd, &spec_im[k..k + 4]);
        let xr2 = reverse_f32x4(simd, f32x4::from_slice(simd, &spec_re[mk_lo..mk_lo + 4]));
        let xi2 = reverse_f32x4(simd, f32x4::from_slice(simd, &spec_im[mk_lo..mk_lo + 4]));

        let e_re = inv_n_v4 * (xr1 + xr2);
        let e_im = inv_n_v4 * (xi1 - xi2);
        let d_re = inv_n_v4 * (xr1 - xr2);
        let d_im = inv_n_v4 * (xi1 + xi2);

        let (wc, ws) = load_w1_f32x4(simd, half_m, k);
        let o_re = wc.mul_sub(d_re, ws * d_im);
        let o_im = wc.mul_add(d_im, ws * d_re);

        (e_re - o_im).store_slice(&mut re[k..k + 4]);
        (e_im + o_re).store_slice(&mut im[k..k + 4]);
        reverse_f32x4(simd, e_re + o_im).store_slice(&mut re[mk_lo..mk_lo + 4]);
        reverse_f32x4(simd, o_re - e_im).store_slice(&mut im[mk_lo..mk_lo + 4]);
        k += 4;
    }

    while k < half_m {
        let mk = m - k;
        let (xr1, xi1, xr2, xi2) = (spec_re[k], spec_im[k], spec_re[mk], spec_im[mk]);
        let e_re = inv_n * (xr1 + xr2);
        let e_im = inv_n * (xi1 - xi2);
        let d_re = inv_n * (xr1 - xr2);
        let d_im = inv_n * (xi1 + xi2);
        let (wc, ws) = twiddle_w1_scalar(half_m, k);
        let o_re = wc * d_re - ws * d_im;
        let o_im = wc * d_im + ws * d_re;
        re[k] = e_re - o_im;
        im[k] = e_im + o_re;
        re[mk] = e_re + o_im;
        im[mk] = o_re - e_im;
        k += 1;
    }
}

#[inline(always)]
fn pack_time_bitrev(time_in: &[f32], re: &mut [f32], im: &mut [f32], m: usize) {
    let bitrev_shift = usize::BITS - m.trailing_zeros();
    let mut k = 0;
    while k < m {
        let br = k.reverse_bits() >> bitrev_shift;
        re[k] = time_in[2 * br];
        im[k] = time_in[2 * br + 1];
        k += 1;
    }
}

#[inline(always)]
fn r2c_untangle_in_place_scalar(spec_re: &mut [f32], spec_im: &mut [f32], m: usize) {
    let z0_re = spec_re[0];
    let z0_im = spec_im[0];
    spec_re[0] = z0_re + z0_im;
    spec_im[0] = 0.0;
    spec_re[m] = z0_re - z0_im;
    spec_im[m] = 0.0;

    let half_m = m / 2;
    spec_im[half_m] = -spec_im[half_m];

    let mut k = 1;
    while k < half_m {
        let mk = m - k;
        let (a, b, c, d) = (spec_re[k], spec_im[k], spec_re[mk], spec_im[mk]);
        let a_re = 0.5 * (a + c);
        let a_im = 0.5 * (b - d);
        let b_re = 0.5 * (b + d);
        let b_im = 0.5 * (c - a);

        let (wc, ws) = twiddle_w1_scalar(half_m, k);
        let wb_re = wc * b_re + ws * b_im;
        let wb_im = wc * b_im - ws * b_re;

        spec_re[k] = a_re + wb_re;
        spec_im[k] = a_im + wb_im;
        spec_re[mk] = a_re - wb_re;
        spec_im[mk] = -a_im + wb_im;
        k += 1;
    }
}

#[inline(always)]
fn bitrev_in_place(re: &mut [f32], im: &mut [f32], m: usize) {
    let bitrev_shift = usize::BITS - m.trailing_zeros();
    let mut i = 0;
    while i < m {
        let br = i.reverse_bits() >> bitrev_shift;
        if i < br {
            re.swap(i, br);
            im.swap(i, br);
        }
        i += 1;
    }
}

#[inline(always)]
fn c2r_preprocess_in_place_bitrev_scalar(spec_re: &mut [f32], spec_im: &mut [f32], m: usize) {
    let inv_n = 0.5 / (m as f32);
    let inv_m = 1.0 / (m as f32);

    let x0 = spec_re[0];
    let xm = spec_re[m];
    spec_re[0] = inv_n * (x0 + xm);
    spec_im[0] = inv_n * (x0 - xm);

    let half_m = m / 2;
    spec_re[half_m] *= inv_m;
    spec_im[half_m] *= -inv_m;

    let mut k = 1;
    while k < half_m {
        let mk = m - k;
        let (xr1, xi1, xr2, xi2) = (spec_re[k], spec_im[k], spec_re[mk], spec_im[mk]);
        let e_re = inv_n * (xr1 + xr2);
        let e_im = inv_n * (xi1 - xi2);
        let d_re = inv_n * (xr1 - xr2);
        let d_im = inv_n * (xi1 + xi2);

        let (wc, ws) = twiddle_w1_scalar(half_m, k);
        let o_re = wc * d_re - ws * d_im;
        let o_im = wc * d_im + ws * d_re;

        spec_re[k] = e_re - o_im;
        spec_im[k] = e_im + o_re;
        spec_re[mk] = e_re + o_im;
        spec_im[mk] = -e_im + o_re;
        k += 1;
    }

    bitrev_in_place(&mut spec_re[..m], &mut spec_im[..m], m);
}

#[inline(always)]
fn c2r_preprocess_in_place_bitrev_simd<S: Simd>(
    simd: S,
    spec_re: &mut [f32],
    spec_im: &mut [f32],
    m: usize,
) {
    let inv_n = 0.5 / (m as f32);
    let inv_m = 1.0 / (m as f32);

    let x0 = spec_re[0];
    let xm = spec_re[m];
    spec_re[0] = inv_n * (x0 + xm);
    spec_im[0] = inv_n * (x0 - xm);

    let half_m = m / 2;
    spec_re[half_m] *= inv_m;
    spec_im[half_m] *= -inv_m;

    let mut k = 1usize;
    let inv_n_v4 = f32x4::splat(simd, inv_n);
    while k + 4 <= half_m {
        let mk_lo = m - k - 3;
        let xr1 = f32x4::from_slice(simd, &spec_re[k..k + 4]);
        let xi1 = f32x4::from_slice(simd, &spec_im[k..k + 4]);
        let xr2 = reverse_f32x4(simd, f32x4::from_slice(simd, &spec_re[mk_lo..mk_lo + 4]));
        let xi2 = reverse_f32x4(simd, f32x4::from_slice(simd, &spec_im[mk_lo..mk_lo + 4]));

        let e_re = inv_n_v4 * (xr1 + xr2);
        let e_im = inv_n_v4 * (xi1 - xi2);
        let d_re = inv_n_v4 * (xr1 - xr2);
        let d_im = inv_n_v4 * (xi1 + xi2);

        let (wc, ws) = load_w1_f32x4(simd, half_m, k);
        let o_re = wc.mul_sub(d_re, ws * d_im);
        let o_im = wc.mul_add(d_im, ws * d_re);

        (e_re - o_im).store_slice(&mut spec_re[k..k + 4]);
        (e_im + o_re).store_slice(&mut spec_im[k..k + 4]);
        reverse_f32x4(simd, e_re + o_im).store_slice(&mut spec_re[mk_lo..mk_lo + 4]);
        reverse_f32x4(simd, o_re - e_im).store_slice(&mut spec_im[mk_lo..mk_lo + 4]);
        k += 4;
    }

    while k < half_m {
        let mk = m - k;
        let (xr1, xi1, xr2, xi2) = (spec_re[k], spec_im[k], spec_re[mk], spec_im[mk]);
        let e_re = inv_n * (xr1 + xr2);
        let e_im = inv_n * (xi1 - xi2);
        let d_re = inv_n * (xr1 - xr2);
        let d_im = inv_n * (xi1 + xi2);
        let (wc, ws) = twiddle_w1_scalar(half_m, k);
        let o_re = wc * d_re - ws * d_im;
        let o_im = wc * d_im + ws * d_re;
        spec_re[k] = e_re - o_im;
        spec_im[k] = e_im + o_re;
        spec_re[mk] = e_re + o_im;
        spec_im[mk] = o_re - e_im;
        k += 1;
    }

    bitrev_in_place(&mut spec_re[..m], &mut spec_im[..m], m);
}

/// Vectorized split-complex -> interleaved real output unpacking (`time_out[2k] = re[k]`,
/// `time_out[2k+1] = im[k]`).
#[inline(always)]
fn unpack_time_simd<S: Simd>(simd: S, re: &[f32], im: &[f32], time_out: &mut [f32], m: usize) {
    let lanes = S::f32s::LEN;
    for ((r_s, i_s), out_s) in re[..m]
        .chunks_exact(lanes)
        .zip(im[..m].chunks_exact(lanes))
        .zip(time_out[..2 * m].chunks_exact_mut(2 * lanes))
    {
        let r = S::f32s::from_slice(simd, r_s);
        let i = S::f32s::from_slice(simd, i_s);
        let (lo, hi) = r.interleave(i);
        let (o0, o1) = out_s.split_at_mut(lanes);
        lo.store_slice(o0);
        hi.store_slice(o1);
    }
}

#[inline(always)]
fn unpack_time_scalar(re: &[f32], im: &[f32], time_out: &mut [f32], m: usize) {
    for ((&r, &i), dst) in re[..m]
        .iter()
        .zip(im[..m].iter())
        .zip(time_out[..2 * m].as_chunks_mut::<2>().0.iter_mut())
    {
        dst[0] = r;
        dst[1] = i;
    }
}

#[simd]
fn cfft_stage_simd_impl<S: Simd>(
    simd: S,
    re: &mut [f32],
    im: &mut [f32],
    m: usize,
    half: usize,
    inverse: bool,
) {
    match half {
        4 => stage_half4_simd(simd, re, im, m, inverse),
        8 => stage_half8_simd(simd, re, im, m, inverse),
        _ => stage_native_simd(simd, re, im, m, half, inverse),
    }
}

#[simd]
fn staged_fwd_step0_simd<S: Simd>(
    simd: S,
    time_in: &[f32],
    spec_re: &mut [f32],
    spec_im: &mut [f32],
    m: usize,
) {
    pack_time_bitrev(time_in, &mut spec_re[..m], &mut spec_im[..m], m);
    radix4_stage01_simd(simd, &mut spec_re[..m], &mut spec_im[..m], m, false);
}

#[simd]
fn staged_fwd_untangle_simd<S: Simd>(simd: S, spec_re: &mut [f32], spec_im: &mut [f32], m: usize) {
    r2c_untangle_in_place_simd(simd, spec_re, spec_im, m);
}

#[simd]
fn staged_inv_step0_simd<S: Simd>(simd: S, spec_re: &mut [f32], spec_im: &mut [f32], m: usize) {
    c2r_preprocess_in_place_bitrev_simd(simd, spec_re, spec_im, m);
    radix4_stage01_simd(simd, &mut spec_re[..m], &mut spec_im[..m], m, true);
}

#[simd]
fn staged_inv_unpack_simd<S: Simd>(
    simd: S,
    spec_re: &[f32],
    spec_im: &[f32],
    time_out: &mut [f32],
    m: usize,
) {
    unpack_time_simd(simd, spec_re, spec_im, time_out, m);
}

#[inline(always)]
fn rfft_forward_scalar_impl(
    size: FftSize,
    time_in: &[f32],
    spec_re: &mut [f32],
    spec_im: &mut [f32],
    scratch: &mut [f32],
) {
    let m = size.half_len();
    let log2_m = m.trailing_zeros();
    let first_is_r8 = (log2_m & 1) == 1;
    let num_passes = (log2_m as usize) / 2;

    let (sc_re, sc_im) = scratch[..2 * m].split_at_mut(m);
    let (sp_re, sp_im) = (&mut spec_re[..m], &mut spec_im[..m]);
    let mut in_scratch = (num_passes & 1) == 1;

    let mut s = if first_is_r8 {
        if in_scratch {
            stockham_r8_pass0_time_scalar(time_in, sc_re, sc_im, m);
        } else {
            stockham_r8_pass0_time_scalar(time_in, sp_re, sp_im, m);
        }
        8
    } else {
        if in_scratch {
            stockham_r4_pass0_time_scalar(time_in, sc_re, sc_im, m);
        } else {
            stockham_r4_pass0_time_scalar(time_in, sp_re, sp_im, m);
        }
        4
    };

    while s < m {
        if in_scratch {
            stockham_r4_stage_scalar(sc_re, sc_im, sp_re, sp_im, m, s, false);
        } else {
            stockham_r4_stage_scalar(sp_re, sp_im, sc_re, sc_im, m, s, false);
        }
        in_scratch = !in_scratch;
        s <<= 2;
    }

    r2c_untangle_scalar(sc_re, sc_im, spec_re, spec_im, m);
}

#[inline(always)]
fn rfft_inverse_scalar_impl(
    size: FftSize,
    spec_re: &[f32],
    spec_im: &[f32],
    time_out: &mut [f32],
    scratch: &mut [f32],
) {
    let m = size.half_len();
    let log2_m = m.trailing_zeros();
    let first_is_r8 = (log2_m & 1) == 1;
    let num_passes = (log2_m as usize) / 2;

    let (sc_re, sc_im) = scratch[..2 * m].split_at_mut(m);
    {
        let (to_re, to_im) = time_out[..2 * m].split_at_mut(m);
        let mut in_scratch = (num_passes & 1) == 1;

        if in_scratch {
            c2r_preprocess_natural_scalar(spec_re, spec_im, sc_re, sc_im, m);
        } else {
            c2r_preprocess_natural_scalar(spec_re, spec_im, to_re, to_im, m);
        }

        let mut s = if first_is_r8 {
            if in_scratch {
                stockham_r8_pass0_split_inv_scalar(sc_re, sc_im, to_re, to_im, m);
            } else {
                stockham_r8_pass0_split_inv_scalar(to_re, to_im, sc_re, sc_im, m);
            }
            8
        } else {
            if in_scratch {
                stockham_r4_pass0_split_inv_scalar(sc_re, sc_im, to_re, to_im, m);
            } else {
                stockham_r4_pass0_split_inv_scalar(to_re, to_im, sc_re, sc_im, m);
            }
            4
        };
        in_scratch = !in_scratch;

        while s * 4 < m {
            if in_scratch {
                stockham_r4_stage_scalar(sc_re, sc_im, to_re, to_im, m, s, true);
            } else {
                stockham_r4_stage_scalar(to_re, to_im, sc_re, sc_im, m, s, true);
            }
            in_scratch = !in_scratch;
            s <<= 2;
        }
    }

    stockham_r4_final_inv_interleave_scalar(sc_re, sc_im, time_out, m);
}

#[simd]
fn rfft_forward_simd_impl<S: Simd>(
    simd: S,
    size: FftSize,
    time_in: &[f32],
    spec_re: &mut [f32],
    spec_im: &mut [f32],
    scratch: &mut [f32],
) {
    let m = size.half_len();
    let log2_m = m.trailing_zeros();
    let first_is_r8 = (log2_m & 1) == 1;
    let num_passes = (log2_m as usize) / 2;

    let (sc_re, sc_im) = scratch[..2 * m].split_at_mut(m);
    let (sp_re, sp_im) = (&mut spec_re[..m], &mut spec_im[..m]);
    let mut in_scratch = (num_passes & 1) == 1;

    let mut s = if first_is_r8 {
        if in_scratch {
            stockham_r8_pass0_time_simd(simd, time_in, sc_re, sc_im, m);
        } else {
            stockham_r8_pass0_time_simd(simd, time_in, sp_re, sp_im, m);
        }
        8
    } else {
        if in_scratch {
            stockham_r4_pass0_time_simd(simd, time_in, sc_re, sc_im, m);
        } else {
            stockham_r4_pass0_time_simd(simd, time_in, sp_re, sp_im, m);
        }
        4
    };

    while s < m {
        if in_scratch {
            stockham_r4_stage_simd(simd, sc_re, sc_im, sp_re, sp_im, m, s, false);
        } else {
            stockham_r4_stage_simd(simd, sp_re, sp_im, sc_re, sc_im, m, s, false);
        }
        in_scratch = !in_scratch;
        s <<= 2;
    }

    r2c_untangle_simd(simd, sc_re, sc_im, spec_re, spec_im, m);
}

#[simd]
fn rfft_inverse_simd_impl<S: Simd>(
    simd: S,
    size: FftSize,
    spec_re: &[f32],
    spec_im: &[f32],
    time_out: &mut [f32],
    scratch: &mut [f32],
) {
    let m = size.half_len();
    let log2_m = m.trailing_zeros();
    let first_is_r8 = (log2_m & 1) == 1;
    let num_passes = (log2_m as usize) / 2;

    let (sc_re, sc_im) = scratch[..2 * m].split_at_mut(m);
    {
        let (to_re, to_im) = time_out[..2 * m].split_at_mut(m);
        let mut in_scratch = (num_passes & 1) == 1;

        if in_scratch {
            c2r_preprocess_natural_simd(simd, spec_re, spec_im, sc_re, sc_im, m);
        } else {
            c2r_preprocess_natural_simd(simd, spec_re, spec_im, to_re, to_im, m);
        }

        let mut s = if first_is_r8 {
            if in_scratch {
                stockham_r8_pass0_split_inv_simd(simd, sc_re, sc_im, to_re, to_im, m);
            } else {
                stockham_r8_pass0_split_inv_simd(simd, to_re, to_im, sc_re, sc_im, m);
            }
            8
        } else {
            if in_scratch {
                stockham_r4_pass0_split_inv_simd(simd, sc_re, sc_im, to_re, to_im, m);
            } else {
                stockham_r4_pass0_split_inv_simd(simd, to_re, to_im, sc_re, sc_im, m);
            }
            4
        };
        in_scratch = !in_scratch;

        while s * 4 < m {
            if in_scratch {
                stockham_r4_stage_simd(simd, sc_re, sc_im, to_re, to_im, m, s, true);
            } else {
                stockham_r4_stage_simd(simd, to_re, to_im, sc_re, sc_im, m, s, true);
            }
            in_scratch = !in_scratch;
            s <<= 2;
        }
    }

    stockham_r4_final_inv_interleave_simd(simd, sc_re, sc_im, time_out, m);
}

impl FftBackend for SimdFixedFftBackend {
    #[inline]
    fn name(&self) -> &'static str {
        if self.backend.is_scalar() || self.backend.level().is_fallback() {
            "simd_fixed_fft (no_std scalar)"
        } else {
            "simd_fixed_fft (no_std fearless_simd 1.3)"
        }
    }

    #[inline]
    fn is_simd_accelerated(&self) -> bool {
        !self.backend.is_scalar() && !self.backend.level().is_fallback()
    }

    #[inline]
    fn supports_size(&self, _size: FftSize) -> bool {
        true
    }

    #[inline]
    fn scratch_len_f32(&self, size: FftSize) -> usize {
        // External scratch: M floats for re + M floats for im = N floats.
        size.len()
    }

    fn rfft_forward(
        &self,
        size: FftSize,
        time_in: &[f32],
        spec_re: &mut [f32],
        spec_im: &mut [f32],
        scratch: &mut [f32],
    ) -> Result<(), ConvError> {
        let n = size.len();
        let bins = size.spectrum_bins();
        if time_in.len() != n {
            return Err(ConvError::MismatchedBufferLength {
                expected: n,
                actual: time_in.len(),
            });
        }
        if spec_re.len() < bins || spec_im.len() < bins {
            return Err(ConvError::MismatchedBufferLength {
                expected: bins,
                actual: spec_re.len().min(spec_im.len()),
            });
        }
        if scratch.len() < n {
            return Err(ConvError::WorkspaceTooSmall {
                required: n,
                provided: scratch.len(),
            });
        }

        if self.backend.is_scalar() || self.backend.level().is_fallback() {
            rfft_forward_scalar_impl(size, time_in, spec_re, spec_im, scratch);
        } else {
            dispatch!(
                self.backend.level(),
                simd => rfft_forward_simd_impl(simd, size, time_in, spec_re, spec_im, scratch)
            );
        }
        Ok(())
    }

    fn rfft_inverse(
        &self,
        size: FftSize,
        spec_re: &[f32],
        spec_im: &[f32],
        time_out: &mut [f32],
        scratch: &mut [f32],
    ) -> Result<(), ConvError> {
        let n = size.len();
        let bins = size.spectrum_bins();
        if time_out.len() != n {
            return Err(ConvError::MismatchedBufferLength {
                expected: n,
                actual: time_out.len(),
            });
        }
        if spec_re.len() < bins || spec_im.len() < bins {
            return Err(ConvError::MismatchedBufferLength {
                expected: bins,
                actual: spec_re.len().min(spec_im.len()),
            });
        }
        if scratch.len() < n {
            return Err(ConvError::WorkspaceTooSmall {
                required: n,
                provided: scratch.len(),
            });
        }

        if self.backend.is_scalar() || self.backend.level().is_fallback() {
            rfft_inverse_scalar_impl(size, spec_re, spec_im, time_out, scratch);
        } else {
            dispatch!(
                self.backend.level(),
                simd => rfft_inverse_simd_impl(simd, size, spec_re, spec_im, time_out, scratch)
            );
        }
        Ok(())
    }

    #[inline]
    fn supports_staged_fft(&self) -> bool {
        true
    }

    #[inline]
    fn staged_forward_steps(&self, size: FftSize) -> usize {
        // M = N / 2 complex DIT FFT: step 0 = pack+bitrev+radix4(half=1,2),
        // steps 1..log2(M)-1 = single butterfly stages half=4..M/2, final step = r2c untangle.
        (size.log2() as usize) - 1
    }

    #[inline]
    fn staged_inverse_steps(&self, size: FftSize) -> usize {
        // step 0 = c2r preprocess+bitrev+radix4(half=1,2),
        // steps 1..log2(M)-1 = single inverse butterfly stages half=4..M/2, final step = unpack.
        (size.log2() as usize) - 1
    }

    fn rfft_forward_step(
        &self,
        size: FftSize,
        step: usize,
        time_in: &[f32],
        spec_re: &mut [f32],
        spec_im: &mut [f32],
        _scratch: &mut [f32],
    ) -> Result<(), ConvError> {
        let n = size.len();
        let m = size.half_len();
        let bins = size.spectrum_bins();
        let total_steps = self.staged_forward_steps(size);
        if step >= total_steps {
            return Err(ConvError::InvalidStateTransition);
        }
        if spec_re.len() < bins || spec_im.len() < bins {
            return Err(ConvError::MismatchedBufferLength {
                expected: bins,
                actual: spec_re.len().min(spec_im.len()),
            });
        }

        let is_scalar = self.backend.is_scalar() || self.backend.level().is_fallback();
        if step == 0 {
            if time_in.len() != n {
                return Err(ConvError::MismatchedBufferLength {
                    expected: n,
                    actual: time_in.len(),
                });
            }
            if is_scalar {
                pack_time_bitrev(time_in, &mut spec_re[..m], &mut spec_im[..m], m);
                radix4_stage01_scalar(&mut spec_re[..m], &mut spec_im[..m], m, false);
            } else {
                dispatch!(
                    self.backend.level(),
                    simd => staged_fwd_step0_simd(simd, time_in, spec_re, spec_im, m)
                );
            }
        } else if step + 1 == total_steps {
            if is_scalar {
                r2c_untangle_in_place_scalar(spec_re, spec_im, m);
            } else {
                dispatch!(
                    self.backend.level(),
                    simd => staged_fwd_untangle_simd(simd, spec_re, spec_im, m)
                );
            }
        } else {
            let half = 2usize << step;
            if is_scalar {
                stage_scalar(&mut spec_re[..m], &mut spec_im[..m], m, half, false);
            } else {
                dispatch!(
                    self.backend.level(),
                    simd => cfft_stage_simd_impl(
                        simd,
                        &mut spec_re[..m],
                        &mut spec_im[..m],
                        m,
                        half,
                        false
                    )
                );
            }
        }
        Ok(())
    }

    fn rfft_inverse_step(
        &self,
        size: FftSize,
        step: usize,
        spec_re: &mut [f32],
        spec_im: &mut [f32],
        time_out: &mut [f32],
        _scratch: &mut [f32],
    ) -> Result<(), ConvError> {
        let n = size.len();
        let m = size.half_len();
        let bins = size.spectrum_bins();
        let total_steps = self.staged_inverse_steps(size);
        if step >= total_steps {
            return Err(ConvError::InvalidStateTransition);
        }
        if spec_re.len() < bins || spec_im.len() < bins {
            return Err(ConvError::MismatchedBufferLength {
                expected: bins,
                actual: spec_re.len().min(spec_im.len()),
            });
        }

        let is_scalar = self.backend.is_scalar() || self.backend.level().is_fallback();
        if step == 0 {
            if is_scalar {
                c2r_preprocess_in_place_bitrev_scalar(spec_re, spec_im, m);
                radix4_stage01_scalar(&mut spec_re[..m], &mut spec_im[..m], m, true);
            } else {
                dispatch!(
                    self.backend.level(),
                    simd => staged_inv_step0_simd(simd, spec_re, spec_im, m)
                );
            }
        } else if step + 1 == total_steps {
            if time_out.len() != n {
                return Err(ConvError::MismatchedBufferLength {
                    expected: n,
                    actual: time_out.len(),
                });
            }
            if is_scalar {
                unpack_time_scalar(spec_re, spec_im, time_out, m);
            } else {
                dispatch!(
                    self.backend.level(),
                    simd => staged_inv_unpack_simd(simd, spec_re, spec_im, time_out, m)
                );
            }
        } else {
            let half = 2usize << step;
            if is_scalar {
                stage_scalar(&mut spec_re[..m], &mut spec_im[..m], m, half, true);
            } else {
                dispatch!(
                    self.backend.level(),
                    simd => cfft_stage_simd_impl(
                        simd,
                        &mut spec_re[..m],
                        &mut spec_im[..m],
                        m,
                        half,
                        true
                    )
                );
            }
        }
        Ok(())
    }
}
