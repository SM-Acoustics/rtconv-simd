// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! Zero-extra-scratch Stockham auto-sort Radix-4 / Radix-8 complex FFT passes
//! for `SimdFixedFftBackend` (`#![no_std]`, `#![forbid(unsafe_code)]`).
//!
//! References:
//! - Takahashi (2019), *Fast Fourier Transform Algorithms for Parallel Computers* (auto-sort
//!   Stockham Radix-4/Radix-8 formulation, FMA-friendly split-complex butterflies).
//! - Frigo & Johnson (2005), *Proc. IEEE* (high-radix pass reduction and cache locality).

#[cfg(feature = "compact-fft-rom")]
use crate::dsp::simd_fft_tables::load_w1_vec;
#[cfg(not(feature = "compact-fft-rom"))]
use crate::dsp::simd_fft_tables::tw_w1_slices;
use crate::dsp::simd_fft_tables::{
    FRAC_1_SQRT_2_F32, load_w1_f32x4, load_w1_f32x8, twiddle_w1_scalar,
};
use fearless_simd::{Simd, f32x4, f32x8, prelude::*};

// ------------------------------------------------------------------------------------------
// Scalar Stockham passes (used on `SimdBackend::scalar()`, `Fallback`, and RISC-V / MCU)
// ------------------------------------------------------------------------------------------

/// Pass 0 forward Stockham Radix-4 reading directly from interleaved `time_in[..2*m]`.
#[inline(always)]
pub(crate) fn stockham_r4_pass0_time_scalar(
    time_in: &[f32],
    dst_re: &mut [f32],
    dst_im: &mut [f32],
    m: usize,
) {
    let q = m / 4;
    let q2 = 2 * q;
    let (t0, rest) = time_in[..2 * m].split_at(q2);
    let (t1, rest) = rest.split_at(q2);
    let (t2, t3) = rest.split_at(q2);

    for (((((c0, c1), c2), c3), dr), di) in t0
        .as_chunks::<2>()
        .0
        .iter()
        .zip(t1.as_chunks::<2>().0.iter())
        .zip(t2.as_chunks::<2>().0.iter())
        .zip(t3.as_chunks::<2>().0.iter())
        .zip(dst_re[..m].as_chunks_mut::<4>().0.iter_mut())
        .zip(dst_im[..m].as_chunks_mut::<4>().0.iter_mut())
    {
        let (r0, i0) = (c0[0], c0[1]);
        let (r1, i1) = (c1[0], c1[1]);
        let (r2, i2) = (c2[0], c2[1]);
        let (r3, i3) = (c3[0], c3[1]);

        let (a0r, a0i) = (r0 + r2, i0 + i2);
        let (a1r, a1i) = (r0 - r2, i0 - i2);
        let (a2r, a2i) = (r1 + r3, i1 + i3);
        let (a3r, a3i) = (r1 - r3, i1 - i3);

        dr[0] = a0r + a2r;
        di[0] = a0i + a2i;
        dr[1] = a1r + a3i;
        di[1] = a1i - a3r;
        dr[2] = a0r - a2r;
        di[2] = a0i - a2i;
        dr[3] = a1r - a3i;
        di[3] = a1i + a3r;
    }
}

/// Pass 0 inverse Stockham Radix-4 reading from split-complex `(src_re, src_im)`.
#[inline(always)]
pub(crate) fn stockham_r4_pass0_split_inv_scalar(
    src_re: &[f32],
    src_im: &[f32],
    dst_re: &mut [f32],
    dst_im: &mut [f32],
    m: usize,
) {
    let q = m / 4;
    let (sr0, rest) = src_re[..m].split_at(q);
    let (sr1, rest) = rest.split_at(q);
    let (sr2, sr3) = rest.split_at(q);
    let (si0, rest) = src_im[..m].split_at(q);
    let (si1, rest) = rest.split_at(q);
    let (si2, si3) = rest.split_at(q);

    for k in 0..q {
        let (r0, i0) = (sr0[k], si0[k]);
        let (r1, i1) = (sr1[k], si1[k]);
        let (r2, i2) = (sr2[k], si2[k]);
        let (r3, i3) = (sr3[k], si3[k]);

        let (a0r, a0i) = (r0 + r2, i0 + i2);
        let (a1r, a1i) = (r0 - r2, i0 - i2);
        let (a2r, a2i) = (r1 + r3, i1 + i3);
        let (a3r, a3i) = (r1 - r3, i1 - i3);

        let o = 4 * k;
        dst_re[o] = a0r + a2r;
        dst_im[o] = a0i + a2i;
        dst_re[o + 1] = a1r - a3i;
        dst_im[o + 1] = a1i + a3r;
        dst_re[o + 2] = a0r - a2r;
        dst_im[o + 2] = a0i - a2i;
        dst_re[o + 3] = a1r + a3i;
        dst_im[o + 3] = a1i - a3r;
    }
}

/// Pass 0 forward Stockham Radix-8 reading directly from interleaved `time_in[..2*m]`.
#[inline(always)]
pub(crate) fn stockham_r8_pass0_time_scalar(
    time_in: &[f32],
    dst_re: &mut [f32],
    dst_im: &mut [f32],
    m: usize,
) {
    let q = m / 8;
    let c = FRAC_1_SQRT_2_F32;
    for k in 0..q {
        let idx = |r: usize| 2 * (k + r * q);
        let (r0, i0) = (time_in[idx(0)], time_in[idx(0) + 1]);
        let (r1, i1) = (time_in[idx(1)], time_in[idx(1) + 1]);
        let (r2, i2) = (time_in[idx(2)], time_in[idx(2) + 1]);
        let (r3, i3) = (time_in[idx(3)], time_in[idx(3) + 1]);
        let (r4, i4) = (time_in[idx(4)], time_in[idx(4) + 1]);
        let (r5, i5) = (time_in[idx(5)], time_in[idx(5) + 1]);
        let (r6, i6) = (time_in[idx(6)], time_in[idx(6) + 1]);
        let (r7, i7) = (time_in[idx(7)], time_in[idx(7) + 1]);

        let (a0r, a0i) = (r0 + r4, i0 + i4);
        let (a1r, a1i) = (r0 - r4, i0 - i4);
        let (a2r, a2i) = (r2 + r6, i2 + i6);
        let (a3r, a3i) = (r2 - r6, i2 - i6);
        let (e0r, e0i) = (a0r + a2r, a0i + a2i);
        let (e2r, e2i) = (a0r - a2r, a0i - a2i);
        let (e1r, e1i) = (a1r + a3i, a1i - a3r);
        let (e3r, e3i) = (a1r - a3i, a1i + a3r);

        let (b0r, b0i) = (r1 + r5, i1 + i5);
        let (b1r, b1i) = (r1 - r5, i1 - i5);
        let (b2r, b2i) = (r3 + r7, i3 + i7);
        let (b3r, b3i) = (r3 - r7, i3 - i7);
        let (o0r, o0i) = (b0r + b2r, b0i + b2i);
        let (o2r, o2i) = (b0r - b2r, b0i - b2i);
        let (o1r, o1i) = (b1r + b3i, b1i - b3r);
        let (o3r, o3i) = (b1r - b3i, b1i + b3r);

        let (t1r, t1i) = ((o1r + o1i) * c, (o1i - o1r) * c);
        let (t2r, t2i) = (o2i, -o2r);
        let (t3r, t3i) = ((o3i - o3r) * c, -(o3r + o3i) * c);

        let o = 8 * k;
        dst_re[o] = e0r + o0r;
        dst_im[o] = e0i + o0i;
        dst_re[o + 4] = e0r - o0r;
        dst_im[o + 4] = e0i - o0i;
        dst_re[o + 1] = e1r + t1r;
        dst_im[o + 1] = e1i + t1i;
        dst_re[o + 5] = e1r - t1r;
        dst_im[o + 5] = e1i - t1i;
        dst_re[o + 2] = e2r + t2r;
        dst_im[o + 2] = e2i + t2i;
        dst_re[o + 6] = e2r - t2r;
        dst_im[o + 6] = e2i - t2i;
        dst_re[o + 3] = e3r + t3r;
        dst_im[o + 3] = e3i + t3i;
        dst_re[o + 7] = e3r - t3r;
        dst_im[o + 7] = e3i - t3i;
    }
}

/// Pass 0 inverse Stockham Radix-8 reading from split-complex `(src_re, src_im)`.
#[inline(always)]
pub(crate) fn stockham_r8_pass0_split_inv_scalar(
    src_re: &[f32],
    src_im: &[f32],
    dst_re: &mut [f32],
    dst_im: &mut [f32],
    m: usize,
) {
    let q = m / 8;
    let c = FRAC_1_SQRT_2_F32;
    for k in 0..q {
        let (r0, i0) = (src_re[k], src_im[k]);
        let (r1, i1) = (src_re[k + q], src_im[k + q]);
        let (r2, i2) = (src_re[k + 2 * q], src_im[k + 2 * q]);
        let (r3, i3) = (src_re[k + 3 * q], src_im[k + 3 * q]);
        let (r4, i4) = (src_re[k + 4 * q], src_im[k + 4 * q]);
        let (r5, i5) = (src_re[k + 5 * q], src_im[k + 5 * q]);
        let (r6, i6) = (src_re[k + 6 * q], src_im[k + 6 * q]);
        let (r7, i7) = (src_re[k + 7 * q], src_im[k + 7 * q]);

        let (a0r, a0i) = (r0 + r4, i0 + i4);
        let (a1r, a1i) = (r0 - r4, i0 - i4);
        let (a2r, a2i) = (r2 + r6, i2 + i6);
        let (a3r, a3i) = (r2 - r6, i2 - i6);
        let (e0r, e0i) = (a0r + a2r, a0i + a2i);
        let (e2r, e2i) = (a0r - a2r, a0i - a2i);
        let (e1r, e1i) = (a1r - a3i, a1i + a3r);
        let (e3r, e3i) = (a1r + a3i, a1i - a3r);

        let (b0r, b0i) = (r1 + r5, i1 + i5);
        let (b1r, b1i) = (r1 - r5, i1 - i5);
        let (b2r, b2i) = (r3 + r7, i3 + i7);
        let (b3r, b3i) = (r3 - r7, i3 - i7);
        let (o0r, o0i) = (b0r + b2r, b0i + b2i);
        let (o2r, o2i) = (b0r - b2r, b0i - b2i);
        let (o1r, o1i) = (b1r - b3i, b1i + b3r);
        let (o3r, o3i) = (b1r + b3i, b1i - b3r);

        let (t1r, t1i) = ((o1r - o1i) * c, (o1r + o1i) * c);
        let (t2r, t2i) = (-o2i, o2r);
        let (t3r, t3i) = (-(o3r + o3i) * c, (o3r - o3i) * c);

        let o = 8 * k;
        dst_re[o] = e0r + o0r;
        dst_im[o] = e0i + o0i;
        dst_re[o + 4] = e0r - o0r;
        dst_im[o + 4] = e0i - o0i;
        dst_re[o + 1] = e1r + t1r;
        dst_im[o + 1] = e1i + t1i;
        dst_re[o + 5] = e1r - t1r;
        dst_im[o + 5] = e1i - t1i;
        dst_re[o + 2] = e2r + t2r;
        dst_im[o + 2] = e2i + t2i;
        dst_re[o + 6] = e2r - t2r;
        dst_im[o + 6] = e2i - t2i;
        dst_re[o + 3] = e3r + t3r;
        dst_im[o + 3] = e3i + t3i;
        dst_re[o + 7] = e3r - t3r;
        dst_im[o + 7] = e3i - t3i;
    }
}

/// Scalar Stockham Radix-4 stage (`s >= 4`) writing split-complex `(dst_re, dst_im)`.
#[inline(always)]
pub(crate) fn stockham_r4_stage_scalar(
    src_re: &[f32],
    src_im: &[f32],
    dst_re: &mut [f32],
    dst_im: &mut [f32],
    m: usize,
    s: usize,
    inverse: bool,
) {
    let qs = m / 4;
    let h = s / 2;
    let (sr0, rest) = src_re[..m].split_at(qs);
    let (sr1, rest) = rest.split_at(qs);
    let (sr2, sr3) = rest.split_at(qs);
    let (si0, rest) = src_im[..m].split_at(qs);
    let (si1, rest) = rest.split_at(qs);
    let (si2, si3) = rest.split_at(qs);

    for ((((r0_k, r1_k), (r2_k, r3_k)), ((i0_k, i1_k), (i2_k, i3_k))), (dr_k, di_k)) in sr0
        .chunks_exact(s)
        .zip(sr1.chunks_exact(s))
        .zip(sr2.chunks_exact(s).zip(sr3.chunks_exact(s)))
        .zip(
            si0.chunks_exact(s)
                .zip(si1.chunks_exact(s))
                .zip(si2.chunks_exact(s).zip(si3.chunks_exact(s))),
        )
        .zip(
            dst_re[..m]
                .chunks_exact_mut(4 * s)
                .zip(dst_im[..m].chunks_exact_mut(4 * s)),
        )
    {
        let (dr0, rest) = dr_k.split_at_mut(s);
        let (dr1, rest) = rest.split_at_mut(s);
        let (dr2, dr3) = rest.split_at_mut(s);
        let (di0, rest) = di_k.split_at_mut(s);
        let (di1, rest) = rest.split_at_mut(s);
        let (di2, di3) = rest.split_at_mut(s);

        for j in 0..s {
            let (c1, s1) = twiddle_w1_scalar(s, j);
            let (c2, s2) = if s == 4 {
                match j {
                    0 => (1.0f32, 0.0f32),
                    1 => (FRAC_1_SQRT_2_F32, FRAC_1_SQRT_2_F32),
                    2 => (0.0f32, 1.0f32),
                    _ => (-FRAC_1_SQRT_2_F32, FRAC_1_SQRT_2_F32),
                }
            } else if j < h {
                twiddle_w1_scalar(h, j)
            } else {
                let (cb, sb) = twiddle_w1_scalar(h, j - h);
                (-sb, cb)
            };
            let c3 = c1 * c2 - s1 * s2;
            let s3 = c1 * s2 + s1 * c2;

            let (a0r, a0i) = (r0_k[j], i0_k[j]);
            let (x1r, x1i) = (r1_k[j], i1_k[j]);
            let (x2r, x2i) = (r2_k[j], i2_k[j]);
            let (x3r, x3i) = (r3_k[j], i3_k[j]);

            let (a1r, a1i, a2r, a2i, a3r, a3i) = if !inverse {
                (
                    x1r * c1 + x1i * s1,
                    x1i * c1 - x1r * s1,
                    x2r * c2 + x2i * s2,
                    x2i * c2 - x2r * s2,
                    x3r * c3 + x3i * s3,
                    x3i * c3 - x3r * s3,
                )
            } else {
                (
                    x1r * c1 - x1i * s1,
                    x1r * s1 + x1i * c1,
                    x2r * c2 - x2i * s2,
                    x2r * s2 + x2i * c2,
                    x3r * c3 - x3i * s3,
                    x3r * s3 + x3i * c3,
                )
            };

            let (t0r, t0i) = (a0r + a2r, a0i + a2i);
            let (t1r, t1i) = (a0r - a2r, a0i - a2i);
            let (t2r, t2i) = (a1r + a3r, a1i + a3i);
            let (t3r, t3i) = (a1r - a3r, a1i - a3i);

            dr0[j] = t0r + t2r;
            di0[j] = t0i + t2i;
            dr2[j] = t0r - t2r;
            di2[j] = t0i - t2i;
            if !inverse {
                dr1[j] = t1r + t3i;
                di1[j] = t1i - t3r;
                dr3[j] = t1r - t3i;
                di3[j] = t1i + t3r;
            } else {
                dr1[j] = t1r - t3i;
                di1[j] = t1i + t3r;
                dr3[j] = t1r + t3i;
                di3[j] = t1i - t3r;
            }
        }
    }
}

/// Final scalar inverse Stockham Radix-4 stage (`q == 1`, `s == m / 4`), fusing output
/// interleaving directly into `time_out[..2*m]`.
#[inline(always)]
pub(crate) fn stockham_r4_final_inv_interleave_scalar(
    src_re: &[f32],
    src_im: &[f32],
    time_out: &mut [f32],
    m: usize,
) {
    let s = m / 4;
    let h = s / 2;
    let (sr0, rest) = src_re[..m].split_at(s);
    let (sr1, rest) = rest.split_at(s);
    let (sr2, sr3) = rest.split_at(s);
    let (si0, rest) = src_im[..m].split_at(s);
    let (si1, rest) = rest.split_at(s);
    let (si2, si3) = rest.split_at(s);

    let s2_out = 2 * s;
    let (o0, rest) = time_out[..2 * m].split_at_mut(s2_out);
    let (o1, rest) = rest.split_at_mut(s2_out);
    let (o2, o3) = rest.split_at_mut(s2_out);

    for j in 0..s {
        let (c1, s1) = twiddle_w1_scalar(s, j);
        let (c2, s2) = if j < h {
            twiddle_w1_scalar(h, j)
        } else {
            let (cb, sb) = twiddle_w1_scalar(h, j - h);
            (-sb, cb)
        };
        let c3 = c1 * c2 - s1 * s2;
        let s3 = c1 * s2 + s1 * c2;

        let (a0r, a0i) = (sr0[j], si0[j]);
        let (x1r, x1i) = (sr1[j], si1[j]);
        let (x2r, x2i) = (sr2[j], si2[j]);
        let (x3r, x3i) = (sr3[j], si3[j]);

        let (a1r, a1i) = (x1r * c1 - x1i * s1, x1r * s1 + x1i * c1);
        let (a2r, a2i) = (x2r * c2 - x2i * s2, x2r * s2 + x2i * c2);
        let (a3r, a3i) = (x3r * c3 - x3i * s3, x3r * s3 + x3i * c3);

        let (t0r, t0i) = (a0r + a2r, a0i + a2i);
        let (t1r, t1i) = (a0r - a2r, a0i - a2i);
        let (t2r, t2i) = (a1r + a3r, a1i + a3i);
        let (t3r, t3i) = (a1r - a3r, a1i - a3i);

        let k2 = 2 * j;
        o0[k2] = t0r + t2r;
        o0[k2 + 1] = t0i + t2i;
        o1[k2] = t1r - t3i;
        o1[k2 + 1] = t1i + t3r;
        o2[k2] = t0r - t2r;
        o2[k2 + 1] = t0i - t2i;
        o3[k2] = t1r + t3i;
        o3[k2 + 1] = t1i - t3r;
    }
}

// ------------------------------------------------------------------------------------------
// SIMD Stockham passes (`fearless_simd 1.3.0`, 100% safe Rust)
// ------------------------------------------------------------------------------------------

/// Transposes 8 `f32x4` vectors `[y0..y7]` (4 groups x 8 outputs) and writes 32 contiguous floats
/// `[y0[0]..y7[0], y0[1]..y7[1], y0[2]..y7[2], y0[3]..y7[3]]`.
#[inline(always)]
fn store_eight_interleaved_f32x4<S: Simd>(y: [f32x4<S>; 8], dst: &mut [f32]) {
    let a0 = y[0].zip_low(y[2]);
    let a1 = y[0].zip_high(y[2]);
    let b0 = y[1].zip_low(y[3]);
    let b1 = y[1].zip_high(y[3]);
    let l0 = a0.zip_low(b0);
    let l1 = a0.zip_high(b0);
    let l2 = a1.zip_low(b1);
    let l3 = a1.zip_high(b1);

    let c0 = y[4].zip_low(y[6]);
    let c1 = y[4].zip_high(y[6]);
    let d0 = y[5].zip_low(y[7]);
    let d1 = y[5].zip_high(y[7]);
    let h0 = c0.zip_low(d0);
    let h1 = c0.zip_high(d0);
    let h2 = c1.zip_low(d1);
    let h3 = c1.zip_high(d1);

    l0.store_slice(&mut dst[0..4]);
    h0.store_slice(&mut dst[4..8]);
    l1.store_slice(&mut dst[8..12]);
    h1.store_slice(&mut dst[12..16]);
    l2.store_slice(&mut dst[16..20]);
    h2.store_slice(&mut dst[20..24]);
    l3.store_slice(&mut dst[24..28]);
    h3.store_slice(&mut dst[28..32]);
}

/// Pass 0 forward Stockham Radix-4 SIMD reading directly from interleaved `time_in[..2*m]`.
#[inline(always)]
pub(crate) fn stockham_r4_pass0_time_simd<S: Simd>(
    simd: S,
    time_in: &[f32],
    dst_re: &mut [f32],
    dst_im: &mut [f32],
    m: usize,
) {
    let q2 = m / 2; // 2 * (m / 4)
    let (t0, rest) = time_in[..2 * m].split_at(q2);
    let (t1, rest) = rest.split_at(q2);
    let (t2, t3) = rest.split_at(q2);

    for (((((c0, c1), c2), c3), dr), di) in t0
        .as_chunks::<8>()
        .0
        .iter()
        .zip(t1.as_chunks::<8>().0.iter())
        .zip(t2.as_chunks::<8>().0.iter())
        .zip(t3.as_chunks::<8>().0.iter())
        .zip(dst_re[..m].as_chunks_mut::<16>().0.iter_mut())
        .zip(dst_im[..m].as_chunks_mut::<16>().0.iter_mut())
    {
        let (r0, i0) =
            f32x4::from_slice(simd, &c0[..4]).deinterleave(f32x4::from_slice(simd, &c0[4..8]));
        let (r1, i1) =
            f32x4::from_slice(simd, &c1[..4]).deinterleave(f32x4::from_slice(simd, &c1[4..8]));
        let (r2, i2) =
            f32x4::from_slice(simd, &c2[..4]).deinterleave(f32x4::from_slice(simd, &c2[4..8]));
        let (r3, i3) =
            f32x4::from_slice(simd, &c3[..4]).deinterleave(f32x4::from_slice(simd, &c3[4..8]));

        let a0r = r0 + r2;
        let a0i = i0 + i2;
        let a1r = r0 - r2;
        let a1i = i0 - i2;
        let a2r = r1 + r3;
        let a2i = i1 + i3;
        let a3r = r1 - r3;
        let a3i = i1 - i3;

        f32x4::store_four_interleaved([a0r + a2r, a1r + a3i, a0r - a2r, a1r - a3i], dr);
        f32x4::store_four_interleaved([a0i + a2i, a1i - a3r, a0i - a2i, a1i + a3r], di);
    }
}

/// Pass 0 inverse Stockham Radix-4 SIMD reading from split-complex `(src_re, src_im)`.
#[inline(always)]
pub(crate) fn stockham_r4_pass0_split_inv_simd<S: Simd>(
    simd: S,
    src_re: &[f32],
    src_im: &[f32],
    dst_re: &mut [f32],
    dst_im: &mut [f32],
    m: usize,
) {
    let q = m / 4;
    let (sr0, rest) = src_re[..m].split_at(q);
    let (sr1, rest) = rest.split_at(q);
    let (sr2, sr3) = rest.split_at(q);
    let (si0, rest) = src_im[..m].split_at(q);
    let (si1, rest) = rest.split_at(q);
    let (si2, si3) = rest.split_at(q);

    for ((((r0_s, r1_s), (r2_s, r3_s)), ((i0_s, i1_s), (i2_s, i3_s))), (dr, di)) in sr0
        .as_chunks::<4>()
        .0
        .iter()
        .zip(sr1.as_chunks::<4>().0.iter())
        .zip(
            sr2.as_chunks::<4>()
                .0
                .iter()
                .zip(sr3.as_chunks::<4>().0.iter()),
        )
        .zip(
            si0.as_chunks::<4>()
                .0
                .iter()
                .zip(si1.as_chunks::<4>().0.iter())
                .zip(
                    si2.as_chunks::<4>()
                        .0
                        .iter()
                        .zip(si3.as_chunks::<4>().0.iter()),
                ),
        )
        .zip(
            dst_re[..m]
                .as_chunks_mut::<16>()
                .0
                .iter_mut()
                .zip(dst_im[..m].as_chunks_mut::<16>().0.iter_mut()),
        )
    {
        let r0 = f32x4::from_slice(simd, r0_s);
        let r1 = f32x4::from_slice(simd, r1_s);
        let r2 = f32x4::from_slice(simd, r2_s);
        let r3 = f32x4::from_slice(simd, r3_s);
        let i0 = f32x4::from_slice(simd, i0_s);
        let i1 = f32x4::from_slice(simd, i1_s);
        let i2 = f32x4::from_slice(simd, i2_s);
        let i3 = f32x4::from_slice(simd, i3_s);

        let a0r = r0 + r2;
        let a0i = i0 + i2;
        let a1r = r0 - r2;
        let a1i = i0 - i2;
        let a2r = r1 + r3;
        let a2i = i1 + i3;
        let a3r = r1 - r3;
        let a3i = i1 - i3;

        f32x4::store_four_interleaved([a0r + a2r, a1r - a3i, a0r - a2r, a1r + a3i], dr);
        f32x4::store_four_interleaved([a0i + a2i, a1i + a3r, a0i - a2i, a1i - a3r], di);
    }
}

/// Pass 0 forward Stockham Radix-8 SIMD reading directly from interleaved `time_in[..2*m]`.
#[inline(always)]
pub(crate) fn stockham_r8_pass0_time_simd<S: Simd>(
    simd: S,
    time_in: &[f32],
    dst_re: &mut [f32],
    dst_im: &mut [f32],
    m: usize,
) {
    let q2 = m / 4; // 2 * (m / 8)
    let (t0, rest) = time_in[..2 * m].split_at(q2);
    let (t1, rest) = rest.split_at(q2);
    let (t2, rest) = rest.split_at(q2);
    let (t3, rest) = rest.split_at(q2);
    let (t4, rest) = rest.split_at(q2);
    let (t5, rest) = rest.split_at(q2);
    let (t6, t7) = rest.split_at(q2);

    let c = f32x4::splat(simd, FRAC_1_SQRT_2_F32);
    for (((((c0, c1), (c2, c3)), ((c4, c5), (c6, c7))), (dr, di)),) in t0
        .as_chunks::<8>()
        .0
        .iter()
        .zip(t1.as_chunks::<8>().0.iter())
        .zip(
            t2.as_chunks::<8>()
                .0
                .iter()
                .zip(t3.as_chunks::<8>().0.iter()),
        )
        .zip(
            t4.as_chunks::<8>()
                .0
                .iter()
                .zip(t5.as_chunks::<8>().0.iter())
                .zip(
                    t6.as_chunks::<8>()
                        .0
                        .iter()
                        .zip(t7.as_chunks::<8>().0.iter()),
                ),
        )
        .zip(
            dst_re[..m]
                .as_chunks_mut::<32>()
                .0
                .iter_mut()
                .zip(dst_im[..m].as_chunks_mut::<32>().0.iter_mut()),
        )
        .map(|x| (x,))
    {
        let (r0, i0) =
            f32x4::from_slice(simd, &c0[..4]).deinterleave(f32x4::from_slice(simd, &c0[4..8]));
        let (r1, i1) =
            f32x4::from_slice(simd, &c1[..4]).deinterleave(f32x4::from_slice(simd, &c1[4..8]));
        let (r2, i2) =
            f32x4::from_slice(simd, &c2[..4]).deinterleave(f32x4::from_slice(simd, &c2[4..8]));
        let (r3, i3) =
            f32x4::from_slice(simd, &c3[..4]).deinterleave(f32x4::from_slice(simd, &c3[4..8]));
        let (r4, i4) =
            f32x4::from_slice(simd, &c4[..4]).deinterleave(f32x4::from_slice(simd, &c4[4..8]));
        let (r5, i5) =
            f32x4::from_slice(simd, &c5[..4]).deinterleave(f32x4::from_slice(simd, &c5[4..8]));
        let (r6, i6) =
            f32x4::from_slice(simd, &c6[..4]).deinterleave(f32x4::from_slice(simd, &c6[4..8]));
        let (r7, i7) =
            f32x4::from_slice(simd, &c7[..4]).deinterleave(f32x4::from_slice(simd, &c7[4..8]));

        let a0r = r0 + r4;
        let a0i = i0 + i4;
        let a1r = r0 - r4;
        let a1i = i0 - i4;
        let a2r = r2 + r6;
        let a2i = i2 + i6;
        let a3r = r2 - r6;
        let a3i = i2 - i6;
        let e0r = a0r + a2r;
        let e0i = a0i + a2i;
        let e2r = a0r - a2r;
        let e2i = a0i - a2i;
        let e1r = a1r + a3i;
        let e1i = a1i - a3r;
        let e3r = a1r - a3i;
        let e3i = a1i + a3r;

        let b0r = r1 + r5;
        let b0i = i1 + i5;
        let b1r = r1 - r5;
        let b1i = i1 - i5;
        let b2r = r3 + r7;
        let b2i = i3 + i7;
        let b3r = r3 - r7;
        let b3i = i3 - i7;
        let o0r = b0r + b2r;
        let o0i = b0i + b2i;
        let o2r = b0r - b2r;
        let o2i = b0i - b2i;
        let o1r = b1r + b3i;
        let o1i = b1i - b3r;
        let o3r = b1r - b3i;
        let o3i = b1i + b3r;

        let t1r = (o1r + o1i) * c;
        let t1i = (o1i - o1r) * c;
        let t2r = o2i;
        let t2i = -o2r;
        let t3r = (o3i - o3r) * c;
        let t3i = -(o3r + o3i) * c;

        store_eight_interleaved_f32x4(
            [
                e0r + o0r,
                e1r + t1r,
                e2r + t2r,
                e3r + t3r,
                e0r - o0r,
                e1r - t1r,
                e2r - t2r,
                e3r - t3r,
            ],
            dr,
        );
        store_eight_interleaved_f32x4(
            [
                e0i + o0i,
                e1i + t1i,
                e2i + t2i,
                e3i + t3i,
                e0i - o0i,
                e1i - t1i,
                e2i - t2i,
                e3i - t3i,
            ],
            di,
        );
    }
}

/// Pass 0 inverse Stockham Radix-8 SIMD reading from split-complex `(src_re, src_im)`.
#[inline(always)]
pub(crate) fn stockham_r8_pass0_split_inv_simd<S: Simd>(
    simd: S,
    src_re: &[f32],
    src_im: &[f32],
    dst_re: &mut [f32],
    dst_im: &mut [f32],
    m: usize,
) {
    let q = m / 8;
    let (sr0, rest) = src_re[..m].split_at(q);
    let (sr1, rest) = rest.split_at(q);
    let (sr2, rest) = rest.split_at(q);
    let (sr3, rest) = rest.split_at(q);
    let (sr4, rest) = rest.split_at(q);
    let (sr5, rest) = rest.split_at(q);
    let (sr6, sr7) = rest.split_at(q);

    let (si0, rest) = src_im[..m].split_at(q);
    let (si1, rest) = rest.split_at(q);
    let (si2, rest) = rest.split_at(q);
    let (si3, rest) = rest.split_at(q);
    let (si4, rest) = rest.split_at(q);
    let (si5, rest) = rest.split_at(q);
    let (si6, si7) = rest.split_at(q);

    let c = f32x4::splat(simd, FRAC_1_SQRT_2_F32);
    let blocks = m / 32;
    for b in 0..blocks {
        let off = b * 4;
        let r0 = f32x4::from_slice(simd, &sr0[off..off + 4]);
        let r1 = f32x4::from_slice(simd, &sr1[off..off + 4]);
        let r2 = f32x4::from_slice(simd, &sr2[off..off + 4]);
        let r3 = f32x4::from_slice(simd, &sr3[off..off + 4]);
        let r4 = f32x4::from_slice(simd, &sr4[off..off + 4]);
        let r5 = f32x4::from_slice(simd, &sr5[off..off + 4]);
        let r6 = f32x4::from_slice(simd, &sr6[off..off + 4]);
        let r7 = f32x4::from_slice(simd, &sr7[off..off + 4]);

        let i0 = f32x4::from_slice(simd, &si0[off..off + 4]);
        let i1 = f32x4::from_slice(simd, &si1[off..off + 4]);
        let i2 = f32x4::from_slice(simd, &si2[off..off + 4]);
        let i3 = f32x4::from_slice(simd, &si3[off..off + 4]);
        let i4 = f32x4::from_slice(simd, &si4[off..off + 4]);
        let i5 = f32x4::from_slice(simd, &si5[off..off + 4]);
        let i6 = f32x4::from_slice(simd, &si6[off..off + 4]);
        let i7 = f32x4::from_slice(simd, &si7[off..off + 4]);

        let a0r = r0 + r4;
        let a0i = i0 + i4;
        let a1r = r0 - r4;
        let a1i = i0 - i4;
        let a2r = r2 + r6;
        let a2i = i2 + i6;
        let a3r = r2 - r6;
        let a3i = i2 - i6;
        let e0r = a0r + a2r;
        let e0i = a0i + a2i;
        let e2r = a0r - a2r;
        let e2i = a0i - a2i;
        let e1r = a1r - a3i;
        let e1i = a1i + a3r;
        let e3r = a1r + a3i;
        let e3i = a1i - a3r;

        let b0r = r1 + r5;
        let b0i = i1 + i5;
        let b1r = r1 - r5;
        let b1i = i1 - i5;
        let b2r = r3 + r7;
        let b2i = i3 + i7;
        let b3r = r3 - r7;
        let b3i = i3 - i7;
        let o0r = b0r + b2r;
        let o0i = b0i + b2i;
        let o2r = b0r - b2r;
        let o2i = b0i - b2i;
        let o1r = b1r - b3i;
        let o1i = b1i + b3r;
        let o3r = b1r + b3i;
        let o3i = b1i - b3r;

        let t1r = (o1r - o1i) * c;
        let t1i = (o1r + o1i) * c;
        let t2r = -o2i;
        let t2i = o2r;
        let t3r = -(o3r + o3i) * c;
        let t3i = (o3r - o3i) * c;

        let out_off = b * 32;
        store_eight_interleaved_f32x4(
            [
                e0r + o0r,
                e1r + t1r,
                e2r + t2r,
                e3r + t3r,
                e0r - o0r,
                e1r - t1r,
                e2r - t2r,
                e3r - t3r,
            ],
            &mut dst_re[out_off..out_off + 32],
        );
        store_eight_interleaved_f32x4(
            [
                e0i + o0i,
                e1i + t1i,
                e2i + t2i,
                e3i + t3i,
                e0i - o0i,
                e1i - t1i,
                e2i - t2i,
                e3i - t3i,
            ],
            &mut dst_im[out_off..out_off + 32],
        );
    }
}

/// Helper: executes one SIMD Radix-4 butterfly on `(x0..x3)` with precomputed `(c1,s1,c2,s2,c3,s3)`.
macro_rules! radix4_butterfly_vec {
    ($a0r:expr, $a0i:expr, $x1r:expr, $x1i:expr, $x2r:expr, $x2i:expr, $x3r:expr, $x3i:expr,
     $c1:expr, $s1:expr, $c2:expr, $s2:expr, $c3:expr, $s3:expr, $inverse:expr) => {{
        let (a1r, a1i, a2r, a2i, a3r, a3i) = if !$inverse {
            (
                $x1r.mul_add($c1, $x1i * $s1),
                $x1i.mul_sub($c1, $x1r * $s1),
                $x2r.mul_add($c2, $x2i * $s2),
                $x2i.mul_sub($c2, $x2r * $s2),
                $x3r.mul_add($c3, $x3i * $s3),
                $x3i.mul_sub($c3, $x3r * $s3),
            )
        } else {
            (
                $x1r.mul_sub($c1, $x1i * $s1),
                $x1r.mul_add($s1, $x1i * $c1),
                $x2r.mul_sub($c2, $x2i * $s2),
                $x2r.mul_add($s2, $x2i * $c2),
                $x3r.mul_sub($c3, $x3i * $s3),
                $x3r.mul_add($s3, $x3i * $c3),
            )
        };
        let t0r = $a0r + a2r;
        let t0i = $a0i + a2i;
        let t1r = $a0r - a2r;
        let t1i = $a0i - a2i;
        let t2r = a1r + a3r;
        let t2i = a1i + a3i;
        let t3r = a1r - a3r;
        let t3i = a1i - a3i;
        if !$inverse {
            (
                t0r + t2r,
                t0i + t2i,
                t1r + t3i,
                t1i - t3r,
                t0r - t2r,
                t0i - t2i,
                t1r - t3i,
                t1i + t3r,
            )
        } else {
            (
                t0r + t2r,
                t0i + t2i,
                t1r - t3i,
                t1i + t3r,
                t0r - t2r,
                t0i - t2i,
                t1r + t3i,
                t1i - t3r,
            )
        }
    }};
}

/// Register-hoisted Stockham Radix-4 stage for `s == 4` (zero twiddle loads in loop).
#[inline(always)]
fn stockham_r4_s4_simd<S: Simd>(
    simd: S,
    src_re: &[f32],
    src_im: &[f32],
    dst_re: &mut [f32],
    dst_im: &mut [f32],
    m: usize,
    inverse: bool,
) {
    let qs = m / 4;
    let (c1, s1) = load_w1_f32x4(simd, 4, 0);
    let sq = FRAC_1_SQRT_2_F32;
    let c2 = f32x4::from_slice(simd, &[1.0f32, sq, 0.0, -sq]);
    let s2 = f32x4::from_slice(simd, &[0.0f32, sq, 1.0, sq]);
    let c3 = c1.mul_sub(c2, s1 * s2);
    let s3 = c1.mul_add(s2, s1 * c2);

    let (sr0, rest) = src_re[..m].split_at(qs);
    let (sr1, rest) = rest.split_at(qs);
    let (sr2, sr3) = rest.split_at(qs);
    let (si0, rest) = src_im[..m].split_at(qs);
    let (si1, rest) = rest.split_at(qs);
    let (si2, si3) = rest.split_at(qs);

    for ((((r0_k, r1_k), (r2_k, r3_k)), ((i0_k, i1_k), (i2_k, i3_k))), (dr_k, di_k)) in sr0
        .as_chunks::<4>()
        .0
        .iter()
        .zip(sr1.as_chunks::<4>().0.iter())
        .zip(
            sr2.as_chunks::<4>()
                .0
                .iter()
                .zip(sr3.as_chunks::<4>().0.iter()),
        )
        .zip(
            si0.as_chunks::<4>()
                .0
                .iter()
                .zip(si1.as_chunks::<4>().0.iter())
                .zip(
                    si2.as_chunks::<4>()
                        .0
                        .iter()
                        .zip(si3.as_chunks::<4>().0.iter()),
                ),
        )
        .zip(
            dst_re[..m]
                .as_chunks_mut::<16>()
                .0
                .iter_mut()
                .zip(dst_im[..m].as_chunks_mut::<16>().0.iter_mut()),
        )
    {
        let (y0r, y0i, y1r, y1i, y2r, y2i, y3r, y3i) = radix4_butterfly_vec!(
            f32x4::from_slice(simd, r0_k),
            f32x4::from_slice(simd, i0_k),
            f32x4::from_slice(simd, r1_k),
            f32x4::from_slice(simd, i1_k),
            f32x4::from_slice(simd, r2_k),
            f32x4::from_slice(simd, i2_k),
            f32x4::from_slice(simd, r3_k),
            f32x4::from_slice(simd, i3_k),
            c1,
            s1,
            c2,
            s2,
            c3,
            s3,
            inverse
        );
        y0r.store_slice(&mut dr_k[0..4]);
        y1r.store_slice(&mut dr_k[4..8]);
        y2r.store_slice(&mut dr_k[8..12]);
        y3r.store_slice(&mut dr_k[12..16]);
        y0i.store_slice(&mut di_k[0..4]);
        y1i.store_slice(&mut di_k[4..8]);
        y2i.store_slice(&mut di_k[8..12]);
        y3i.store_slice(&mut di_k[12..16]);
    }
}

/// Register-hoisted Stockham Radix-4 stage for `s == 8` (1 `f32x8` on AVX2/AVX-512, 2 `f32x4` on 4-lane).
#[inline(always)]
fn stockham_r4_s8_simd<S: Simd>(
    simd: S,
    src_re: &[f32],
    src_im: &[f32],
    dst_re: &mut [f32],
    dst_im: &mut [f32],
    m: usize,
    inverse: bool,
) {
    let qs = m / 4;
    let (c1_lo, s1_lo) = load_w1_f32x4(simd, 8, 0);
    let (c1_hi, s1_hi) = load_w1_f32x4(simd, 8, 4);
    let (c2_lo, s2_lo) = load_w1_f32x4(simd, 4, 0);
    let c2_hi = -s2_lo;
    let s2_hi = c2_lo;

    let (sr0, rest) = src_re[..m].split_at(qs);
    let (sr1, rest) = rest.split_at(qs);
    let (sr2, sr3) = rest.split_at(qs);
    let (si0, rest) = src_im[..m].split_at(qs);
    let (si1, rest) = rest.split_at(qs);
    let (si2, si3) = rest.split_at(qs);

    if S::f32s::LEN >= 8 {
        let c1 = c1_lo.combine(c1_hi);
        let s1 = s1_lo.combine(s1_hi);
        let c2 = c2_lo.combine(c2_hi);
        let s2 = s2_lo.combine(s2_hi);
        let c3 = c1.mul_sub(c2, s1 * s2);
        let s3 = c1.mul_add(s2, s1 * c2);

        for ((((r0_k, r1_k), (r2_k, r3_k)), ((i0_k, i1_k), (i2_k, i3_k))), (dr_k, di_k)) in sr0
            .as_chunks::<8>()
            .0
            .iter()
            .zip(sr1.as_chunks::<8>().0.iter())
            .zip(
                sr2.as_chunks::<8>()
                    .0
                    .iter()
                    .zip(sr3.as_chunks::<8>().0.iter()),
            )
            .zip(
                si0.as_chunks::<8>()
                    .0
                    .iter()
                    .zip(si1.as_chunks::<8>().0.iter())
                    .zip(
                        si2.as_chunks::<8>()
                            .0
                            .iter()
                            .zip(si3.as_chunks::<8>().0.iter()),
                    ),
            )
            .zip(
                dst_re[..m]
                    .as_chunks_mut::<32>()
                    .0
                    .iter_mut()
                    .zip(dst_im[..m].as_chunks_mut::<32>().0.iter_mut()),
            )
        {
            let (y0r, y0i, y1r, y1i, y2r, y2i, y3r, y3i) = radix4_butterfly_vec!(
                f32x8::from_slice(simd, r0_k),
                f32x8::from_slice(simd, i0_k),
                f32x8::from_slice(simd, r1_k),
                f32x8::from_slice(simd, i1_k),
                f32x8::from_slice(simd, r2_k),
                f32x8::from_slice(simd, i2_k),
                f32x8::from_slice(simd, r3_k),
                f32x8::from_slice(simd, i3_k),
                c1,
                s1,
                c2,
                s2,
                c3,
                s3,
                inverse
            );
            y0r.store_slice(&mut dr_k[0..8]);
            y1r.store_slice(&mut dr_k[8..16]);
            y2r.store_slice(&mut dr_k[16..24]);
            y3r.store_slice(&mut dr_k[24..32]);
            y0i.store_slice(&mut di_k[0..8]);
            y1i.store_slice(&mut di_k[8..16]);
            y2i.store_slice(&mut di_k[16..24]);
            y3i.store_slice(&mut di_k[24..32]);
        }
        return;
    }

    let c3_lo = c1_lo.mul_sub(c2_lo, s1_lo * s2_lo);
    let s3_lo = c1_lo.mul_add(s2_lo, s1_lo * c2_lo);
    let c3_hi = c1_hi.mul_sub(c2_hi, s1_hi * s2_hi);
    let s3_hi = c1_hi.mul_add(s2_hi, s1_hi * c2_hi);

    for ((((r0_k, r1_k), (r2_k, r3_k)), ((i0_k, i1_k), (i2_k, i3_k))), (dr_k, di_k)) in sr0
        .as_chunks::<8>()
        .0
        .iter()
        .zip(sr1.as_chunks::<8>().0.iter())
        .zip(
            sr2.as_chunks::<8>()
                .0
                .iter()
                .zip(sr3.as_chunks::<8>().0.iter()),
        )
        .zip(
            si0.as_chunks::<8>()
                .0
                .iter()
                .zip(si1.as_chunks::<8>().0.iter())
                .zip(
                    si2.as_chunks::<8>()
                        .0
                        .iter()
                        .zip(si3.as_chunks::<8>().0.iter()),
                ),
        )
        .zip(
            dst_re[..m]
                .as_chunks_mut::<32>()
                .0
                .iter_mut()
                .zip(dst_im[..m].as_chunks_mut::<32>().0.iter_mut()),
        )
    {
        let (y0r, y0i, y1r, y1i, y2r, y2i, y3r, y3i) = radix4_butterfly_vec!(
            f32x4::from_slice(simd, &r0_k[..4]),
            f32x4::from_slice(simd, &i0_k[..4]),
            f32x4::from_slice(simd, &r1_k[..4]),
            f32x4::from_slice(simd, &i1_k[..4]),
            f32x4::from_slice(simd, &r2_k[..4]),
            f32x4::from_slice(simd, &i2_k[..4]),
            f32x4::from_slice(simd, &r3_k[..4]),
            f32x4::from_slice(simd, &i3_k[..4]),
            c1_lo,
            s1_lo,
            c2_lo,
            s2_lo,
            c3_lo,
            s3_lo,
            inverse
        );
        y0r.store_slice(&mut dr_k[0..4]);
        y1r.store_slice(&mut dr_k[8..12]);
        y2r.store_slice(&mut dr_k[16..20]);
        y3r.store_slice(&mut dr_k[24..28]);
        y0i.store_slice(&mut di_k[0..4]);
        y1i.store_slice(&mut di_k[8..12]);
        y2i.store_slice(&mut di_k[16..20]);
        y3i.store_slice(&mut di_k[24..28]);

        let (y0r, y0i, y1r, y1i, y2r, y2i, y3r, y3i) = radix4_butterfly_vec!(
            f32x4::from_slice(simd, &r0_k[4..8]),
            f32x4::from_slice(simd, &i0_k[4..8]),
            f32x4::from_slice(simd, &r1_k[4..8]),
            f32x4::from_slice(simd, &i1_k[4..8]),
            f32x4::from_slice(simd, &r2_k[4..8]),
            f32x4::from_slice(simd, &i2_k[4..8]),
            f32x4::from_slice(simd, &r3_k[4..8]),
            f32x4::from_slice(simd, &i3_k[4..8]),
            c1_hi,
            s1_hi,
            c2_hi,
            s2_hi,
            c3_hi,
            s3_hi,
            inverse
        );
        y0r.store_slice(&mut dr_k[4..8]);
        y1r.store_slice(&mut dr_k[12..16]);
        y2r.store_slice(&mut dr_k[20..24]);
        y3r.store_slice(&mut dr_k[28..32]);
        y0i.store_slice(&mut di_k[4..8]);
        y1i.store_slice(&mut di_k[12..16]);
        y2i.store_slice(&mut di_k[20..24]);
        y3i.store_slice(&mut di_k[28..32]);
    }
}

/// Processes one half (`0..h` or `h..s`) of a Stockham Radix-4 block at native SIMD width.
#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn stockham_r4_half_native<S: Simd>(
    simd: S,
    r0: &[f32],
    r1: &[f32],
    r2: &[f32],
    r3: &[f32],
    i0: &[f32],
    i1: &[f32],
    i2: &[f32],
    i3: &[f32],
    dr0: &mut [f32],
    dr1: &mut [f32],
    dr2: &mut [f32],
    dr3: &mut [f32],
    di0: &mut [f32],
    di1: &mut [f32],
    di2: &mut [f32],
    di3: &mut [f32],
    s: usize,
    h: usize,
    second_half: bool,
    inverse: bool,
) {
    let lanes = S::f32s::LEN;
    #[cfg(not(feature = "compact-fft-rom"))]
    let (w1c_all, w1s_all) = tw_w1_slices(s);
    #[cfg(not(feature = "compact-fft-rom"))]
    let (w1c, w1s) = if !second_half {
        (&w1c_all[..h], &w1s_all[..h])
    } else {
        (&w1c_all[h..s], &w1s_all[h..s])
    };
    #[cfg(not(feature = "compact-fft-rom"))]
    let (w2c, w2s) = tw_w1_slices(h);

    let mut off = 0usize;
    while off < h {
        #[cfg(not(feature = "compact-fft-rom"))]
        let (c1, s1, c2_base, s2_base) = (
            S::f32s::from_slice(simd, &w1c[off..off + lanes]),
            S::f32s::from_slice(simd, &w1s[off..off + lanes]),
            S::f32s::from_slice(simd, &w2c[off..off + lanes]),
            S::f32s::from_slice(simd, &w2s[off..off + lanes]),
        );
        #[cfg(feature = "compact-fft-rom")]
        let (c1, s1, c2_base, s2_base) = {
            let (c1, s1) = load_w1_vec(simd, s, if !second_half { off } else { h + off });
            let (c2b, s2b) = load_w1_vec(simd, h, off);
            (c1, s1, c2b, s2b)
        };

        let (c2, s2) = if !second_half {
            (c2_base, s2_base)
        } else {
            (-s2_base, c2_base)
        };
        let c3 = c1.mul_sub(c2, s1 * s2);
        let s3 = c1.mul_add(s2, s1 * c2);

        let end = off + lanes;
        let (y0r, y0i, y1r, y1i, y2r, y2i, y3r, y3i) = radix4_butterfly_vec!(
            S::f32s::from_slice(simd, &r0[off..end]),
            S::f32s::from_slice(simd, &i0[off..end]),
            S::f32s::from_slice(simd, &r1[off..end]),
            S::f32s::from_slice(simd, &i1[off..end]),
            S::f32s::from_slice(simd, &r2[off..end]),
            S::f32s::from_slice(simd, &i2[off..end]),
            S::f32s::from_slice(simd, &r3[off..end]),
            S::f32s::from_slice(simd, &i3[off..end]),
            c1,
            s1,
            c2,
            s2,
            c3,
            s3,
            inverse
        );
        y0r.store_slice(&mut dr0[off..end]);
        y1r.store_slice(&mut dr1[off..end]);
        y2r.store_slice(&mut dr2[off..end]);
        y3r.store_slice(&mut dr3[off..end]);
        y0i.store_slice(&mut di0[off..end]);
        y1i.store_slice(&mut di1[off..end]);
        y2i.store_slice(&mut di2[off..end]);
        y3i.store_slice(&mut di3[off..end]);
        off = end;
    }
}

/// General SIMD Stockham Radix-4 stage (`s >= 4`) writing split-complex `(dst_re, dst_im)`.
#[allow(clippy::too_many_arguments)]
#[inline(always)]
pub(crate) fn stockham_r4_stage_simd<S: Simd>(
    simd: S,
    src_re: &[f32],
    src_im: &[f32],
    dst_re: &mut [f32],
    dst_im: &mut [f32],
    m: usize,
    s: usize,
    inverse: bool,
) {
    if s == 4 {
        stockham_r4_s4_simd(simd, src_re, src_im, dst_re, dst_im, m, inverse);
        return;
    }
    if s == 8 {
        stockham_r4_s8_simd(simd, src_re, src_im, dst_re, dst_im, m, inverse);
        return;
    }

    let lanes = S::f32s::LEN;
    let h = s / 2;
    let qs = m / 4;
    let (sr0, rest) = src_re[..m].split_at(qs);
    let (sr1, rest) = rest.split_at(qs);
    let (sr2, sr3) = rest.split_at(qs);
    let (si0, rest) = src_im[..m].split_at(qs);
    let (si1, rest) = rest.split_at(qs);
    let (si2, si3) = rest.split_at(qs);

    if h == 8 && lanes > 8 {
        // Handles `s == 16` on 16-lane (AVX-512) targets via `f32x8` without scalar fallback.
        let (c1_lo, s1_lo) = load_w1_f32x8(simd, 16, 0);
        let (c1_hi, s1_hi) = load_w1_f32x8(simd, 16, 8);
        let (c2_lo, s2_lo) = load_w1_f32x8(simd, 8, 0);
        let (c2_hi, s2_hi) = (-s2_lo, c2_lo);
        let (c3_lo, s3_lo) = (
            c1_lo.mul_sub(c2_lo, s1_lo * s2_lo),
            c1_lo.mul_add(s2_lo, s1_lo * c2_lo),
        );
        let (c3_hi, s3_hi) = (
            c1_hi.mul_sub(c2_hi, s1_hi * s2_hi),
            c1_hi.mul_add(s2_hi, s1_hi * c2_hi),
        );
        for ((((r0_k, r1_k), (r2_k, r3_k)), ((i0_k, i1_k), (i2_k, i3_k))), (dr_k, di_k)) in sr0
            .as_chunks::<16>()
            .0
            .iter()
            .zip(sr1.as_chunks::<16>().0.iter())
            .zip(
                sr2.as_chunks::<16>()
                    .0
                    .iter()
                    .zip(sr3.as_chunks::<16>().0.iter()),
            )
            .zip(
                si0.as_chunks::<16>()
                    .0
                    .iter()
                    .zip(si1.as_chunks::<16>().0.iter())
                    .zip(
                        si2.as_chunks::<16>()
                            .0
                            .iter()
                            .zip(si3.as_chunks::<16>().0.iter()),
                    ),
            )
            .zip(
                dst_re[..m]
                    .as_chunks_mut::<64>()
                    .0
                    .iter_mut()
                    .zip(dst_im[..m].as_chunks_mut::<64>().0.iter_mut()),
            )
        {
            let (y0r, y0i, y1r, y1i, y2r, y2i, y3r, y3i) = radix4_butterfly_vec!(
                f32x8::from_slice(simd, &r0_k[..8]),
                f32x8::from_slice(simd, &i0_k[..8]),
                f32x8::from_slice(simd, &r1_k[..8]),
                f32x8::from_slice(simd, &i1_k[..8]),
                f32x8::from_slice(simd, &r2_k[..8]),
                f32x8::from_slice(simd, &i2_k[..8]),
                f32x8::from_slice(simd, &r3_k[..8]),
                f32x8::from_slice(simd, &i3_k[..8]),
                c1_lo,
                s1_lo,
                c2_lo,
                s2_lo,
                c3_lo,
                s3_lo,
                inverse
            );
            y0r.store_slice(&mut dr_k[0..8]);
            y1r.store_slice(&mut dr_k[16..24]);
            y2r.store_slice(&mut dr_k[32..40]);
            y3r.store_slice(&mut dr_k[48..56]);
            y0i.store_slice(&mut di_k[0..8]);
            y1i.store_slice(&mut di_k[16..24]);
            y2i.store_slice(&mut di_k[32..40]);
            y3i.store_slice(&mut di_k[48..56]);

            let (y0r, y0i, y1r, y1i, y2r, y2i, y3r, y3i) = radix4_butterfly_vec!(
                f32x8::from_slice(simd, &r0_k[8..16]),
                f32x8::from_slice(simd, &i0_k[8..16]),
                f32x8::from_slice(simd, &r1_k[8..16]),
                f32x8::from_slice(simd, &i1_k[8..16]),
                f32x8::from_slice(simd, &r2_k[8..16]),
                f32x8::from_slice(simd, &i2_k[8..16]),
                f32x8::from_slice(simd, &r3_k[8..16]),
                f32x8::from_slice(simd, &i3_k[8..16]),
                c1_hi,
                s1_hi,
                c2_hi,
                s2_hi,
                c3_hi,
                s3_hi,
                inverse
            );
            y0r.store_slice(&mut dr_k[8..16]);
            y1r.store_slice(&mut dr_k[24..32]);
            y2r.store_slice(&mut dr_k[40..48]);
            y3r.store_slice(&mut dr_k[56..64]);
            y0i.store_slice(&mut di_k[8..16]);
            y1i.store_slice(&mut di_k[24..32]);
            y2i.store_slice(&mut di_k[40..48]);
            y3i.store_slice(&mut di_k[56..64]);
        }
        return;
    }

    if h < lanes || !h.is_multiple_of(lanes) || lanes > 16 {
        stockham_r4_stage_scalar(src_re, src_im, dst_re, dst_im, m, s, inverse);
        return;
    }

    for ((((r0_k, r1_k), (r2_k, r3_k)), ((i0_k, i1_k), (i2_k, i3_k))), (dr_k, di_k)) in sr0
        .chunks_exact(s)
        .zip(sr1.chunks_exact(s))
        .zip(sr2.chunks_exact(s).zip(sr3.chunks_exact(s)))
        .zip(
            si0.chunks_exact(s)
                .zip(si1.chunks_exact(s))
                .zip(si2.chunks_exact(s).zip(si3.chunks_exact(s))),
        )
        .zip(
            dst_re[..m]
                .chunks_exact_mut(4 * s)
                .zip(dst_im[..m].chunks_exact_mut(4 * s)),
        )
    {
        let (dr0, rest) = dr_k.split_at_mut(s);
        let (dr1, rest) = rest.split_at_mut(s);
        let (dr2, dr3) = rest.split_at_mut(s);
        let (di0, rest) = di_k.split_at_mut(s);
        let (di1, rest) = rest.split_at_mut(s);
        let (di2, di3) = rest.split_at_mut(s);

        stockham_r4_half_native(
            simd,
            &r0_k[..h],
            &r1_k[..h],
            &r2_k[..h],
            &r3_k[..h],
            &i0_k[..h],
            &i1_k[..h],
            &i2_k[..h],
            &i3_k[..h],
            &mut dr0[..h],
            &mut dr1[..h],
            &mut dr2[..h],
            &mut dr3[..h],
            &mut di0[..h],
            &mut di1[..h],
            &mut di2[..h],
            &mut di3[..h],
            s,
            h,
            false,
            inverse,
        );
        stockham_r4_half_native(
            simd,
            &r0_k[h..s],
            &r1_k[h..s],
            &r2_k[h..s],
            &r3_k[h..s],
            &i0_k[h..s],
            &i1_k[h..s],
            &i2_k[h..s],
            &i3_k[h..s],
            &mut dr0[h..s],
            &mut dr1[h..s],
            &mut dr2[h..s],
            &mut dr3[h..s],
            &mut di0[h..s],
            &mut di1[h..s],
            &mut di2[h..s],
            &mut di3[h..s],
            s,
            h,
            true,
            inverse,
        );
    }
}

/// Final SIMD inverse Stockham Radix-4 stage (`q == 1`, `s == m / 4 >= 8`), fusing
/// split-complex -> interleaved real output directly into `time_out[..2*m]`.
#[inline(always)]
pub(crate) fn stockham_r4_final_inv_interleave_simd<S: Simd>(
    simd: S,
    src_re: &[f32],
    src_im: &[f32],
    time_out: &mut [f32],
    m: usize,
) {
    let s = m / 4;
    let h = s / 2;
    let lanes = S::f32s::LEN;

    let (sr0, rest) = src_re[..m].split_at(s);
    let (sr1, rest) = rest.split_at(s);
    let (sr2, sr3) = rest.split_at(s);
    let (si0, rest) = src_im[..m].split_at(s);
    let (si1, rest) = rest.split_at(s);
    let (si2, si3) = rest.split_at(s);

    let s2_out = 2 * s;
    let (o0, rest) = time_out[..2 * m].split_at_mut(s2_out);
    let (o1, rest) = rest.split_at_mut(s2_out);
    let (o2, o3) = rest.split_at_mut(s2_out);

    if s == 8 && lanes >= 8 {
        let (c1_lo, s1_lo) = load_w1_f32x4(simd, 8, 0);
        let (c1_hi, s1_hi) = load_w1_f32x4(simd, 8, 4);
        let (c2_lo, s2_lo) = load_w1_f32x4(simd, 4, 0);
        let c1 = c1_lo.combine(c1_hi);
        let s1 = s1_lo.combine(s1_hi);
        let c2 = c2_lo.combine(-s2_lo);
        let s2 = s2_lo.combine(c2_lo);
        let c3 = c1.mul_sub(c2, s1 * s2);
        let s3 = c1.mul_add(s2, s1 * c2);

        let (y0r, y0i, y1r, y1i, y2r, y2i, y3r, y3i) = radix4_butterfly_vec!(
            f32x8::from_slice(simd, sr0),
            f32x8::from_slice(simd, si0),
            f32x8::from_slice(simd, sr1),
            f32x8::from_slice(simd, si1),
            f32x8::from_slice(simd, sr2),
            f32x8::from_slice(simd, si2),
            f32x8::from_slice(simd, sr3),
            f32x8::from_slice(simd, si3),
            c1,
            s1,
            c2,
            s2,
            c3,
            s3,
            true
        );
        let (l0, h0) = y0r.interleave(y0i);
        let (l1, h1) = y1r.interleave(y1i);
        let (l2, h2) = y2r.interleave(y2i);
        let (l3, h3) = y3r.interleave(y3i);
        l0.store_slice(&mut o0[..8]);
        h0.store_slice(&mut o0[8..16]);
        l1.store_slice(&mut o1[..8]);
        h1.store_slice(&mut o1[8..16]);
        l2.store_slice(&mut o2[..8]);
        h2.store_slice(&mut o2[8..16]);
        l3.store_slice(&mut o3[..8]);
        h3.store_slice(&mut o3[8..16]);
        return;
    }

    if h == 8 && lanes > 8 {
        let (c1_lo, s1_lo) = load_w1_f32x8(simd, 16, 0);
        let (c1_hi, s1_hi) = load_w1_f32x8(simd, 16, 8);
        let (c2_lo, s2_lo) = load_w1_f32x8(simd, 8, 0);
        let (c2_hi, s2_hi) = (-s2_lo, c2_lo);
        let (c3_lo, s3_lo) = (
            c1_lo.mul_sub(c2_lo, s1_lo * s2_lo),
            c1_lo.mul_add(s2_lo, s1_lo * c2_lo),
        );
        let (c3_hi, s3_hi) = (
            c1_hi.mul_sub(c2_hi, s1_hi * s2_hi),
            c1_hi.mul_add(s2_hi, s1_hi * c2_hi),
        );
        let (y0r, y0i, y1r, y1i, y2r, y2i, y3r, y3i) = radix4_butterfly_vec!(
            f32x8::from_slice(simd, &sr0[..8]),
            f32x8::from_slice(simd, &si0[..8]),
            f32x8::from_slice(simd, &sr1[..8]),
            f32x8::from_slice(simd, &si1[..8]),
            f32x8::from_slice(simd, &sr2[..8]),
            f32x8::from_slice(simd, &si2[..8]),
            f32x8::from_slice(simd, &sr3[..8]),
            f32x8::from_slice(simd, &si3[..8]),
            c1_lo,
            s1_lo,
            c2_lo,
            s2_lo,
            c3_lo,
            s3_lo,
            true
        );
        let (l0, h0) = y0r.interleave(y0i);
        let (l1, h1) = y1r.interleave(y1i);
        let (l2, h2) = y2r.interleave(y2i);
        let (l3, h3) = y3r.interleave(y3i);
        l0.store_slice(&mut o0[0..8]);
        h0.store_slice(&mut o0[8..16]);
        l1.store_slice(&mut o1[0..8]);
        h1.store_slice(&mut o1[8..16]);
        l2.store_slice(&mut o2[0..8]);
        h2.store_slice(&mut o2[8..16]);
        l3.store_slice(&mut o3[0..8]);
        h3.store_slice(&mut o3[8..16]);

        let (y0r, y0i, y1r, y1i, y2r, y2i, y3r, y3i) = radix4_butterfly_vec!(
            f32x8::from_slice(simd, &sr0[8..16]),
            f32x8::from_slice(simd, &si0[8..16]),
            f32x8::from_slice(simd, &sr1[8..16]),
            f32x8::from_slice(simd, &si1[8..16]),
            f32x8::from_slice(simd, &sr2[8..16]),
            f32x8::from_slice(simd, &si2[8..16]),
            f32x8::from_slice(simd, &sr3[8..16]),
            f32x8::from_slice(simd, &si3[8..16]),
            c1_hi,
            s1_hi,
            c2_hi,
            s2_hi,
            c3_hi,
            s3_hi,
            true
        );
        let (l0, h0) = y0r.interleave(y0i);
        let (l1, h1) = y1r.interleave(y1i);
        let (l2, h2) = y2r.interleave(y2i);
        let (l3, h3) = y3r.interleave(y3i);
        l0.store_slice(&mut o0[16..24]);
        h0.store_slice(&mut o0[24..32]);
        l1.store_slice(&mut o1[16..24]);
        h1.store_slice(&mut o1[24..32]);
        l2.store_slice(&mut o2[16..24]);
        h2.store_slice(&mut o2[24..32]);
        l3.store_slice(&mut o3[16..24]);
        h3.store_slice(&mut o3[24..32]);
        return;
    }

    if h < lanes || !h.is_multiple_of(lanes) || lanes > 16 {
        stockham_r4_final_inv_interleave_scalar(src_re, src_im, time_out, m);
        return;
    }

    #[cfg(not(feature = "compact-fft-rom"))]
    let (w1c_all, w1s_all) = tw_w1_slices(s);
    #[cfg(not(feature = "compact-fft-rom"))]
    let (w2c, w2s) = tw_w1_slices(h);

    for second_half in [false, true] {
        let base_j = if !second_half { 0 } else { h };
        let mut off = 0usize;
        while off < h {
            let j = base_j + off;
            let j_end = j + lanes;
            #[cfg(not(feature = "compact-fft-rom"))]
            let (c1, s1, c2_base, s2_base) = (
                S::f32s::from_slice(simd, &w1c_all[j..j_end]),
                S::f32s::from_slice(simd, &w1s_all[j..j_end]),
                S::f32s::from_slice(simd, &w2c[off..off + lanes]),
                S::f32s::from_slice(simd, &w2s[off..off + lanes]),
            );
            #[cfg(feature = "compact-fft-rom")]
            let (c1, s1, c2_base, s2_base) = {
                let (c1, s1) = load_w1_vec(simd, s, j);
                let (c2b, s2b) = load_w1_vec(simd, h, off);
                (c1, s1, c2b, s2b)
            };

            let (c2, s2) = if !second_half {
                (c2_base, s2_base)
            } else {
                (-s2_base, c2_base)
            };
            let c3 = c1.mul_sub(c2, s1 * s2);
            let s3 = c1.mul_add(s2, s1 * c2);

            let (y0r, y0i, y1r, y1i, y2r, y2i, y3r, y3i) = radix4_butterfly_vec!(
                S::f32s::from_slice(simd, &sr0[j..j_end]),
                S::f32s::from_slice(simd, &si0[j..j_end]),
                S::f32s::from_slice(simd, &sr1[j..j_end]),
                S::f32s::from_slice(simd, &si1[j..j_end]),
                S::f32s::from_slice(simd, &sr2[j..j_end]),
                S::f32s::from_slice(simd, &si2[j..j_end]),
                S::f32s::from_slice(simd, &sr3[j..j_end]),
                S::f32s::from_slice(simd, &si3[j..j_end]),
                c1,
                s1,
                c2,
                s2,
                c3,
                s3,
                true
            );
            let out_start = 2 * j;
            let out_mid = out_start + lanes;
            let out_end = out_mid + lanes;
            let (l0, h0) = y0r.interleave(y0i);
            let (l1, h1) = y1r.interleave(y1i);
            let (l2, h2) = y2r.interleave(y2i);
            let (l3, h3) = y3r.interleave(y3i);
            l0.store_slice(&mut o0[out_start..out_mid]);
            h0.store_slice(&mut o0[out_mid..out_end]);
            l1.store_slice(&mut o1[out_start..out_mid]);
            h1.store_slice(&mut o1[out_mid..out_end]);
            l2.store_slice(&mut o2[out_start..out_mid]);
            h2.store_slice(&mut o2[out_mid..out_end]);
            l3.store_slice(&mut o3[out_start..out_mid]);
            h3.store_slice(&mut o3[out_mid..out_end]);

            off += lanes;
        }
    }
}
