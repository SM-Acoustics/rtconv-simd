// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! Cache- and register-tiled SIMD FDL segment accumulators (`2p`, `stream`, `tiled`).

use super::cmac_basic::{cmac_vec, cmac_vec_2p};
use super::cmac_fdl_scalar::accum_fdl_seg_scalar_1;
use fearless_simd::{Simd, prelude::*};

#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub(super) fn accum_fdl_seg_2p_vec<S: Simd>(
    simd: S,
    acc_re: &mut [f32],
    acc_im: &mut [f32],
    fdl_re: &[f32],
    fdl_im: &[f32],
    ir_re: &[f32],
    ir_im: &[f32],
    bins: usize,
) {
    let total = fdl_re.len();
    let step2 = bins * 2;
    let mut off = 0;
    while off + step2 <= total {
        let f_end = total - off;
        let f_start = f_end - step2;
        cmac_vec_2p(
            simd,
            acc_re,
            acc_im,
            &fdl_re[f_start..f_end],
            &fdl_im[f_start..f_end],
            &ir_re[off..off + step2],
            &ir_im[off..off + step2],
            bins,
        );
        off += step2;
    }
    if off + bins <= total {
        let f_end = total - off;
        let f_start = f_end - bins;
        cmac_vec(
            simd,
            acc_re,
            acc_im,
            &fdl_re[f_start..f_end],
            &fdl_im[f_start..f_end],
            &ir_re[off..off + bins],
            &ir_im[off..off + bins],
        );
    }
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub(super) fn accum_fdl_seg_stream_vec<S: Simd>(
    simd: S,
    acc_re: &mut [f32],
    acc_im: &mut [f32],
    fdl_re: &[f32],
    fdl_im: &[f32],
    ir_re: &[f32],
    ir_im: &[f32],
    bins: usize,
) {
    for (((xr_row, xi_row), hr_row), hi_row) in fdl_re
        .chunks_exact(bins)
        .rev()
        .zip(fdl_im.chunks_exact(bins).rev())
        .zip(ir_re.chunks_exact(bins))
        .zip(ir_im.chunks_exact(bins))
    {
        cmac_vec(simd, acc_re, acc_im, xr_row, xi_row, hr_row, hi_row);
    }
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub(super) fn cmac_fdl_seg_vec_tiled<S: Simd>(
    simd: S,
    acc_re: &mut [f32],
    acc_im: &mut [f32],
    fdl_re: &[f32],
    fdl_im: &[f32],
    ir_re: &[f32],
    ir_im: &[f32],
    bins: usize,
) {
    let n = acc_re.len().min(acc_im.len());
    let lanes = S::f32s::LEN;
    let two_lanes = lanes * 2;
    let main_len = (n / two_lanes) * two_lanes;
    let strip_elems = (2048 / bins).max(1) * bins;
    let total = fdl_re.len();
    let mut off = 0;
    while off < total {
        let len = (total - off).min(strip_elems);
        let f_end = total - off;
        let f_start = f_end - len;
        let f_re = &fdl_re[f_start..f_end];
        let f_im = &fdl_im[f_start..f_end];
        let i_re = &ir_re[off..off + len];
        let i_im = &ir_im[off..off + len];

        let mut k = 0;
        while k < main_len {
            let mut ar0 = S::f32s::from_slice(simd, &acc_re[k..k + lanes]);
            let mut ai0 = S::f32s::from_slice(simd, &acc_im[k..k + lanes]);
            let mut ar1 = S::f32s::from_slice(simd, &acc_re[k + lanes..k + two_lanes]);
            let mut ai1 = S::f32s::from_slice(simd, &acc_im[k + lanes..k + two_lanes]);

            accum_fdl_seg_2x(
                simd, &mut ar0, &mut ai0, &mut ar1, &mut ai1, f_re, f_im, i_re, i_im, bins, k,
            );

            ar0.store_slice(&mut acc_re[k..k + lanes]);
            ai0.store_slice(&mut acc_im[k..k + lanes]);
            ar1.store_slice(&mut acc_re[k + lanes..k + two_lanes]);
            ai1.store_slice(&mut acc_im[k + lanes..k + two_lanes]);
            k += two_lanes;
        }

        if k + lanes <= n {
            let mut ar = S::f32s::from_slice(simd, &acc_re[k..k + lanes]);
            let mut ai = S::f32s::from_slice(simd, &acc_im[k..k + lanes]);
            accum_fdl_seg_1x(simd, &mut ar, &mut ai, f_re, f_im, i_re, i_im, bins, k);
            ar.store_slice(&mut acc_re[k..k + lanes]);
            ai.store_slice(&mut acc_im[k..k + lanes]);
            k += lanes;
        }

        while k < n {
            let mut ar = acc_re[k];
            let mut ai = acc_im[k];
            accum_fdl_seg_scalar_1(&mut ar, &mut ai, f_re, f_im, i_re, i_im, bins, k);
            acc_re[k] = ar;
            acc_im[k] = ai;
            k += 1;
        }
        off += len;
    }
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn accum_fdl_seg_2x<S: Simd>(
    simd: S,
    ar0: &mut S::f32s,
    ai0: &mut S::f32s,
    ar1: &mut S::f32s,
    ai1: &mut S::f32s,
    fdl_re: &[f32],
    fdl_im: &[f32],
    ir_re: &[f32],
    ir_im: &[f32],
    bins: usize,
    k: usize,
) {
    let lanes = S::f32s::LEN;
    let two_lanes = lanes * 2;
    for (((xr_row, xi_row), hr_row), hi_row) in fdl_re
        .chunks_exact(bins)
        .rev()
        .zip(fdl_im.chunks_exact(bins).rev())
        .zip(ir_re.chunks_exact(bins))
        .zip(ir_im.chunks_exact(bins))
    {
        let (xr0_s, xr1_s) = xr_row[k..k + two_lanes].split_at(lanes);
        let (xi0_s, xi1_s) = xi_row[k..k + two_lanes].split_at(lanes);
        let (hr0_s, hr1_s) = hr_row[k..k + two_lanes].split_at(lanes);
        let (hi0_s, hi1_s) = hi_row[k..k + two_lanes].split_at(lanes);

        let xr0 = S::f32s::from_slice(simd, xr0_s);
        let xi0 = S::f32s::from_slice(simd, xi0_s);
        let hr0 = S::f32s::from_slice(simd, hr0_s);
        let hi0 = S::f32s::from_slice(simd, hi0_s);
        *ar0 = (-xi0).mul_add(hi0, xr0.mul_add(hr0, *ar0));
        *ai0 = xi0.mul_add(hr0, xr0.mul_add(hi0, *ai0));

        let xr1 = S::f32s::from_slice(simd, xr1_s);
        let xi1 = S::f32s::from_slice(simd, xi1_s);
        let hr1 = S::f32s::from_slice(simd, hr1_s);
        let hi1 = S::f32s::from_slice(simd, hi1_s);
        *ar1 = (-xi1).mul_add(hi1, xr1.mul_add(hr1, *ar1));
        *ai1 = xi1.mul_add(hr1, xr1.mul_add(hi1, *ai1));
    }
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn accum_fdl_seg_1x<S: Simd>(
    simd: S,
    ar: &mut S::f32s,
    ai: &mut S::f32s,
    fdl_re: &[f32],
    fdl_im: &[f32],
    ir_re: &[f32],
    ir_im: &[f32],
    bins: usize,
    k: usize,
) {
    let lanes = S::f32s::LEN;
    for (((xr_row, xi_row), hr_row), hi_row) in fdl_re
        .chunks_exact(bins)
        .rev()
        .zip(fdl_im.chunks_exact(bins).rev())
        .zip(ir_re.chunks_exact(bins))
        .zip(ir_im.chunks_exact(bins))
    {
        let xr = S::f32s::from_slice(simd, &xr_row[k..k + lanes]);
        let xi = S::f32s::from_slice(simd, &xi_row[k..k + lanes]);
        let hr = S::f32s::from_slice(simd, &hr_row[k..k + lanes]);
        let hi = S::f32s::from_slice(simd, &hi_row[k..k + lanes]);
        *ar = (-xi).mul_add(hi, xr.mul_add(hr, *ar));
        *ai = xi.mul_add(hr, xr.mul_add(hi, *ai));
    }
}
