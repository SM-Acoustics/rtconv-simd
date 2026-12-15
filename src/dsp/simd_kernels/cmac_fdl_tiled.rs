// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! Cache- and register-tiled SIMD FDL segment accumulators (`2p`, `stream`, `tiled`).

use super::cmac_basic::{cmac_vec, cmac_vec_2p};
use super::cmac_fdl_scalar::accum_fdl_seg_scalar_1;
use super::lane::{lanes, ld, st};
use rtcore_dsp::simd::{FloatVec, Isa};

#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub(super) fn accum_fdl_seg_2p_vec<I: Isa>(
    isa: I,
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
            isa,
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
            isa,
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
pub(super) fn accum_fdl_seg_stream_vec<I: Isa>(
    isa: I,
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
        cmac_vec(isa, acc_re, acc_im, xr_row, xi_row, hr_row, hi_row);
    }
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub(super) fn cmac_fdl_seg_vec_tiled<I: Isa>(
    isa: I,
    acc_re: &mut [f32],
    acc_im: &mut [f32],
    fdl_re: &[f32],
    fdl_im: &[f32],
    ir_re: &[f32],
    ir_im: &[f32],
    bins: usize,
) {
    let n = acc_re.len().min(acc_im.len());
    let lanes = lanes::<I>();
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
            let mut ar0 = ld(isa, &acc_re[k..k + lanes]);
            let mut ai0 = ld(isa, &acc_im[k..k + lanes]);
            let mut ar1 = ld(isa, &acc_re[k + lanes..k + two_lanes]);
            let mut ai1 = ld(isa, &acc_im[k + lanes..k + two_lanes]);

            accum_fdl_seg_2x(
                isa, &mut ar0, &mut ai0, &mut ar1, &mut ai1, f_re, f_im, i_re, i_im, bins, k,
            );

            st::<I>(ar0, &mut acc_re[k..k + lanes]);
            st::<I>(ai0, &mut acc_im[k..k + lanes]);
            st::<I>(ar1, &mut acc_re[k + lanes..k + two_lanes]);
            st::<I>(ai1, &mut acc_im[k + lanes..k + two_lanes]);
            k += two_lanes;
        }

        if k + lanes <= n {
            let mut ar = ld(isa, &acc_re[k..k + lanes]);
            let mut ai = ld(isa, &acc_im[k..k + lanes]);
            accum_fdl_seg_1x(isa, &mut ar, &mut ai, f_re, f_im, i_re, i_im, bins, k);
            st::<I>(ar, &mut acc_re[k..k + lanes]);
            st::<I>(ai, &mut acc_im[k..k + lanes]);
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
fn accum_fdl_seg_2x<I: Isa>(
    isa: I,
    ar0: &mut I::F32,
    ai0: &mut I::F32,
    ar1: &mut I::F32,
    ai1: &mut I::F32,
    fdl_re: &[f32],
    fdl_im: &[f32],
    ir_re: &[f32],
    ir_im: &[f32],
    bins: usize,
    k: usize,
) {
    let lanes = lanes::<I>();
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

        let xr0 = ld(isa, xr0_s);
        let xi0 = ld(isa, xi0_s);
        let hr0 = ld(isa, hr0_s);
        let hi0 = ld(isa, hi0_s);
        *ar0 = (-xi0).mul_add(hi0, xr0.mul_add(hr0, *ar0));
        *ai0 = xi0.mul_add(hr0, xr0.mul_add(hi0, *ai0));

        let xr1 = ld(isa, xr1_s);
        let xi1 = ld(isa, xi1_s);
        let hr1 = ld(isa, hr1_s);
        let hi1 = ld(isa, hi1_s);
        *ar1 = (-xi1).mul_add(hi1, xr1.mul_add(hr1, *ar1));
        *ai1 = xi1.mul_add(hr1, xr1.mul_add(hi1, *ai1));
    }
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn accum_fdl_seg_1x<I: Isa>(
    isa: I,
    ar: &mut I::F32,
    ai: &mut I::F32,
    fdl_re: &[f32],
    fdl_im: &[f32],
    ir_re: &[f32],
    ir_im: &[f32],
    bins: usize,
    k: usize,
) {
    let lanes = lanes::<I>();
    for (((xr_row, xi_row), hr_row), hi_row) in fdl_re
        .chunks_exact(bins)
        .rev()
        .zip(fdl_im.chunks_exact(bins).rev())
        .zip(ir_re.chunks_exact(bins))
        .zip(ir_im.chunks_exact(bins))
    {
        let xr = ld(isa, &xr_row[k..k + lanes]);
        let xi = ld(isa, &xi_row[k..k + lanes]);
        let hr = ld(isa, &hr_row[k..k + lanes]);
        let hi = ld(isa, &hi_row[k..k + lanes]);
        *ar = (-xi).mul_add(hi, xr.mul_add(hr, *ar));
        *ai = xi.mul_add(hr, xr.mul_add(hi, *ai));
    }
}
