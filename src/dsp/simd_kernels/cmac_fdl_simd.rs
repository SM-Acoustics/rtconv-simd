// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! Dispatched SIMD FDL ring range accumulation.

use super::cmac_basic::cmac_vec;
use super::cmac_fdl_tiled::{
    accum_fdl_seg_2p_vec, accum_fdl_seg_stream_vec, cmac_fdl_seg_vec_tiled,
};
use fearless_simd::{Level, Simd, dispatch};
use fearless_simd_macros::simd;

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn cmac_fdl_seg_vec<S: Simd>(
    simd: S,
    acc_re: &mut [f32],
    acc_im: &mut [f32],
    fdl_re: &[f32],
    fdl_im: &[f32],
    ir_re: &[f32],
    ir_im: &[f32],
    bins: usize,
    seg_p: usize,
) {
    if seg_p == 1 {
        cmac_vec(simd, acc_re, acc_im, fdl_re, fdl_im, ir_re, ir_im);
    } else if bins <= 257 && seg_p >= 4 {
        cmac_fdl_seg_vec_tiled(simd, acc_re, acc_im, fdl_re, fdl_im, ir_re, ir_im, bins);
    } else if bins <= 513 {
        accum_fdl_seg_2p_vec(simd, acc_re, acc_im, fdl_re, fdl_im, ir_re, ir_im, bins);
    } else {
        accum_fdl_seg_stream_vec(simd, acc_re, acc_im, fdl_re, fdl_im, ir_re, ir_im, bins);
    }
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn cmac_fdl_range_vec<S: Simd>(
    simd: S,
    acc_re: &mut [f32],
    acc_im: &mut [f32],
    fdl_re: &[f32],
    fdl_im: &[f32],
    ir_re: &[f32],
    ir_im: &[f32],
    num_partitions: usize,
    bins: usize,
    ring_start: usize,
    start_p: usize,
    limit: usize,
) {
    let n = bins.min(acc_re.len()).min(acc_im.len());
    if n == 0 || start_p >= limit {
        return;
    }

    if let Some(total) = num_partitions.checked_mul(bins)
        && ring_start < num_partitions
        && fdl_re.len() >= total
        && fdl_im.len() >= total
        && ir_re.len() >= total
        && ir_im.len() >= total
    {
        let count = limit - start_p;
        let seg_a = count.min(ring_start + 1);
        let seg_b = count - seg_a;

        let fa_start = (ring_start + 1 - seg_a) * bins;
        let fa_end = (ring_start + 1) * bins;
        let ia_start = start_p * bins;
        let ia_end = (start_p + seg_a) * bins;

        cmac_fdl_seg_vec(
            simd,
            &mut acc_re[..n],
            &mut acc_im[..n],
            &fdl_re[fa_start..fa_end],
            &fdl_im[fa_start..fa_end],
            &ir_re[ia_start..ia_end],
            &ir_im[ia_start..ia_end],
            bins,
            seg_a,
        );
        if seg_b > 0 {
            let fb_start = (num_partitions - seg_b) * bins;
            let ib_end = limit * bins;
            cmac_fdl_seg_vec(
                simd,
                &mut acc_re[..n],
                &mut acc_im[..n],
                &fdl_re[fb_start..total],
                &fdl_im[fb_start..total],
                &ir_re[ia_end..ib_end],
                &ir_im[ia_end..ib_end],
                bins,
                seg_b,
            );
        }
        return;
    }

    let mut p = start_p;
    let mut ring_idx = ring_start;
    while p < limit {
        let x_off = ring_idx * bins;
        let h_off = p * bins;
        if x_off + bins <= fdl_re.len()
            && x_off + bins <= fdl_im.len()
            && h_off + bins <= ir_re.len()
            && h_off + bins <= ir_im.len()
        {
            cmac_vec(
                simd,
                acc_re,
                acc_im,
                &fdl_re[x_off..x_off + bins],
                &fdl_im[x_off..x_off + bins],
                &ir_re[h_off..h_off + bins],
                &ir_im[h_off..h_off + bins],
            );
        }
        ring_idx = if ring_idx == 0 {
            num_partitions - 1
        } else {
            ring_idx - 1
        };
        p += 1;
    }
}

#[allow(clippy::too_many_arguments)]
#[simd]
fn cmac_fdl_impl<S: Simd>(
    simd: S,
    acc_re: &mut [f32],
    acc_im: &mut [f32],
    fdl_re: &[f32],
    fdl_im: &[f32],
    ir_re: &[f32],
    ir_im: &[f32],
    num_partitions: usize,
    bins: usize,
    fdl_head: usize,
) {
    if num_partitions == 0 || bins == 0 {
        return;
    }
    cmac_fdl_range_vec(
        simd,
        acc_re,
        acc_im,
        fdl_re,
        fdl_im,
        ir_re,
        ir_im,
        num_partitions,
        bins,
        fdl_head,
        0,
        num_partitions,
    );
}

/// Accumulates all FDL partitions in a single `dispatch!` call.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn cmac_fdl_simd(
    level: Level,
    acc_re: &mut [f32],
    acc_im: &mut [f32],
    fdl_re: &[f32],
    fdl_im: &[f32],
    ir_re: &[f32],
    ir_im: &[f32],
    num_partitions: usize,
    bins: usize,
    fdl_head: usize,
) {
    dispatch!(
        level,
        simd => cmac_fdl_impl(
            simd,
            acc_re,
            acc_im,
            fdl_re,
            fdl_im,
            ir_re,
            ir_im,
            num_partitions,
            bins,
            fdl_head
        )
    );
}

#[simd]
#[allow(clippy::too_many_arguments)]
fn cmac_fdl_range_impl<S: Simd>(
    simd: S,
    acc_re: &mut [f32],
    acc_im: &mut [f32],
    fdl_re: &[f32],
    fdl_im: &[f32],
    ir_re: &[f32],
    ir_im: &[f32],
    num_partitions: usize,
    bins: usize,
    ring_start_idx: usize,
    start_p: usize,
    end_p: usize,
) {
    if num_partitions == 0 || bins == 0 || start_p >= end_p {
        return;
    }
    let limit = end_p.min(num_partitions);
    let ring_start = ring_start_idx % num_partitions;
    cmac_fdl_range_vec(
        simd,
        acc_re,
        acc_im,
        fdl_re,
        fdl_im,
        ir_re,
        ir_im,
        num_partitions,
        bins,
        ring_start,
        start_p,
        limit,
    );
}

/// Accumulates a partition sub-range `[start_p, end_p)` in a single `dispatch!` call.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn cmac_fdl_range_simd(
    level: Level,
    acc_re: &mut [f32],
    acc_im: &mut [f32],
    fdl_re: &[f32],
    fdl_im: &[f32],
    ir_re: &[f32],
    ir_im: &[f32],
    num_partitions: usize,
    bins: usize,
    ring_start_idx: usize,
    start_p: usize,
    end_p: usize,
) {
    dispatch!(
        level,
        simd => cmac_fdl_range_impl(
            simd,
            acc_re,
            acc_im,
            fdl_re,
            fdl_im,
            ir_re,
            ir_im,
            num_partitions,
            bins,
            ring_start_idx,
            start_p,
            end_p
        )
    );
}
