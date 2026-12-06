// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! Scalar reference FDL ring accumulation (including L1-tiled 4-bin register blocking).

use super::cmac_basic::cmac_scalar;

#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub(super) fn accum_fdl_seg_scalar_1(
    ar: &mut f32,
    ai: &mut f32,
    fdl_re: &[f32],
    fdl_im: &[f32],
    ir_re: &[f32],
    ir_im: &[f32],
    bins: usize,
    k: usize,
) {
    for (((xr_row, xi_row), hr_row), hi_row) in fdl_re
        .chunks_exact(bins)
        .rev()
        .zip(fdl_im.chunks_exact(bins).rev())
        .zip(ir_re.chunks_exact(bins))
        .zip(ir_im.chunks_exact(bins))
    {
        let xr = xr_row[k];
        let xi = xi_row[k];
        let hr = hr_row[k];
        let hi = hi_row[k];
        *ar += xr * hr - xi * hi;
        *ai += xr * hi + xi * hr;
    }
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn accum_fdl_seg_scalar_4(
    ar: &mut [f32; 4],
    ai: &mut [f32; 4],
    fdl_re: &[f32],
    fdl_im: &[f32],
    ir_re: &[f32],
    ir_im: &[f32],
    bins: usize,
    k: usize,
) {
    for (((xr_row, xi_row), hr_row), hi_row) in fdl_re
        .chunks_exact(bins)
        .rev()
        .zip(fdl_im.chunks_exact(bins).rev())
        .zip(ir_re.chunks_exact(bins))
        .zip(ir_im.chunks_exact(bins))
    {
        let xrs = &xr_row[k..k + 4];
        let xis = &xi_row[k..k + 4];
        let hrs = &hr_row[k..k + 4];
        let his = &hi_row[k..k + 4];
        for j in 0..4 {
            let xr = xrs[j];
            let xi = xis[j];
            let hr = hrs[j];
            let hi = his[j];
            ar[j] += xr * hr - xi * hi;
            ai[j] += xr * hi + xi * hr;
        }
    }
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn cmac_fdl_seg_scalar_tiled(
    acc_re: &mut [f32],
    acc_im: &mut [f32],
    fdl_re: &[f32],
    fdl_im: &[f32],
    ir_re: &[f32],
    ir_im: &[f32],
    bins: usize,
) {
    let n = acc_re.len().min(acc_im.len());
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

        let (ar_chunks, ar_rem) = acc_re[..n].as_chunks_mut::<4>();
        let (ai_chunks, ai_rem) = acc_im[..n].as_chunks_mut::<4>();

        let mut k = 0;
        for (ar_c, ai_c) in ar_chunks.iter_mut().zip(ai_chunks.iter_mut()) {
            let mut ar = *ar_c;
            let mut ai = *ai_c;
            accum_fdl_seg_scalar_4(&mut ar, &mut ai, f_re, f_im, i_re, i_im, bins, k);
            *ar_c = ar;
            *ai_c = ai;
            k += 4;
        }
        for (ar_slot, ai_slot) in ar_rem.iter_mut().zip(ai_rem.iter_mut()) {
            let mut ar = *ar_slot;
            let mut ai = *ai_slot;
            accum_fdl_seg_scalar_1(&mut ar, &mut ai, f_re, f_im, i_re, i_im, bins, k);
            *ar_slot = ar;
            *ai_slot = ai;
            k += 1;
        }
        off += len;
    }
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn cmac_fdl_seg_scalar(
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
        cmac_scalar(acc_re, acc_im, fdl_re, fdl_im, ir_re, ir_im);
    } else if bins <= 257 && seg_p >= 4 {
        cmac_fdl_seg_scalar_tiled(acc_re, acc_im, fdl_re, fdl_im, ir_re, ir_im, bins);
    } else {
        for (((xr_row, xi_row), hr_row), hi_row) in fdl_re
            .chunks_exact(bins)
            .rev()
            .zip(fdl_im.chunks_exact(bins).rev())
            .zip(ir_re.chunks_exact(bins))
            .zip(ir_im.chunks_exact(bins))
        {
            cmac_scalar(acc_re, acc_im, xr_row, xi_row, hr_row, hi_row);
        }
    }
}

/// Scalar reference FDL accumulation across all partitions.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn cmac_fdl_scalar(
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
    cmac_fdl_range_scalar(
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

/// Scalar reference FDL accumulation over a partition sub-range `[start_p, end_p)`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn cmac_fdl_range_scalar(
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
    let n = bins.min(acc_re.len()).min(acc_im.len());
    if n == 0 || start_p >= limit {
        return;
    }
    let ring_start = ring_start_idx % num_partitions;

    if let Some(total) = num_partitions.checked_mul(bins)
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

        cmac_fdl_seg_scalar(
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
            cmac_fdl_seg_scalar(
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
            cmac_scalar(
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
