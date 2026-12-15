// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! Dispatched SIMD FDL ring range accumulation.

use super::cmac_basic::cmac_vec;
use super::cmac_fdl_tiled::{
    accum_fdl_seg_2p_vec, accum_fdl_seg_stream_vec, cmac_fdl_seg_vec_tiled,
};
use rtcore_dsp::simd::{Backend, Isa, Kernel};

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn cmac_fdl_seg_vec<I: Isa>(
    isa: I,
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
        cmac_vec(isa, acc_re, acc_im, fdl_re, fdl_im, ir_re, ir_im);
    } else if bins <= 257 && seg_p >= 4 {
        cmac_fdl_seg_vec_tiled(isa, acc_re, acc_im, fdl_re, fdl_im, ir_re, ir_im, bins);
    } else if bins <= 513 {
        accum_fdl_seg_2p_vec(isa, acc_re, acc_im, fdl_re, fdl_im, ir_re, ir_im, bins);
    } else {
        accum_fdl_seg_stream_vec(isa, acc_re, acc_im, fdl_re, fdl_im, ir_re, ir_im, bins);
    }
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn cmac_fdl_range_vec<I: Isa>(
    isa: I,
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
            isa,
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
                isa,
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
                isa,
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

/// One FDL range: partitions `[start_p, end_p)` against the ring read backwards from
/// `ring_start_idx`.
struct FdlRange<'a> {
    acc_re: &'a mut [f32],
    acc_im: &'a mut [f32],
    fdl_re: &'a [f32],
    fdl_im: &'a [f32],
    ir_re: &'a [f32],
    ir_im: &'a [f32],
    num_partitions: usize,
    bins: usize,
    ring_start_idx: usize,
    start_p: usize,
    end_p: usize,
}

impl Kernel for FdlRange<'_> {
    type Output = ();
    #[inline(always)]
    fn run<I: Isa>(self, isa: I) {
        if self.num_partitions == 0 || self.bins == 0 || self.start_p >= self.end_p {
            return;
        }
        let limit = self.end_p.min(self.num_partitions);
        let ring_start = self.ring_start_idx % self.num_partitions;
        cmac_fdl_range_vec(
            isa,
            self.acc_re,
            self.acc_im,
            self.fdl_re,
            self.fdl_im,
            self.ir_re,
            self.ir_im,
            self.num_partitions,
            self.bins,
            ring_start,
            self.start_p,
            limit,
        );
    }
}

/// Accumulates all FDL partitions in a single dispatch.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn cmac_fdl_simd(
    backend: Backend,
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
    backend.dispatch(FdlRange {
        acc_re,
        acc_im,
        fdl_re,
        fdl_im,
        ir_re,
        ir_im,
        num_partitions,
        bins,
        ring_start_idx: fdl_head,
        start_p: 0,
        end_p: num_partitions,
    });
}

/// Accumulates a partition sub-range `[start_p, end_p)` in a single dispatch.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn cmac_fdl_range_simd(
    backend: Backend,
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
    backend.dispatch(FdlRange {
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
        end_p,
    });
}
