// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! Direct FIR dot-product and circular-history block kernels (`scalar` and `fearless_simd`).

use super::flush_tiny;
use fearless_simd::{Level, Simd, dispatch, prelude::*};
use fearless_simd_macros::simd;

/// Scalar reference dot product over two equal-length slices.
///
/// Uses 4 independent accumulators (`as_chunks::<4>()`) to break the serial FPU
/// dependency chain on scalar/dual-issue FPU targets (e.g. RV32F) without `libm::fmaf`.
#[inline]
pub fn dot_product_scalar(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len().min(b.len());
    let (a_chunks, a_rem) = a[..n].as_chunks::<4>();
    let (b_chunks, b_rem) = b[..n].as_chunks::<4>();
    let (mut acc0, mut acc1, mut acc2, mut acc3) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
    for (&[a0, a1, a2, a3], &[b0, b1, b2, b3]) in a_chunks.iter().zip(b_chunks.iter()) {
        acc0 += a0 * b0;
        acc1 += a1 * b1;
        acc2 += a2 * b2;
        acc3 += a3 * b3;
    }
    let mut sum = (acc0 + acc1) + (acc2 + acc3);
    for (&x, &y) in a_rem.iter().zip(b_rem.iter()) {
        sum += x * y;
    }
    sum
}

#[inline(always)]
fn dot_product_vec<S: Simd>(simd: S, a: &[f32], b: &[f32]) -> f32 {
    let n = a.len().min(b.len());
    let lanes = S::f32s::LEN;
    let two_lanes = lanes * 2;
    let main_len = (n / two_lanes) * two_lanes;

    let mut acc0 = S::f32s::splat(simd, 0.0);
    let mut acc1 = S::f32s::splat(simd, 0.0);

    for (ac, bc) in a[..main_len]
        .chunks_exact(two_lanes)
        .zip(b[..main_len].chunks_exact(two_lanes))
    {
        let (a0, a1) = ac.split_at(lanes);
        let (b0, b1) = bc.split_at(lanes);
        acc0 = S::f32s::from_slice(simd, a0).mul_add(S::f32s::from_slice(simd, b0), acc0);
        acc1 = S::f32s::from_slice(simd, a1).mul_add(S::f32s::from_slice(simd, b1), acc1);
    }

    let mut i = main_len;
    if i + lanes <= n {
        let av = S::f32s::from_slice(simd, &a[i..i + lanes]);
        let bv = S::f32s::from_slice(simd, &b[i..i + lanes]);
        acc0 = av.mul_add(bv, acc0);
        i += lanes;
    }

    let mut sum = (acc0 + acc1).reduce_sum();
    for (&x, &y) in a[i..n].iter().zip(&b[i..n]) {
        sum += x * y;
    }
    sum
}

#[simd]
fn dot_product_simd_impl<S: Simd>(simd: S, a: &[f32], b: &[f32]) -> f32 {
    dot_product_vec(simd, a, b)
}

/// Dispatched SIMD dot product using a pre-validated `fearless_simd::Level`.
#[inline]
pub fn dot_product_simd(level: Level, a: &[f32], b: &[f32]) -> f32 {
    dispatch!(level, simd => dot_product_simd_impl(simd, a, b))
}

#[simd]
fn dot_two_segments_impl<S: Simd>(
    simd: S,
    ir_first: &[f32],
    hist_tail: &[f32],
    ir_second: &[f32],
    hist_head: &[f32],
) -> f32 {
    dot_product_vec(simd, ir_first, hist_tail) + dot_product_vec(simd, ir_second, hist_head)
}

/// Computes a single FIR sample across a circular buffer split in one `dispatch!` call.
#[inline]
pub fn dot_two_segments_simd(
    level: Level,
    ir_first: &[f32],
    hist_tail: &[f32],
    ir_second: &[f32],
    hist_head: &[f32],
) -> f32 {
    dispatch!(
        level,
        simd => dot_two_segments_impl(simd, ir_first, hist_tail, ir_second, hist_head)
    )
}

#[simd]
fn fir_block_impl<S: Simd>(
    simd: S,
    ir: &[f32],
    history: &mut [f32],
    write_pos: &mut usize,
    input: &[f32],
    output: &mut [f32],
) {
    let ir_len = ir.len();
    let n = input.len().min(output.len());
    if ir_len == 0 || history.len() < ir_len {
        return;
    }

    let mut pos = *write_pos;
    if pos >= ir_len {
        pos = 0;
    }

    let mut s = 0;
    while s < n {
        pos = if pos == 0 { ir_len - 1 } else { pos - 1 };
        history[pos] = flush_tiny(input[s]);

        let first_len = ir_len - pos;
        let y = dot_product_vec(simd, &ir[..first_len], &history[pos..ir_len])
            + dot_product_vec(simd, &ir[first_len..ir_len], &history[..pos]);
        output[s] = flush_tiny(y);
        s += 1;
    }

    *write_pos = pos;
}

/// Processes an entire FIR block with a single `dispatch!` call at block entry.
#[inline]
pub fn fir_block_simd(
    level: Level,
    ir: &[f32],
    history: &mut [f32],
    write_pos: &mut usize,
    input: &[f32],
    output: &mut [f32],
) {
    dispatch!(
        level,
        simd => fir_block_impl(simd, ir, history, write_pos, input, output)
    );
}

/// Scalar reference block FIR loop (for explicit comparison and scalar backend).
#[inline]
pub fn fir_block_scalar(
    ir: &[f32],
    history: &mut [f32],
    write_pos: &mut usize,
    input: &[f32],
    output: &mut [f32],
) {
    let ir_len = ir.len();
    let n = input.len().min(output.len());
    if ir_len == 0 || history.len() < ir_len {
        return;
    }

    let mut pos = *write_pos;
    if pos >= ir_len {
        pos = 0;
    }

    let mut s = 0;
    while s < n {
        pos = if pos == 0 { ir_len - 1 } else { pos - 1 };
        history[pos] = flush_tiny(input[s]);

        let first_len = ir_len - pos;
        let y = dot_product_scalar(&ir[..first_len], &history[pos..ir_len])
            + dot_product_scalar(&ir[first_len..ir_len], &history[..pos]);
        output[s] = flush_tiny(y);
        s += 1;
    }

    *write_pos = pos;
}
