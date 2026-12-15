// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! Direct FIR dot-product and circular-history block kernels (scalar and SIMD port),
//! re-exporting `dot_product_scalar` and `dot_product_simd` from [`rtcore_dsp::vec::dot`].

use super::flush_tiny;
use super::lane::{lanes, ld, splat};
use rtcore_dsp::simd::{Backend, FloatVec, Isa, Kernel};

pub use rtcore_dsp::vec::dot::{dot_product_scalar, dot_product_simd};

#[inline(always)]
fn dot_product_vec<I: Isa>(isa: I, a: &[f32], b: &[f32]) -> f32 {
    let n = a.len().min(b.len());
    let lanes = lanes::<I>();
    let two_lanes = lanes * 2;
    let main_len = (n / two_lanes) * two_lanes;

    let mut acc0 = splat(isa, 0.0);
    let mut acc1 = splat(isa, 0.0);

    for (ac, bc) in a[..main_len]
        .chunks_exact(two_lanes)
        .zip(b[..main_len].chunks_exact(two_lanes))
    {
        let (a0, a1) = ac.split_at(lanes);
        let (b0, b1) = bc.split_at(lanes);
        acc0 = ld(isa, a0).mul_add(ld(isa, b0), acc0);
        acc1 = ld(isa, a1).mul_add(ld(isa, b1), acc1);
    }

    let mut i = main_len;
    if i + lanes <= n {
        let av = ld(isa, &a[i..i + lanes]);
        let bv = ld(isa, &b[i..i + lanes]);
        acc0 = av.mul_add(bv, acc0);
        i += lanes;
    }

    let mut sum = (acc0 + acc1).reduce_sum();
    for (&x, &y) in a[i..n].iter().zip(&b[i..n]) {
        sum += x * y;
    }
    sum
}

struct DotTwoSegments<'a> {
    ir_first: &'a [f32],
    hist_tail: &'a [f32],
    ir_second: &'a [f32],
    hist_head: &'a [f32],
}

impl Kernel for DotTwoSegments<'_> {
    type Output = f32;
    #[inline(always)]
    fn run<I: Isa>(self, isa: I) -> f32 {
        dot_product_vec(isa, self.ir_first, self.hist_tail)
            + dot_product_vec(isa, self.ir_second, self.hist_head)
    }
}

/// Computes a single FIR sample across a circular buffer split, in one dispatch.
#[inline]
pub fn dot_two_segments_simd(
    backend: Backend,
    ir_first: &[f32],
    hist_tail: &[f32],
    ir_second: &[f32],
    hist_head: &[f32],
) -> f32 {
    backend.dispatch(DotTwoSegments {
        ir_first,
        hist_tail,
        ir_second,
        hist_head,
    })
}

struct FirBlock<'a> {
    ir: &'a [f32],
    history: &'a mut [f32],
    write_pos: &'a mut usize,
    input: &'a [f32],
    output: &'a mut [f32],
}

impl Kernel for FirBlock<'_> {
    type Output = ();
    #[inline(always)]
    fn run<I: Isa>(self, isa: I) {
        let Self {
            ir,
            history,
            write_pos,
            input,
            output,
        } = self;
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
            let y = dot_product_vec(isa, &ir[..first_len], &history[pos..ir_len])
                + dot_product_vec(isa, &ir[first_len..ir_len], &history[..pos]);
            output[s] = flush_tiny(y);
            s += 1;
        }

        *write_pos = pos;
    }
}

/// Processes an entire FIR block with a single dispatch at block entry.
#[inline]
pub fn fir_block_simd(
    backend: Backend,
    ir: &[f32],
    history: &mut [f32],
    write_pos: &mut usize,
    input: &[f32],
    output: &mut [f32],
) {
    backend.dispatch(FirBlock {
        ir,
        history,
        write_pos,
        input,
        output,
    });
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
