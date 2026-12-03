// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! Scalar and `fearless_simd`-vectorized DSP kernels (100% safe, `no_std`).
//!
//! Kernels provided:
//! - Real dot product (FIR inner loop) — scalar reference and SIMD (`S::f32s` + FMA `mul_add`).
//! - Block-dispatched direct FIR loop — dispatches `Level` once per audio block rather than per sample.
//! - Split-complex (SoA) Complex Multiply-Accumulate (CMAC) — scalar reference and SIMD (`mul_add`/`mul_sub`).
//! - Block-dispatched FDL accumulation — dispatches `Level` once per partitioned FFT block.

use fearless_simd::{Level, Simd, dispatch, prelude::*};
use fearless_simd_macros::simd;

/// Magnitude below which `f32` input samples and filter coefficients are flushed to zero:
/// `2^-63` (≈ `1.08e-19`, ≈ −379 dBFS).
///
/// IEEE 754 subnormal operands and results are executed by microcode assists on x86 when the
/// host thread has not enabled FTZ/DAZ (Rust never does, and `#![forbid(unsafe_code)]` rules out
/// touching `MXCSR`), and are slow on several other FPUs. Measured on x86-64 without FTZ/DAZ,
/// a 1024-tap `DirectConvolver` ran 30–75× slower for inputs of `1e-35`..`1e-37` (normal numbers
/// whose products with the taps are subnormal) and 15× slower, permanently, with an IR whose deep
/// tail decoded to subnormal `f32` taps. Bounding every non-zero input **and** coefficient
/// magnitude by `2^-63` guarantees that every non-zero product is at least `2^-126`, i.e. a normal
/// number. The flushed values are ~380 dB below full scale, far under the 24-bit noise floor
/// (−144 dBFS) and under `f32` resolution of any audible signal.
///
/// Standard and policy. The guard is an application-level value substitution made around the
/// arithmetic, not a change of it: under IEEE Std 754-1985 every operation delivers the nearest
/// representable value (§4, §4.1) and the single format includes the denormalized numbers
/// (§3.2.1, item 4), so flush-to-zero in the arithmetic would depart from the default behavior;
/// §7.4 only governs when underflow is signaled, and the standard says nothing about speed. The `f32`
/// operations here stay conforming; the slowdown is a property of the implementation (x86 microcode
/// assists, measured in `benches/denormal_bench.rs`; +10 % on a multiply-accumulate loop on the
/// ESP32-P4 FPU, see `docs/BENCHMARKS.md`). Why `2^-63`: the single format has `p = 24` and
/// `E_min = -126` (§3.1, Table 1); a number with biased exponent 0 and a non-zero fraction is
/// denormalized (§3.2.1, item 4; "subnormal" in IEEE 754-2008 and 2019), and
/// `2^-63 * 2^-63 = 2^-126` is the smallest normal number.
pub const DENORMAL_GUARD: f32 = f32::from_bits(0x2000_0000);

/// Returns `0.0` when `|x| < DENORMAL_GUARD`, otherwise `x` (`NaN` and infinities pass through).
#[inline(always)]
pub fn flush_tiny(x: f32) -> f32 {
    if x.abs() < DENORMAL_GUARD { 0.0 } else { x }
}

/// Copies `src` into `dst` (up to the shorter length) applying [`flush_tiny`].
#[inline]
pub fn copy_flush_tiny(dst: &mut [f32], src: &[f32]) {
    for (d, &s) in dst.iter_mut().zip(src) {
        *d = flush_tiny(s);
    }
}

/// Applies [`flush_tiny`] in place (used on coefficients and pre-transformed spectra).
#[inline]
pub fn flush_tiny_in_place(buf: &mut [f32]) {
    for v in buf.iter_mut() {
        *v = flush_tiny(*v);
    }
}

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

/// SIMD-generic dot product over two equal-length slices using native `S::f32s` width.
///
/// Uses dual vector accumulators via `chunks_exact` to hide FMA latency without inner-loop
/// bounds checks, and handles arbitrary non-multiple tail lengths safely.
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

/// Scalar reference split-complex (SoA) complex multiply-accumulate:
///
/// `acc_re[k] += x_re[k] * h_re[k] - x_im[k] * h_im[k]`
/// `acc_im[k] += x_re[k] * h_im[k] + x_im[k] * h_re[k]`
#[inline]
pub fn cmac_scalar(
    acc_re: &mut [f32],
    acc_im: &mut [f32],
    x_re: &[f32],
    x_im: &[f32],
    h_re: &[f32],
    h_im: &[f32],
) {
    let n = acc_re
        .len()
        .min(acc_im.len())
        .min(x_re.len())
        .min(x_im.len())
        .min(h_re.len())
        .min(h_im.len());
    let mut k = 0;
    while k < n {
        let xr = x_re[k];
        let xi = x_im[k];
        let hr = h_re[k];
        let hi = h_im[k];
        acc_re[k] += xr * hr - xi * hi;
        acc_im[k] += xr * hi + xi * hr;
        k += 1;
    }
}

/// SIMD-generic split-complex (SoA) CMAC inner loop (2× unrolled, negative FMA).
#[inline(always)]
fn cmac_vec<S: Simd>(
    simd: S,
    acc_re: &mut [f32],
    acc_im: &mut [f32],
    x_re: &[f32],
    x_im: &[f32],
    h_re: &[f32],
    h_im: &[f32],
) {
    let n = acc_re
        .len()
        .min(acc_im.len())
        .min(x_re.len())
        .min(x_im.len())
        .min(h_re.len())
        .min(h_im.len());
    let lanes = S::f32s::LEN;
    let two_lanes = lanes * 2;
    let main_len = (n / two_lanes) * two_lanes;

    for (((((ar, ai), xr), xi), hr), hi) in acc_re[..main_len]
        .chunks_exact_mut(two_lanes)
        .zip(acc_im[..main_len].chunks_exact_mut(two_lanes))
        .zip(x_re[..main_len].chunks_exact(two_lanes))
        .zip(x_im[..main_len].chunks_exact(two_lanes))
        .zip(h_re[..main_len].chunks_exact(two_lanes))
        .zip(h_im[..main_len].chunks_exact(two_lanes))
    {
        let (ar0_s, ar1_s) = ar.split_at_mut(lanes);
        let (ai0_s, ai1_s) = ai.split_at_mut(lanes);
        let (xr0_s, xr1_s) = xr.split_at(lanes);
        let (xi0_s, xi1_s) = xi.split_at(lanes);
        let (hr0_s, hr1_s) = hr.split_at(lanes);
        let (hi0_s, hi1_s) = hi.split_at(lanes);

        let xr0 = S::f32s::from_slice(simd, xr0_s);
        let xi0 = S::f32s::from_slice(simd, xi0_s);
        let hr0 = S::f32s::from_slice(simd, hr0_s);
        let hi0 = S::f32s::from_slice(simd, hi0_s);
        let ar0 = S::f32s::from_slice(simd, ar0_s);
        let ai0 = S::f32s::from_slice(simd, ai0_s);

        let xr1 = S::f32s::from_slice(simd, xr1_s);
        let xi1 = S::f32s::from_slice(simd, xi1_s);
        let hr1 = S::f32s::from_slice(simd, hr1_s);
        let hi1 = S::f32s::from_slice(simd, hi1_s);
        let ar1 = S::f32s::from_slice(simd, ar1_s);
        let ai1 = S::f32s::from_slice(simd, ai1_s);

        // `(-xi).mul_add(hi, re_tmp)` lowers to NEON `fmls` / AVX2 `vfnmadd231ps` without `fneg`.
        let r0 = (-xi0).mul_add(hi0, xr0.mul_add(hr0, ar0));
        let i0 = xi0.mul_add(hr0, xr0.mul_add(hi0, ai0));
        let r1 = (-xi1).mul_add(hi1, xr1.mul_add(hr1, ar1));
        let i1 = xi1.mul_add(hr1, xr1.mul_add(hi1, ai1));

        r0.store_slice(ar0_s);
        i0.store_slice(ai0_s);
        r1.store_slice(ar1_s);
        i1.store_slice(ai1_s);
    }

    let mut k = main_len;
    if k + lanes <= n {
        let xr = S::f32s::from_slice(simd, &x_re[k..k + lanes]);
        let xi = S::f32s::from_slice(simd, &x_im[k..k + lanes]);
        let hr = S::f32s::from_slice(simd, &h_re[k..k + lanes]);
        let hi = S::f32s::from_slice(simd, &h_im[k..k + lanes]);
        let ar = S::f32s::from_slice(simd, &acc_re[k..k + lanes]);
        let ai = S::f32s::from_slice(simd, &acc_im[k..k + lanes]);

        let new_re = (-xi).mul_add(hi, xr.mul_add(hr, ar));
        let new_im = xi.mul_add(hr, xr.mul_add(hi, ai));

        new_re.store_slice(&mut acc_re[k..k + lanes]);
        new_im.store_slice(&mut acc_im[k..k + lanes]);
        k += lanes;
    }

    // Tail handling (e.g., Nyquist bin at index N/2 when bins = N/2 + 1).
    for (((((ar, ai), &xr), &xi), &hr), &hi) in acc_re[k..n]
        .iter_mut()
        .zip(&mut acc_im[k..n])
        .zip(&x_re[k..n])
        .zip(&x_im[k..n])
        .zip(&h_re[k..n])
        .zip(&h_im[k..n])
    {
        *ar += xr * hr - xi * hi;
        *ai += xr * hi + xi * hr;
    }
}

#[simd]
fn cmac_simd_impl<S: Simd>(
    simd: S,
    acc_re: &mut [f32],
    acc_im: &mut [f32],
    x_re: &[f32],
    x_im: &[f32],
    h_re: &[f32],
    h_im: &[f32],
) {
    cmac_vec(simd, acc_re, acc_im, x_re, x_im, h_re, h_im);
}

/// Dispatched SIMD split-complex CMAC.
#[inline]
pub fn cmac_simd(
    level: Level,
    acc_re: &mut [f32],
    acc_im: &mut [f32],
    x_re: &[f32],
    x_im: &[f32],
    h_re: &[f32],
    h_im: &[f32],
) {
    dispatch!(
        level,
        simd => cmac_simd_impl(simd, acc_re, acc_im, x_re, x_im, h_re, h_im)
    );
}

/// Accumulates 2 contiguous partitions in one linear pass over `k` (`2 * lanes` unrolled),
/// halving `acc_re`/`acc_im` load/store traffic while keeping all 10 streams sequential and
/// avoiding L1D set-associativity / prefetcher saturation on wide spectra (`bins > 257`).
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn cmac_vec_2p<S: Simd>(
    simd: S,
    acc_re: &mut [f32],
    acc_im: &mut [f32],
    xr_blk: &[f32],
    xi_blk: &[f32],
    hr_blk: &[f32],
    hi_blk: &[f32],
    bins: usize,
) {
    let n = acc_re.len().min(acc_im.len()).min(bins);
    let (xr1, xr0) = xr_blk.split_at(bins);
    let (xi1, xi0) = xi_blk.split_at(bins);
    let (hr0, hr1) = hr_blk.split_at(bins);
    let (hi0, hi1) = hi_blk.split_at(bins);

    let lanes = S::f32s::LEN;
    let two_lanes = lanes * 2;
    let main_len = (n / two_lanes) * two_lanes;

    for (((((((((ar, ai), x0r), x0i), h0r), h0i), x1r), x1i), h1r), h1i) in acc_re[..main_len]
        .chunks_exact_mut(two_lanes)
        .zip(acc_im[..main_len].chunks_exact_mut(two_lanes))
        .zip(xr0[..main_len].chunks_exact(two_lanes))
        .zip(xi0[..main_len].chunks_exact(two_lanes))
        .zip(hr0[..main_len].chunks_exact(two_lanes))
        .zip(hi0[..main_len].chunks_exact(two_lanes))
        .zip(xr1[..main_len].chunks_exact(two_lanes))
        .zip(xi1[..main_len].chunks_exact(two_lanes))
        .zip(hr1[..main_len].chunks_exact(two_lanes))
        .zip(hi1[..main_len].chunks_exact(two_lanes))
    {
        let (ar0_s, ar1_s) = ar.split_at_mut(lanes);
        let (ai0_s, ai1_s) = ai.split_at_mut(lanes);

        let mut ar0 = S::f32s::from_slice(simd, ar0_s);
        let mut ai0 = S::f32s::from_slice(simd, ai0_s);
        let mut ar1 = S::f32s::from_slice(simd, ar1_s);
        let mut ai1 = S::f32s::from_slice(simd, ai1_s);

        for (xr, xi, hr, hi) in [(x0r, x0i, h0r, h0i), (x1r, x1i, h1r, h1i)] {
            let (xr_a, xr_b) = xr.split_at(lanes);
            let (xi_a, xi_b) = xi.split_at(lanes);
            let (hr_a, hr_b) = hr.split_at(lanes);
            let (hi_a, hi_b) = hi.split_at(lanes);

            let vxr0 = S::f32s::from_slice(simd, xr_a);
            let vxi0 = S::f32s::from_slice(simd, xi_a);
            let vhr0 = S::f32s::from_slice(simd, hr_a);
            let vhi0 = S::f32s::from_slice(simd, hi_a);

            let vxr1 = S::f32s::from_slice(simd, xr_b);
            let vxi1 = S::f32s::from_slice(simd, xi_b);
            let vhr1 = S::f32s::from_slice(simd, hr_b);
            let vhi1 = S::f32s::from_slice(simd, hi_b);

            ar0 = (-vxi0).mul_add(vhi0, vxr0.mul_add(vhr0, ar0));
            ai0 = vxi0.mul_add(vhr0, vxr0.mul_add(vhi0, ai0));
            ar1 = (-vxi1).mul_add(vhi1, vxr1.mul_add(vhr1, ar1));
            ai1 = vxi1.mul_add(vhr1, vxr1.mul_add(vhi1, ai1));
        }

        ar0.store_slice(ar0_s);
        ai0.store_slice(ai0_s);
        ar1.store_slice(ar1_s);
        ai1.store_slice(ai1_s);
    }

    let mut k = main_len;
    if k + lanes <= n {
        let mut ar = S::f32s::from_slice(simd, &acc_re[k..k + lanes]);
        let mut ai = S::f32s::from_slice(simd, &acc_im[k..k + lanes]);
        for (xr, xi, hr, hi) in [(xr0, xi0, hr0, hi0), (xr1, xi1, hr1, hi1)] {
            let vxr = S::f32s::from_slice(simd, &xr[k..k + lanes]);
            let vxi = S::f32s::from_slice(simd, &xi[k..k + lanes]);
            let vhr = S::f32s::from_slice(simd, &hr[k..k + lanes]);
            let vhi = S::f32s::from_slice(simd, &hi[k..k + lanes]);
            ar = (-vxi).mul_add(vhi, vxr.mul_add(vhr, ar));
            ai = vxi.mul_add(vhr, vxr.mul_add(vhi, ai));
        }
        ar.store_slice(&mut acc_re[k..k + lanes]);
        ai.store_slice(&mut acc_im[k..k + lanes]);
        k += lanes;
    }

    while k < n {
        let mut ar = acc_re[k];
        let mut ai = acc_im[k];
        ar += xr0[k] * hr0[k] - xi0[k] * hi0[k];
        ai += xr0[k] * hi0[k] + xi0[k] * hr0[k];
        ar += xr1[k] * hr1[k] - xi1[k] * hi1[k];
        ai += xr1[k] * hi1[k] + xi1[k] * hr1[k];
        acc_re[k] = ar;
        acc_im[k] = ai;
        k += 1;
    }
}

/// Accumulates one contiguous non-wrapping FDL segment in `p`-outer order using 2-partition
/// register blocking (`cmac_vec_2p`) plus single-partition `cmac_vec` for an odd tail partition.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn accum_fdl_seg_2p_vec<S: Simd>(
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

/// Accumulates one contiguous non-wrapping FDL segment in `p`-outer streaming order (`cmac_vec`),
/// minimizing simultaneous memory streams for wide spectra (`bins > 513`) on 4-way L1D caches.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn accum_fdl_seg_stream_vec<S: Simd>(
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

/// Accumulates one contiguous non-wrapping FDL segment in L1-resident partition strips, keeping
/// `2 * lanes` bin accumulators pinned in SIMD registers across each strip (`bins <= 257`).
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn cmac_fdl_seg_vec_tiled<S: Simd>(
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
    // Cap working set per strip at ~32 KiB across all 4 arrays (`4 * strip_p * bins * 4B <= 32 KiB`).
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

/// Accumulates one contiguous non-wrapping FDL segment in L1-friendly partition strips,
/// keeping 4 scalar bin accumulators in FP registers per strip (`bins <= 257`).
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
    // Cap working set per strip at ~32 KiB across all 4 arrays (`4 * strip_p * bins * 4B <= 32 KiB`).
    let strip_elems = (2048 / bins).max(1) * bins;
    let total = fdl_re.len();
    let mut off = 0;
    while off < total {
        let len = (total - off).min(strip_elems);
        // `fdl` is walked in reverse partition order while `ir` walks forward.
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

/// Accumulates one contiguous non-wrapping FDL segment into 2 SIMD vector pairs (`2 * lanes` bins).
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

/// Accumulates one contiguous non-wrapping FDL segment into 1 SIMD vector pair (`lanes` bins).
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

/// Accumulates one contiguous non-wrapping FDL segment into 1 scalar bin `k`.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn accum_fdl_seg_scalar_1(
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

/// Accumulates one contiguous non-wrapping FDL segment into 4 scalar bins `k..k + 4`.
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

/// Dispatches one contiguous non-wrapping FDL segment of `seg_p` partitions.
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
        // Mid spectra (`bins <= 513`) and short segments (`seg_p = 2..3`): 2-partition register
        // blocking halves `acc` traffic without per-chunk inner-loop setup overhead.
        accum_fdl_seg_2p_vec(simd, acc_re, acc_im, fdl_re, fdl_im, ir_re, ir_im, bins);
    } else {
        // Wide spectra (`bins > 513`, row stride >= 4 KiB): single-partition contiguous
        // streaming keeps simultaneous streams to 6, avoiding 4-way L1D conflict thrashing.
        accum_fdl_seg_stream_vec(simd, acc_re, acc_im, fdl_re, fdl_im, ir_re, ir_im, bins);
    }
}

/// Cache- and register-tiled SIMD FDL accumulation over `[start_p, limit)`.
///
/// Splits the circular FDL ring into at most two contiguous non-wrapping segments and picks
/// the lowest-traffic kernel for `(bins, seg_p)`: direct `cmac_vec` for 1-partition slices,
/// L1-striped `k`-outer / `p`-inner register tiling for compact multi-partition segments
/// (`bins <= 257`, `seg_p >= 4`), 2-partition blocking for mid spectra (`bins <= 513`), and
/// contiguous streaming for wide spectra (`bins > 513`) to avoid 4-way L1D conflict misses.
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

    // Fast path: full ring fits in all four backing slices.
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

    // Fallback for truncated backing slices or out-of-range `ring_start`.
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

/// Dispatches one contiguous non-wrapping scalar FDL segment of `seg_p` partitions.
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

/// Scalar reference FDL accumulation over a partition sub-range `[start_p, end_p)`.
///
/// Uses `k`-outer / `p`-inner register tiling (4 bins per outer step) across at most two
/// contiguous non-wrapping ring segments to keep `acc_re`/`acc_im` in FP registers across
/// all partitions in exact partition order `start_p..limit`.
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

#[cfg(test)]
mod tests {
    use super::*;
    use std::vec;
    use std::vec::Vec;

    fn synth(len: usize, seed: u32) -> Vec<f32> {
        let mut s = seed | 1;
        (0..len)
            .map(|_| {
                s ^= s << 13;
                s ^= s >> 17;
                s ^= s << 5;
                ((s >> 8) as f32 / 16_777_216.0) - 0.5
            })
            .collect()
    }

    #[test]
    fn dot_product_scalar_and_simd_match_f64_reference_across_tails() {
        let level = Level::fallback();
        let best = crate::dsp::backend::SimdBackend::detect_or_baseline().level();
        for n in [0usize, 1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 33, 64, 257] {
            let a = synth(n, 0x101 + n as u32);
            let b = synth(n, 0x202 + n as u32);
            let ref_f64: f64 = a.iter().zip(&b).map(|(&x, &y)| x as f64 * y as f64).sum();
            let s = dot_product_scalar(&a, &b);
            let f = dot_product_simd(level, &a, &b);
            let v = dot_product_simd(best, &a, &b);
            assert!((s as f64 - ref_f64).abs() < 1e-5, "scalar n={n}");
            assert!((f as f64 - ref_f64).abs() < 1e-5, "fallback n={n}");
            assert!((v as f64 - ref_f64).abs() < 1e-5, "simd n={n}");
        }
    }

    #[test]
    fn cmac_fdl_range_matches_naive_across_wrap_widths_and_strips() {
        let best = crate::dsp::backend::SimdBackend::detect_or_baseline().level();
        // Covers compact (< 257), mid (257..513), wide (> 513), multi-strip (P=70), and sub-ranges.
        let cases = [
            (8usize, 33usize, 3usize, 0usize, 8usize),
            (8, 33, 1, 2, 7),
            (70, 33, 17, 0, 70),
            (12, 513, 4, 3, 10),
            (6, 601, 2, 1, 6),
        ];
        for (p_total, bins, ring_start, start_p, end_p) in cases {
            let total = p_total * bins;
            let fdl_re = synth(total, 11);
            let fdl_im = synth(total, 22);
            let ir_re = synth(total, 33);
            let ir_im = synth(total, 44);

            let mut ref_re = vec![0.0f64; bins];
            let mut ref_im = vec![0.0f64; bins];
            let mut ring_idx = ring_start % p_total;
            for p in start_p..end_p {
                for k in 0..bins {
                    let xr = fdl_re[ring_idx * bins + k] as f64;
                    let xi = fdl_im[ring_idx * bins + k] as f64;
                    let hr = ir_re[p * bins + k] as f64;
                    let hi = ir_im[p * bins + k] as f64;
                    ref_re[k] += xr * hr - xi * hi;
                    ref_im[k] += xr * hi + xi * hr;
                }
                ring_idx = if ring_idx == 0 {
                    p_total - 1
                } else {
                    ring_idx - 1
                };
            }

            let (mut s_re, mut s_im) = (vec![0.0f32; bins], vec![0.0f32; bins]);
            cmac_fdl_range_scalar(
                &mut s_re, &mut s_im, &fdl_re, &fdl_im, &ir_re, &ir_im, p_total, bins, ring_start,
                start_p, end_p,
            );
            let (mut v_re, mut v_im) = (vec![0.0f32; bins], vec![0.0f32; bins]);
            cmac_fdl_range_simd(
                best, &mut v_re, &mut v_im, &fdl_re, &fdl_im, &ir_re, &ir_im, p_total, bins,
                ring_start, start_p, end_p,
            );

            for k in 0..bins {
                assert!(
                    (s_re[k] as f64 - ref_re[k]).abs() < 1e-4
                        && (s_im[k] as f64 - ref_im[k]).abs() < 1e-4,
                    "scalar mismatch bins={bins} P={p_total} k={k}"
                );
                assert!(
                    (v_re[k] as f64 - ref_re[k]).abs() < 1e-4
                        && (v_im[k] as f64 - ref_im[k]).abs() < 1e-4,
                    "simd mismatch bins={bins} P={p_total} k={k}"
                );
            }
        }
    }
}
