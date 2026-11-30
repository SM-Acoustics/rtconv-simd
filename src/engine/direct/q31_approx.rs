// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics) and contributors
// SPDX-License-Identifier: MPL-2.0

//! Opt-in **approximate** Q1.31 direct FIR for linear-phase (FIR Type I) filters.
//!
//! **Not bit-exact.** [`crate::FixedQ31DirectConvolver`] stays the exact, default engine and
//! `AutoConvolver` never selects this one. This engine trades a bounded, documented error for
//! speed on cores that have a `32 × 32 → high 32` multiplier but no cheap 64-bit accumulate
//! (RV32IMAC): one `mulh` and one 32-bit add per tap pair, instead of `mul` + `mulh` + carry
//! per product.
//!
//! ## Numeric contract
//! - The input `x` (Q1.31) is pre-scaled to `p = x >> 1` (arithmetic shift, Q1.30), so the sum
//!   of two samples of a tap pair always fits `i32`.
//! - Each pair contributes `mulh(p_a + p_b, h_k) = floor((p_a + p_b)·h_k / 2^32)` (Q1.29) and the
//!   centre tap `mulh(p, h_c)`; everything accumulates in `i32` (Q1.29).
//! - The output is `y = acc << 2` (Q1.31), **saturated** symmetrically to `±(2^31 − 1)` and
//!   counted in [`FixedQ31ApproxDirectConvolver::saturation_count`]. It never wraps, unlike a
//!   plain shift.
//! - Against the exact engine, `|Δ| ≤ error_bound_lsb = 4·(L/2 + 1) + ⌈‖h‖₁⌉ + 1` Q1.31 LSB
//!   (floor of each product, floor of the input, rounding of the exact engine), as long as no
//!   output saturates. The floors also bias the output downward by about `2·(L/2 + 1)` LSB
//!   (256 LSB for 255 taps, one 24-bit LSB) once a signal is present; silence stays exactly 0.
//! - **Refusals** ([`ConvError::UnsupportedFilter`], never a silent degradation): an even
//!   length, a filter that is not exactly even-symmetric, or `‖h‖₁` so large that the
//!   accumulator could overflow (about `‖h‖₁ ≥ 4.0`).
//!
//! ## Memory and inner loop
//! The workspace holds the `L/2 + 1` coefficients (pair taps and centre) and a linear delay
//! line of `L − 1 + 64` words in Q1.30. Input is handled in chunks of up to 64 samples; four
//! outputs are computed at once over two taps per iteration with the samples rotated through
//! registers (6 loads for 8 products), so the result does not depend on how the caller splits
//! the stream into blocks.

use crate::error::ConvError;

/// Samples handled per internal chunk (the delay line has room for one chunk).
const CHUNK: usize = 64;

/// High 32 bits of the 64-bit product (`mulh` on RV32IM, a single instruction).
#[inline(always)]
const fn mulh(a: i32, b: i32) -> i32 {
    ((a as i64 * b as i64) >> 32) as i32
}

/// Configuration for [`FixedQ31ApproxDirectConvolver`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FixedQ31ApproxDirectConfig {
    /// Maximum supported impulse response length in taps.
    pub max_ir_len: usize,
}

/// Runtime metadata of a prepared [`FixedQ31ApproxDirectConvolver`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FixedQ31ApproxDirectCapabilities {
    /// Maximum supported impulse response length.
    pub max_ir_len: usize,
    /// Length of the active filter.
    pub active_ir_len: usize,
    /// Products (`mulh` + add) per output sample: `L/2 + 1`.
    pub products_per_sample: usize,
    /// Guaranteed bound of `|output − exact output|` in Q1.31 LSB while nothing saturates.
    pub error_bound_lsb: u64,
}

/// Approximate Q1.31 direct FIR for FIR Type I filters (see the module docs for the contract).
pub struct FixedQ31ApproxDirectConvolver<'a> {
    /// `m = L/2` pair taps followed by the centre tap.
    coeffs: &'a mut [i32],
    /// `L − 1 + CHUNK` words of Q1.30 history plus the chunk being processed.
    delay: &'a mut [i32],
    max_ir_len: usize,
    len: usize,
    error_bound_lsb: u64,
    saturation_count: u64,
}

/// `acc << 2` (Q1.29 → Q1.31) saturated symmetrically to `±(2^31 − 1)`.
#[inline(always)]
fn q29_to_q31(acc: i32, saturated: &mut u64) -> i32 {
    let y = i64::from(acc) << 2;
    if y > i64::from(i32::MAX) {
        *saturated += 1;
        i32::MAX
    } else if y < -i64::from(i32::MAX) {
        *saturated += 1;
        -i32::MAX
    } else {
        y as i32
    }
}

/// Four consecutive outputs. `w` is the Q1.30 window of the first output plus three more
/// samples (`2m + 4` words), `h` the `m` pair taps, `center` the centre tap.
///
/// Tap `k` of output `j` pairs `w[k + j]` with `w[2m − k + j]`. Two taps per iteration; the
/// samples of the pairs move through `p` (forward) and `q` (backward) instead of being loaded
/// again.
#[inline(always)]
fn kernel4(w: &[i32], h: &[i32], center: i32) -> [i32; 4] {
    let m = h.len();
    let len = 2 * m + 1;
    let mut a = [
        mulh(w[m], center),
        mulh(w[m + 1], center),
        mulh(w[m + 2], center),
        mulh(w[m + 3], center),
    ];
    let mut p = [w[0], w[1], w[2], w[3]];
    let mut q = [w[len - 1], w[len], w[len + 1], w[len + 2]];
    let pairs = m / 2;
    let (hp, ht) = h.as_chunks::<2>();
    // Forward samples entering at taps k, k+1 (k even): w[k + 4], w[k + 5].
    let fw = w[4..4 + 2 * pairs].as_chunks::<2>().0;
    // Backward samples entering at taps k, k+1: w[len − 3 − k] (low) and w[len − 2 − k] (high).
    let bk = w[len - 1 - 2 * pairs..len - 1].as_chunks::<2>().0;
    for ((c, f), b) in hp.iter().zip(fw).zip(bk.iter().rev()) {
        // Tap k.
        let m0 = [
            mulh(p[0] + q[0], c[0]),
            mulh(p[1] + q[1], c[0]),
            mulh(p[2] + q[2], c[0]),
            mulh(p[3] + q[3], c[0]),
        ];
        // Tap k + 1: the pairs advanced by one sample.
        let m1 = [
            mulh(p[1] + b[1], c[1]),
            mulh(p[2] + q[0], c[1]),
            mulh(p[3] + q[1], c[1]),
            mulh(f[0] + q[2], c[1]),
        ];
        for ((acc, &x), &y) in a.iter_mut().zip(&m0).zip(&m1) {
            *acc += x + y;
        }
        p = [p[2], p[3], f[0], f[1]];
        q = [b[0], b[1], q[0], q[1]];
    }
    // The odd tap left when `m` is odd (`p` and `q` are positioned on it).
    if let Some(&c) = ht.first() {
        for (acc, (&x, &y)) in a.iter_mut().zip(p.iter().zip(&q)) {
            *acc += mulh(x + y, c);
        }
    }
    a
}

/// One output (same arithmetic as [`kernel4`], so the result is block-size independent).
#[inline(always)]
fn kernel1(w: &[i32], h: &[i32], center: i32) -> i32 {
    let m = h.len();
    let mut acc = mulh(w[m], center);
    for ((&c, &p), &q) in h.iter().zip(&w[..m]).zip(w[m + 1..].iter().rev()) {
        acc += mulh(p + q, c);
    }
    acc
}

impl<'a> FixedQ31ApproxDirectConvolver<'a> {
    /// `&mut [i32]` words needed for filters up to `max_ir_len` taps (saturating on overflow,
    /// in which case `prepare` reports [`ConvError::WorkspaceTooSmall`]).
    pub const fn workspace_len(max_ir_len: usize) -> usize {
        (max_ir_len / 2 + 1)
            .saturating_add(max_ir_len.saturating_sub(1))
            .saturating_add(CHUNK)
    }

    /// Checks, without preparing anything, that `len` taps supplied by `tap(i)` are a filter this
    /// engine accepts (what [`Self::prepare_with`] checks about the filter itself): an odd
    /// length, exactly even-symmetric taps and `‖h‖₁` within the accumulator headroom.
    ///
    /// # Errors
    /// [`ConvError::EmptyIr`] for `len == 0`, [`ConvError::UnsupportedFilter`] otherwise.
    pub fn check_filter<F: Fn(usize) -> i32>(len: usize, tap: F) -> Result<(), ConvError> {
        Self::filter_l1(len, &tap).map(|_| ())
    }

    /// Validates the filter and returns `‖h‖₁` in Q1.31 units.
    fn filter_l1<F: Fn(usize) -> i32>(len: usize, tap: &F) -> Result<u64, ConvError> {
        if len == 0 {
            return Err(ConvError::EmptyIr);
        }
        if len.is_multiple_of(2) || !(0..len / 2).all(|k| tap(k) == tap(len - 1 - k)) {
            return Err(ConvError::UnsupportedFilter {
                reason: "needs an odd-length, even-symmetric (FIR Type I) filter",
            });
        }
        let m = len / 2;
        let l1: u64 = (0..len).map(|k| i64::from(tap(k)).unsigned_abs()).sum();
        // |acc| <= ‖h‖₁/4 + (m + 1) (the floors push at most one LSB per product downward).
        if l1 > 4 * (i32::MAX as u64 - m as u64 - 1) {
            return Err(ConvError::UnsupportedFilter {
                reason: "sum of |h| (about 4.0 or more) can overflow the 32-bit accumulator",
            });
        }
        Ok(l1)
    }

    /// Prepares the convolver from Q1.31 taps (`tap / 2^31`).
    pub fn prepare(
        ir: &[i32],
        config: FixedQ31ApproxDirectConfig,
        workspace: &'a mut [i32],
    ) -> Result<Self, ConvError> {
        Self::prepare_with(ir.len(), |i| ir[i], config, workspace)
    }

    /// Like [`Self::prepare`] with `len` taps supplied by index (`tap(i)`).
    ///
    /// # Errors
    /// [`ConvError::UnsupportedFilter`] if `len` is even, the taps are not exactly
    /// even-symmetric (`tap(k) == tap(len − 1 − k)`), or `‖h‖₁` could overflow the
    /// accumulator; the usual length and workspace errors otherwise.
    pub fn prepare_with<F: Fn(usize) -> i32>(
        len: usize,
        tap: F,
        config: FixedQ31ApproxDirectConfig,
        workspace: &'a mut [i32],
    ) -> Result<Self, ConvError> {
        if len > config.max_ir_len {
            return Err(ConvError::IrTooLong {
                ir_len: len,
                max_ir_len: config.max_ir_len,
            });
        }
        let l1 = Self::filter_l1(len, &tap)?;
        let m = len / 2;
        let required = Self::workspace_len(config.max_ir_len);
        if workspace.len() < required {
            return Err(ConvError::WorkspaceTooSmall {
                required,
                provided: workspace.len(),
            });
        }
        let (coeffs, rest) = workspace[..required].split_at_mut(config.max_ir_len / 2 + 1);
        let coeffs = &mut coeffs[..m + 1];
        let delay = &mut rest[..len - 1 + CHUNK];
        for (k, c) in coeffs.iter_mut().enumerate() {
            *c = tap(k);
        }
        delay.fill(0);
        Ok(Self {
            coeffs,
            delay,
            max_ir_len: config.max_ir_len,
            len,
            error_bound_lsb: 4 * (m as u64 + 1) + l1.div_ceil(1 << 31) + 1,
            saturation_count: 0,
        })
    }

    /// Processes `input` into `output` (equal lengths, any block size).
    ///
    /// # Errors
    /// [`ConvError::MismatchedBufferLength`] if the lengths differ.
    pub fn process_block(&mut self, input: &[i32], output: &mut [i32]) -> Result<(), ConvError> {
        if input.len() != output.len() {
            return Err(ConvError::MismatchedBufferLength {
                expected: input.len(),
                actual: output.len(),
            });
        }
        for (x, y) in input.chunks(CHUNK).zip(output.chunks_mut(CHUNK)) {
            self.process_chunk(x, y);
        }
        Ok(())
    }

    /// Up to `CHUNK` samples.
    fn process_chunk(&mut self, x: &[i32], y: &mut [i32]) {
        let n = x.len();
        let len = self.len;
        let past = len - 1;
        let m = len / 2;
        for (d, &v) in self.delay[past..past + n].iter_mut().zip(x) {
            *d = v >> 1;
        }
        let (h, center) = (&self.coeffs[..m], self.coeffs[m]);
        let mut saturated = 0u64;
        let groups = n / 4;
        for g in 0..groups {
            let s = 4 * g;
            let a = kernel4(&self.delay[s..s + len + 3], h, center);
            for (out, &acc) in y[s..s + 4].iter_mut().zip(&a) {
                *out = q29_to_q31(acc, &mut saturated);
            }
        }
        for (i, out) in y.iter_mut().enumerate().skip(4 * groups) {
            let acc = kernel1(&self.delay[i..i + len], h, center);
            *out = q29_to_q31(acc, &mut saturated);
        }
        self.saturation_count += saturated;
        self.delay.copy_within(n..n + past, 0);
    }

    /// Clears the history and the saturation counter, keeping the filter.
    pub fn reset(&mut self) {
        self.delay.fill(0);
        self.saturation_count = 0;
    }

    /// Algorithmic latency in samples (always `0`).
    #[inline]
    pub const fn latency_samples(&self) -> usize {
        0
    }

    /// Output samples clipped by saturation since `prepare` or [`Self::reset`].
    #[inline]
    pub const fn saturation_count(&self) -> u64 {
        self.saturation_count
    }

    /// Runtime metadata, including the guaranteed error bound.
    pub const fn capabilities(&self) -> FixedQ31ApproxDirectCapabilities {
        FixedQ31ApproxDirectCapabilities {
            max_ir_len: self.max_ir_len,
            active_ir_len: self.len,
            products_per_sample: self.len / 2 + 1,
            error_bound_lsb: self.error_bound_lsb,
        }
    }
}
