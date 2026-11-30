// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics) and contributors
// SPDX-License-Identifier: MPL-2.0

//! Zero-latency Hybrid FIR convolver in Q1.31 (`FixedQ31HybridConvolver`).
//!
//! The same structure as the `f32` [`HybridConvolver`](crate::HybridConvolver), on 32-bit
//! integers, for audio that carries 24 or 32 bits and for targets without an FPU:
//!
//! 1. an exact time-domain [`FixedQ31DirectConvolver`] covers the head `h[0..head_len]`;
//! 2. a frequency-domain [`FixedQ31UniformConvolver`] covers the tail `h[head_len..]` with
//!    partition block size `tail_block_size == head_len`.
//!
//! ## Alignment and latency
//! The tail contribution at sample `n` is `sum_{j>=0} h[B + j] * x[n - B - j]`, so the tail output
//! of block `m` depends only on `x[0 .. m*B)`, which has fully arrived when block `m - 1` ends.
//! The convolver computes the head immediately, adds the tail block computed one block earlier,
//! stages the input and runs one uniform step whenever `B` samples are staged. The result has **0
//! samples of algorithmic latency** for any host block size (smaller, equal or larger than `B`),
//! and the output does not depend on how the host splits the stream into blocks.
//!
//! ## Numeric contract
//! Head and tail are each rounded once (round to nearest even) to a **wide** value that is *not*
//! saturated, added in 64 bits, and the total is saturated **once**, symmetrically to
//! `±(2^31 − 1)`. A partial sum that leaves the Q1.31 range therefore never changes an in-range
//! total (a head that overshoots and a tail that cancels it give the exact answer), and the result
//! can differ from a single rounding of the exact convolution by up to one LSB on top of the
//! tail's own transform error (the SNR of [`FixedQ31UniformConvolver`]).
//! [`FixedQ31HybridConvolver::saturation_count`] counts the output samples the total clipped.
//!
//! Earlier versions saturated the head and the tail separately before adding them; that clipped
//! a partial sum that a cancelling part would have brought back into range, with errors of
//! hundreds of millions of LSB (found by the adversarial review, `docs/ADVERSARIAL-QA.md`).
//!
//! ## What it deliberately does not do
//! - **No Q1.15 variant**: 16-bit resolution is not enough for a hybrid meant for 24/32-bit audio.
//! - **No tail spreading**: the `f32` engine can distribute the tail FFT over the callbacks of a
//!   block (`SPREAD`); the Q1.31 uniform engine has no time-distributed API, so the tail runs in
//!   one burst every `B` samples and the worst callback pays for one tail step plus the head.
//!   [`FixedQ31NonUniformConvolver`](crate::FixedQ31NonUniformConvolver) is the time-distributed
//!   Q1.31 engine.
//!
//! ## Example
//! ```
//! use rtconv_simd::{FixedQ31HybridConfig, FixedQ31HybridConvolver};
//!
//! let ir: Vec<i32> = (0..100).map(|k| if k == 0 { i32::MAX / 2 } else { 1 << 20 }).collect();
//! let cfg = FixedQ31HybridConfig { head_len: 32, tail_block_size: 32, max_ir_len: 128 };
//! let req = FixedQ31HybridConvolver::memory_requirements(cfg).unwrap();
//! let mut workspace = vec![0i32; req.total_i32];
//! let mut conv = FixedQ31HybridConvolver::prepare(&ir, cfg, &mut workspace).unwrap();
//!
//! let mut input = [0i32; 16];
//! input[0] = i32::MAX / 2; // 0.5 in Q1.31
//! let mut output = [0i32; 16];
//! conv.process_block(&input, &mut output).unwrap(); // any host block size, 0 samples of latency
//! assert!((output[0] - i32::MAX / 4).abs() <= 2); // 0.5 * 0.5
//! ```

use crate::dsp::fft::FftSize;
use crate::dsp::fixed::fft_q15::fixed_fft_supports_size;
use crate::engine::direct::q31::{FixedQ31DirectConfig, FixedQ31DirectConvolver, sat_q31_sym};
use crate::engine::uniform::q31::{FixedQ31UniformConfig, FixedQ31UniformConvolver};
use crate::error::ConvError;

/// Configuration for [`FixedQ31HybridConvolver`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FixedQ31HybridConfig {
    /// Length of the direct head in samples. Must equal `tail_block_size`.
    pub head_len: usize,
    /// Partition block size `B` of the FFT tail: a power of two in `32..=1024` (`N64..=N2048`).
    pub tail_block_size: usize,
    /// Maximum supported total impulse response length in samples.
    pub max_ir_len: usize,
}

/// Checked `&mut [i32]` workspace requirements for [`FixedQ31HybridConvolver`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FixedQ31HybridMemoryRequirements {
    /// Words for the direct head.
    pub direct_i32: usize,
    /// Words for the uniform tail (`0` if `max_ir_len <= head_len`).
    pub uniform_i32: usize,
    /// Words for the tail input staging block and the two halves of the wide tail output block
    /// (`3 * tail_block_size`).
    pub staging_i32: usize,
    /// Total required words.
    pub total_i32: usize,
    /// Total workspace bytes.
    pub total_bytes: usize,
}

/// Runtime metadata of a prepared [`FixedQ31HybridConvolver`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FixedQ31HybridCapabilities {
    /// Direct head length (equals the tail block size).
    pub head_len: usize,
    /// Tail partition block size `B`.
    pub tail_block_size: usize,
    /// FFT length of the tail (`2 * B`).
    pub fft_size: usize,
    /// Maximum supported impulse response length.
    pub max_ir_len: usize,
    /// Length of the active filter.
    pub active_ir_len: usize,
    /// Active tail partitions (`0` when the filter fits in the head).
    pub tail_partitions: usize,
    /// Algorithmic latency in samples (always `0`).
    pub latency_samples: usize,
}

/// Zero-allocation, `no_std` Q1.31 hybrid direct + uniform FFT convolver.
pub struct FixedQ31HybridConvolver<'a> {
    direct: FixedQ31DirectConvolver<'a>,
    tail: Option<FixedQ31UniformConvolver<'a>>,
    tail_in_buf: &'a mut [i32],
    /// Bits 63..32 of the wide tail output of the previous tail block.
    tail_out_hi: &'a mut [i32],
    /// Bits 31..0 of the same value.
    tail_out_lo: &'a mut [i32],
    tail_pos: usize,
    tail_block_size: usize,
    max_ir_len: usize,
    active_ir_len: usize,
    sum_saturations: u64,
}

impl<'a> FixedQ31HybridConvolver<'a> {
    /// Exact `&mut [i32]` workspace requirements for `config`.
    pub fn memory_requirements(
        config: FixedQ31HybridConfig,
    ) -> Result<FixedQ31HybridMemoryRequirements, ConvError> {
        if config.max_ir_len == 0 {
            return Err(ConvError::EmptyIr);
        }
        let fft = FftSize::from_block_size(config.tail_block_size)?;
        if !fixed_fft_supports_size(fft) {
            return Err(ConvError::UnsupportedFftSize {
                fft_size: fft.len(),
            });
        }
        if config.head_len != config.tail_block_size {
            return Err(ConvError::InvalidHybridConfig {
                head_len: config.head_len,
                tail_block_size: config.tail_block_size,
            });
        }
        let direct = FixedQ31DirectConvolver::memory_requirements(FixedQ31DirectConfig {
            max_ir_len: config.head_len.min(config.max_ir_len),
        })?;
        let tail_max = config.max_ir_len.saturating_sub(config.head_len);
        let uniform_i32 = if tail_max > 0 {
            FixedQ31UniformConvolver::memory_requirements(FixedQ31UniformConfig {
                block_size: config.tail_block_size,
                max_ir_len: tail_max,
            })?
            .total_i32
        } else {
            0
        };
        let staging_i32 = config
            .tail_block_size
            .checked_mul(3)
            .ok_or(ConvError::ArithmeticOverflow)?;
        let total_i32 = direct
            .total_i32
            .checked_add(uniform_i32)
            .and_then(|v| v.checked_add(staging_i32))
            .ok_or(ConvError::ArithmeticOverflow)?;
        let total_bytes = total_i32
            .checked_mul(core::mem::size_of::<i32>())
            .ok_or(ConvError::ArithmeticOverflow)?;
        Ok(FixedQ31HybridMemoryRequirements {
            direct_i32: direct.total_i32,
            uniform_i32,
            staging_i32,
            total_i32,
            total_bytes,
        })
    }

    /// Prepares the convolver from Q1.31 taps (`tap / 2^31`).
    pub fn prepare(
        ir: &[i32],
        config: FixedQ31HybridConfig,
        workspace: &'a mut [i32],
    ) -> Result<Self, ConvError> {
        Self::prepare_with(ir.len(), |i| ir[i], config, workspace)
    }

    /// Prepares the convolver from `len` Q1.31 taps produced by `tap(i)`.
    pub fn prepare_with<F: Fn(usize) -> i32>(
        len: usize,
        tap: F,
        config: FixedQ31HybridConfig,
        workspace: &'a mut [i32],
    ) -> Result<Self, ConvError> {
        let req = Self::memory_requirements(config)?;
        if len == 0 {
            return Err(ConvError::EmptyIr);
        }
        if len > config.max_ir_len {
            return Err(ConvError::IrTooLong {
                ir_len: len,
                max_ir_len: config.max_ir_len,
            });
        }
        if workspace.len() < req.total_i32 {
            return Err(ConvError::WorkspaceTooSmall {
                required: req.total_i32,
                provided: workspace.len(),
            });
        }
        let (direct_ws, rest) = workspace.split_at_mut(req.direct_i32);
        let (uniform_ws, rest) = rest.split_at_mut(req.uniform_i32);
        let (tail_in_buf, rest) = rest.split_at_mut(config.tail_block_size);
        let (tail_out_hi, rest) = rest.split_at_mut(config.tail_block_size);
        let (tail_out_lo, _) = rest.split_at_mut(config.tail_block_size);
        tail_in_buf.fill(0);
        tail_out_hi.fill(0);
        tail_out_lo.fill(0);

        let head_len = len.min(config.head_len);
        let direct = FixedQ31DirectConvolver::prepare_with(
            head_len,
            &tap,
            FixedQ31DirectConfig {
                max_ir_len: config.head_len.min(config.max_ir_len),
            },
            direct_ws,
        )?;
        let tail = if len > config.head_len {
            Some(FixedQ31UniformConvolver::prepare_with(
                len - config.head_len,
                |k| tap(config.head_len + k),
                FixedQ31UniformConfig {
                    block_size: config.tail_block_size,
                    max_ir_len: config.max_ir_len - config.head_len,
                },
                uniform_ws,
            )?)
        } else {
            None
        };
        Ok(Self {
            direct,
            tail,
            tail_in_buf,
            tail_out_hi,
            tail_out_lo,
            tail_pos: 0,
            tail_block_size: config.tail_block_size,
            max_ir_len: config.max_ir_len,
            active_ir_len: len,
            sum_saturations: 0,
        })
    }

    /// Processes `input` into `output` (equal lengths, any block size, including blocks smaller
    /// or larger than the tail block size).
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
        // The head answers immediately for h[0..head_len] and the tail block computed one block
        // earlier is added; both parts stay wide (rounded, not saturated) and the total is
        // saturated once. The input is staged and one uniform step runs whenever a full block is
        // staged.
        let Some(tail) = self.tail.as_mut() else {
            self.direct.process_block(input, output)?;
            return Ok(());
        };
        let block = self.tail_block_size;
        let mut done = 0;
        while done < input.len() {
            let chunk = (input.len() - done).min(block - self.tail_pos);
            let pos = self.tail_pos;
            let outs = &mut output[done..done + chunk];
            let ins = &input[done..done + chunk];
            let stage_in = &mut self.tail_in_buf[pos..pos + chunk];
            let hi = &self.tail_out_hi[pos..pos + chunk];
            let lo = &self.tail_out_lo[pos..pos + chunk];
            for ((((y, &x), s), &h), &l) in outs.iter_mut().zip(ins).zip(stage_in).zip(hi).zip(lo) {
                let tail_wide = (i64::from(h) << 32) | i64::from(l as u32);
                let head_wide = self.direct.process_sample_wide(x);
                let (v, clipped) = sat_q31_sym(head_wide.saturating_add(tail_wide));
                self.sum_saturations += u64::from(clipped);
                *y = v;
                *s = x;
            }
            self.tail_pos += chunk;
            done += chunk;
            if self.tail_pos == block {
                tail.process_block_wide(self.tail_in_buf, self.tail_out_hi, self.tail_out_lo)?;
                self.tail_pos = 0;
            }
        }
        Ok(())
    }

    /// Clears the head, the tail and the staging blocks, and the saturation counters, keeping the
    /// filter.
    pub fn reset(&mut self) {
        self.direct.reset();
        if let Some(tail) = self.tail.as_mut() {
            tail.reset();
        }
        self.tail_in_buf.fill(0);
        self.tail_out_hi.fill(0);
        self.tail_out_lo.fill(0);
        self.tail_pos = 0;
        self.sum_saturations = 0;
    }

    /// Algorithmic latency in samples (always `0`).
    #[inline]
    pub const fn latency_samples(&self) -> usize {
        0
    }

    /// Output samples clipped by the single final saturation since `prepare` or [`Self::reset`].
    /// With a tail, the head and the tail do not saturate on their own (see the numeric contract);
    /// a filter that fits in the head is the direct engine alone and counts its own clipping.
    pub fn saturation_count(&self) -> u64 {
        self.direct.saturation_count() + self.sum_saturations
    }

    /// Runtime metadata.
    pub fn capabilities(&self) -> FixedQ31HybridCapabilities {
        FixedQ31HybridCapabilities {
            head_len: self.tail_block_size,
            tail_block_size: self.tail_block_size,
            fft_size: 2 * self.tail_block_size,
            max_ir_len: self.max_ir_len,
            active_ir_len: self.active_ir_len,
            tail_partitions: self
                .tail
                .as_ref()
                .map_or(0, |t| t.capabilities().active_partitions),
            latency_samples: 0,
        }
    }
}
