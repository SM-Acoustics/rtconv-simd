// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! Uniform Partitioned Frequency-Domain Delay Line (FDL) convolution engine
//! using 50% Overlap-Save (OLS).
//!
//! ## Choice of Overlap-Save (OLS) over Overlap-Add (OLA)
//! - Each IR partition of length `B` (`block_size`) is zero-padded to `N = 2B`
//!   and pre-transformed once during `prepare()`.
//! - Each input block of length `B` is concatenated with the previous block
//!   `[prev_block, cur_block]` to form an `N`-sample frame, transformed once,
//!   and pushed into the FDL ring buffer.
//! - After SIMD complex multiply-accumulate across all `P` partitions and a
//!   single normalized `N`-point IFFT, the first `B` samples (circular aliasing)
//!   are discarded and the second `B` samples `time_buf[B..2B]` are the exact
//!   linear convolution output.
//! - Compared to OLA, OLS eliminates the output overlap-add state buffer and
//!   post-IFFT summation pass, reducing memory traffic and simplifying RT bounds.

mod exchange;
mod process;

pub use exchange::FilterBank;

use crate::dsp::backend::Backend;
use crate::dsp::fft::{FftEngine, FftSize};
use crate::dsp::simd_fft::RtFft;
use crate::dsp::simd_kernels::{copy_flush_tiny, flush_tiny_in_place};
use crate::engine::{Capabilities, EngineKind};
use crate::error::ConvError;

/// Configuration for [`UniformConvolver`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct UniformConfig {
    /// Processing block size `B` in samples (power of two in `32..=8192`).
    /// Corresponding FFT size is `N = 2 * B` (`64..=16384`).
    pub block_size: usize,
    /// Maximum supported impulse response length in samples.
    pub max_ir_len: usize,
}

/// Checked workspace layout and memory requirements for [`UniformConvolver`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct UniformMemoryReq {
    /// Processing block size `B`.
    pub block_size: usize,
    /// FFT size `N = 2 * B`.
    pub fft_size: FftSize,
    /// Non-redundant complex bins `N / 2 + 1`.
    pub spectrum_bins: usize,
    /// Maximum number of uniform partitions `ceil(max_ir_len / B)`.
    pub max_partitions: usize,
    /// `f32` elements for precomputed IR partition spectra (real + imag).
    pub ir_spectra_f32: usize,
    /// `f32` elements for FDL input spectra ring buffer (real + imag).
    pub fdl_spectra_f32: usize,
    /// `f32` elements for previous input block, time-domain FFT frame, accumulator, and FFT scratch.
    pub scratch_and_state_f32: usize,
    /// Total `f32` elements required in caller workspace.
    pub total_f32: usize,
    /// Total workspace size in bytes.
    pub total_bytes: usize,
}

/// Zero-allocation, `no_std` uniform partitioned FDL convolver.
pub struct UniformConvolver<'a, F: FftEngine = RtFft> {
    pub(super) fft: F,
    pub(super) backend: Backend,
    pub(super) block_size: usize,
    pub(super) fft_size: FftSize,
    pub(super) bins: usize,
    max_ir_len: usize,
    pub(super) active_ir_len: usize,
    pub(super) num_partitions: usize,
    pub(super) fdl_head: usize,

    pub(super) ir_re: &'a mut [f32],
    pub(super) ir_im: &'a mut [f32],
    pub(super) fdl_re: &'a mut [f32],
    pub(super) fdl_im: &'a mut [f32],
    pub(super) prev_input: &'a mut [f32],
    pub(super) time_buf: &'a mut [f32],
    pub(super) acc_re: &'a mut [f32],
    pub(super) acc_im: &'a mut [f32],
    pub(super) fft_scratch: &'a mut [f32],
}

impl<'a> UniformConvolver<'a, RtFft> {
    /// Required `&mut [f32]` workspace length for `config` using [`RtFft`].
    pub fn workspace_len(config: UniformConfig) -> Result<usize, ConvError> {
        Ok(Self::memory_requirements(config, &RtFft::auto())?.total_f32)
    }

    /// Initializes [`UniformConvolver`] with [`Backend::auto()`] and [`RtFft::auto()`].
    pub fn prepare_auto(
        ir: &[f32],
        config: UniformConfig,
        workspace: &'a mut [f32],
    ) -> Result<Self, ConvError> {
        Self::prepare(ir, config, workspace, Backend::auto(), RtFft::auto())
    }
}

impl<'a, F: FftEngine> UniformConvolver<'a, F> {
    /// Computes checked workspace requirements for `config` and `fft`.
    pub fn memory_requirements(
        config: UniformConfig,
        fft: &F,
    ) -> Result<UniformMemoryReq, ConvError> {
        if config.max_ir_len == 0 {
            return Err(ConvError::EmptyIr);
        }
        let fft_size = FftSize::from_block_size(config.block_size)?;
        if !fft.supports_size(fft_size) {
            return Err(ConvError::UnsupportedFftSize {
                fft_size: fft_size.len(),
            });
        }

        let b = config.block_size;
        let n = fft_size.len();
        let bins = fft_size.spectrum_bins();
        let max_partitions = config
            .max_ir_len
            .checked_add(b - 1)
            .ok_or(ConvError::ArithmeticOverflow)?
            / b;

        let part_plane = max_partitions
            .checked_mul(bins)
            .ok_or(ConvError::ArithmeticOverflow)?;
        let ir_spectra_f32 = part_plane
            .checked_mul(2)
            .ok_or(ConvError::ArithmeticOverflow)?;
        let fdl_spectra_f32 = ir_spectra_f32;

        let fft_scratch_len = fft.scratch_len_f32(fft_size);
        let acc_total = bins.checked_mul(2).ok_or(ConvError::ArithmeticOverflow)?;
        let scratch_and_state_f32 = b
            .checked_add(n)
            .and_then(|v| v.checked_add(acc_total))
            .and_then(|v| v.checked_add(fft_scratch_len))
            .ok_or(ConvError::ArithmeticOverflow)?;

        let total_f32 = ir_spectra_f32
            .checked_add(fdl_spectra_f32)
            .and_then(|v| v.checked_add(scratch_and_state_f32))
            .ok_or(ConvError::ArithmeticOverflow)?;
        let total_bytes = total_f32
            .checked_mul(core::mem::size_of::<f32>())
            .ok_or(ConvError::ArithmeticOverflow)?;

        Ok(UniformMemoryReq {
            block_size: b,
            fft_size,
            spectrum_bins: bins,
            max_partitions,
            ir_spectra_f32,
            fdl_spectra_f32,
            scratch_and_state_f32,
            total_f32,
            total_bytes,
        })
    }

    /// Validates configuration and impulse response, precomputes all partition
    /// spectra inside caller-owned `workspace`, and returns an initialized engine.
    pub fn prepare(
        ir: &[f32],
        config: UniformConfig,
        workspace: &'a mut [f32],
        backend: Backend,
        fft: F,
    ) -> Result<Self, ConvError> {
        let req = Self::memory_requirements(config, &fft)?;
        if ir.is_empty() {
            return Err(ConvError::EmptyIr);
        }
        if ir.len() > config.max_ir_len {
            return Err(ConvError::IrTooLong {
                ir_len: ir.len(),
                max_ir_len: config.max_ir_len,
            });
        }
        for (idx, &coeff) in ir.iter().enumerate() {
            if !coeff.is_finite() {
                return Err(ConvError::NonFiniteCoefficient { index: idx });
            }
        }
        if workspace.len() < req.total_f32 {
            return Err(ConvError::WorkspaceTooSmall {
                required: req.total_f32,
                provided: workspace.len(),
            });
        }

        let b = req.block_size;
        let n = req.fft_size.len();
        let bins = req.spectrum_bins;
        let plane = req.max_partitions * bins;
        let fft_scratch_len = fft.scratch_len_f32(req.fft_size);

        let (ir_re, rest) = workspace.split_at_mut(plane);
        let (ir_im, rest) = rest.split_at_mut(plane);
        let (fdl_re, rest) = rest.split_at_mut(plane);
        let (fdl_im, rest) = rest.split_at_mut(plane);
        let (prev_input, rest) = rest.split_at_mut(b);
        let (time_buf, rest) = rest.split_at_mut(n);
        let (acc_re, rest) = rest.split_at_mut(bins);
        let (acc_im, rest) = rest.split_at_mut(bins);
        let (fft_scratch, _) = rest.split_at_mut(fft_scratch_len);

        ir_re.fill(0.0);
        ir_im.fill(0.0);
        fdl_re.fill(0.0);
        fdl_im.fill(0.0);
        prev_input.fill(0.0);
        time_buf.fill(0.0);
        acc_re.fill(0.0);
        acc_im.fill(0.0);
        fft_scratch.fill(0.0);

        let num_partitions = ir.len().div_ceil(b);

        let mut p = 0;
        while p < num_partitions {
            let start = p * b;
            let end = (start + b).min(ir.len());
            let chunk_len = end - start;

            time_buf.fill(0.0);
            copy_flush_tiny(&mut time_buf[..chunk_len], &ir[start..end]);

            let off = p * bins;
            fft.rfft_forward(
                req.fft_size,
                time_buf,
                &mut ir_re[off..off + bins],
                &mut ir_im[off..off + bins],
                fft_scratch,
            )?;
            flush_tiny_in_place(&mut ir_re[off..off + bins]);
            flush_tiny_in_place(&mut ir_im[off..off + bins]);
            p += 1;
        }
        time_buf.fill(0.0);

        Ok(Self {
            fft,
            backend,
            block_size: b,
            fft_size: req.fft_size,
            bins,
            max_ir_len: config.max_ir_len,
            active_ir_len: ir.len(),
            num_partitions,
            fdl_head: 0,
            ir_re,
            ir_im,
            fdl_re,
            fdl_im,
            prev_input,
            time_buf,
            acc_re,
            acc_im,
            fft_scratch,
        })
    }

    /// Resets the FDL ring buffer and overlap state without deallocating memory.
    #[inline]
    pub fn reset(&mut self) {
        self.fdl_re.fill(0.0);
        self.fdl_im.fill(0.0);
        self.prev_input.fill(0.0);
        self.time_buf.fill(0.0);
        self.acc_re.fill(0.0);
        self.acc_im.fill(0.0);
        self.fdl_head = 0;
    }

    /// Internal algorithmic latency in samples for block-aligned `process_block` calls.
    #[inline]
    pub const fn latency_samples(&self) -> usize {
        0
    }

    /// Processing block size `B` in samples.
    #[inline]
    pub const fn block_size(&self) -> usize {
        self.block_size
    }

    /// Active number of uniform partitions.
    #[inline]
    pub const fn num_partitions(&self) -> usize {
        self.num_partitions
    }

    /// Engine capabilities and runtime metadata.
    #[inline]
    pub fn capabilities(&self) -> Capabilities {
        Capabilities {
            engine: EngineKind::Uniform,
            simd_backend: self.backend.name(),
            simd_active: self.backend.is_simd_active(),
            fft_backend: self.fft.name(),
            fft_is_simd: self.fft.is_simd_accelerated(),
            block_size: Some(self.block_size),
            fft_size: Some(self.fft_size.len()),
            max_ir_len: self.max_ir_len,
            active_ir_len: self.active_ir_len,
            latency_samples: 0,
        }
    }
}
