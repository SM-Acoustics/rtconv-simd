// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics) and contributors
// SPDX-License-Identifier: MPL-2.0

//! Frequency-domain MIMO convolution: every input block is transformed **once**, every output
//! block is inverse-transformed **once**, and only the spectral multiply-accumulates are per path
//! (issue #18; Wefers 2015, §4.2 and §5.5).
//!
//! `P` inputs and `Q` outputs are connected by up to `P x Q` FIR paths `h_{io}`:
//! `y_o = sum_i h_{io} * x_i`. Independent mono instances would need `P x Q` forward and `P x Q`
//! inverse transforms per block; here `P` and `Q`. The typical uses are the single-input,
//! multi-output crossover (`SIMO`: one source, one FIR per way, transform savings of
//! `(Q - 1) / Q` of the forward ones), binaural rendering (one source, two HRIRs) and true stereo
//! reverb (`2 x 2`).
//!
//! The engine is the uniform partitioned overlap-save convolver of
//! [`UniformConvolver`](crate::UniformConvolver) generalized to several spectral delay lines: one
//! FDL per input, one IR spectrum set per path, one accumulator reused per output. All paths use
//! the same block size and the longest path's partition count (shorter paths are zero-padded).
//! For a single input the arithmetic of every output is exactly that of an independent
//! `UniformConvolver` on the same filter, so the outputs are bit-identical to independent
//! instances; with several inputs the sum over the inputs is accumulated in the spectral domain.
//!
//! Real-time contract: `prepare`, `set_path` and `set_path_with` are Class B (they run FFTs); the
//! engine never allocates, and `process_block` runs `P` forward and `Q` inverse transforms plus
//! `P x Q` spectral accumulations, with no lock, clock or allocation.

use crate::dsp::backend::SimdBackend;
use crate::dsp::fft::{FftBackend, FftSize, MicroFftBackend};
use crate::dsp::simd_kernels::{
    cmac_fdl_scalar, cmac_fdl_simd, copy_flush_tiny, flush_tiny_in_place,
};
use crate::engine::Capabilities;
use crate::engine::EngineKind;
use crate::error::ConvError;

/// Configuration for [`MimoConvolver`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MimoConfig {
    /// Partition block size `B` (a power of two supported by the FFT backend).
    pub block_size: usize,
    /// Number of inputs `P`.
    pub inputs: usize,
    /// Number of outputs `Q`.
    pub outputs: usize,
    /// Longest filter of any path, in taps.
    pub max_ir_len: usize,
}

impl MimoConfig {
    /// Workspace words for this configuration given the FFT backend's scratch length
    /// (`FftBackend::scratch_len_f32`), as a `const fn` for static sizing. No overflow checks
    /// (an overflowing configuration fails compilation when evaluated in a `const`).
    pub const fn workspace_len(&self, fft_scratch_len: usize) -> usize {
        let b = self.block_size;
        let n = 2 * b;
        let bins = b + 1;
        let partitions = self.max_ir_len.div_ceil(b);
        let plane = partitions * bins;
        let ir = 2 * self.inputs * self.outputs * plane;
        let fdl = 2 * self.inputs * plane;
        ir + fdl + self.inputs * b + n + 2 * bins + fft_scratch_len
    }
}

/// Checked workspace requirements of a [`MimoConvolver`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MimoMemoryRequirements {
    /// Partition block size `B`.
    pub block_size: usize,
    /// FFT size `N = 2B`.
    pub fft_size: FftSize,
    /// Spectrum bins per partition (`B + 1`).
    pub spectrum_bins: usize,
    /// Partitions of every path (`ceil(max_ir_len / B)`).
    pub partitions: usize,
    /// Words of the IR spectra of all paths.
    pub ir_spectra_f32: usize,
    /// Words of the input spectral delay lines.
    pub fdl_spectra_f32: usize,
    /// Total `f32` words.
    pub total_f32: usize,
    /// Total bytes.
    pub total_bytes: usize,
}

/// Zero-allocation `P x Q` frequency-domain convolver with shared transforms.
pub struct MimoConvolver<'a, F: FftBackend = MicroFftBackend> {
    fft: F,
    backend: SimdBackend,
    block_size: usize,
    fft_size: FftSize,
    bins: usize,
    inputs: usize,
    outputs: usize,
    max_ir_len: usize,
    partitions: usize,
    fdl_head: usize,
    /// Words per `partitions x bins` plane.
    plane: usize,
    ir_re: &'a mut [f32],
    ir_im: &'a mut [f32],
    fdl_re: &'a mut [f32],
    fdl_im: &'a mut [f32],
    prev_input: &'a mut [f32],
    time_buf: &'a mut [f32],
    acc_re: &'a mut [f32],
    acc_im: &'a mut [f32],
    fft_scratch: &'a mut [f32],
}

impl<'a, F: FftBackend> MimoConvolver<'a, F> {
    /// Checked workspace requirements for `config` and `fft`.
    pub fn memory_requirements(
        config: MimoConfig,
        fft: &F,
    ) -> Result<MimoMemoryRequirements, ConvError> {
        if config.max_ir_len == 0 {
            return Err(ConvError::EmptyIr);
        }
        if config.inputs == 0 || config.outputs == 0 {
            return Err(ConvError::InvalidNonUniformConfig);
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
        let partitions = config
            .max_ir_len
            .checked_add(b - 1)
            .ok_or(ConvError::ArithmeticOverflow)?
            / b;
        let plane = partitions
            .checked_mul(bins)
            .ok_or(ConvError::ArithmeticOverflow)?;
        let paths = config
            .inputs
            .checked_mul(config.outputs)
            .ok_or(ConvError::ArithmeticOverflow)?;
        let ir_spectra_f32 = plane
            .checked_mul(paths)
            .and_then(|v| v.checked_mul(2))
            .ok_or(ConvError::ArithmeticOverflow)?;
        let fdl_spectra_f32 = plane
            .checked_mul(config.inputs)
            .and_then(|v| v.checked_mul(2))
            .ok_or(ConvError::ArithmeticOverflow)?;
        let state = config
            .inputs
            .checked_mul(b)
            .and_then(|v| v.checked_add(n))
            .and_then(|v| v.checked_add(2 * bins))
            .and_then(|v| v.checked_add(fft.scratch_len_f32(fft_size)))
            .ok_or(ConvError::ArithmeticOverflow)?;
        let total_f32 = ir_spectra_f32
            .checked_add(fdl_spectra_f32)
            .and_then(|v| v.checked_add(state))
            .ok_or(ConvError::ArithmeticOverflow)?;
        Ok(MimoMemoryRequirements {
            block_size: b,
            fft_size,
            spectrum_bins: bins,
            partitions,
            ir_spectra_f32,
            fdl_spectra_f32,
            total_f32,
            total_bytes: total_f32
                .checked_mul(core::mem::size_of::<f32>())
                .ok_or(ConvError::ArithmeticOverflow)?,
        })
    }

    /// Prepares a convolver with every path silent (no filter set); call [`Self::set_path`] for
    /// each path that carries one.
    pub fn prepare(
        config: MimoConfig,
        workspace: &'a mut [f32],
        backend: SimdBackend,
        fft: F,
    ) -> Result<Self, ConvError> {
        let req = Self::memory_requirements(config, &fft)?;
        if workspace.len() < req.total_f32 {
            return Err(ConvError::WorkspaceTooSmall {
                required: req.total_f32,
                provided: workspace.len(),
            });
        }
        let b = config.block_size;
        let n = req.fft_size.len();
        let bins = req.spectrum_bins;
        let plane = req.partitions * bins;
        let paths = config.inputs * config.outputs;
        let scratch_len = fft.scratch_len_f32(req.fft_size);
        let (ir_re, rest) = workspace.split_at_mut(paths * plane);
        let (ir_im, rest) = rest.split_at_mut(paths * plane);
        let (fdl_re, rest) = rest.split_at_mut(config.inputs * plane);
        let (fdl_im, rest) = rest.split_at_mut(config.inputs * plane);
        let (prev_input, rest) = rest.split_at_mut(config.inputs * b);
        let (time_buf, rest) = rest.split_at_mut(n);
        let (acc_re, rest) = rest.split_at_mut(bins);
        let (acc_im, rest) = rest.split_at_mut(bins);
        let (fft_scratch, _) = rest.split_at_mut(scratch_len);
        for s in [
            &mut *ir_re,
            &mut *ir_im,
            &mut *fdl_re,
            &mut *fdl_im,
            &mut *prev_input,
            &mut *time_buf,
            &mut *acc_re,
            &mut *acc_im,
            &mut *fft_scratch,
        ] {
            s.fill(0.0);
        }
        Ok(Self {
            fft,
            backend,
            block_size: b,
            fft_size: req.fft_size,
            bins,
            inputs: config.inputs,
            outputs: config.outputs,
            max_ir_len: config.max_ir_len,
            partitions: req.partitions,
            fdl_head: 0,
            plane,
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

    /// Sets the filter of the path `input -> output` from `ir` (replacing any previous one).
    pub fn set_path(&mut self, input: usize, output: usize, ir: &[f32]) -> Result<(), ConvError> {
        if let Some(c) = ir.iter().position(|v| !v.is_finite()) {
            return Err(ConvError::NonFiniteCoefficient { index: c });
        }
        self.set_path_with(input, output, ir.len(), |i| ir[i])
    }

    /// Sets the filter of the path `input -> output` from `len` taps produced by `tap(i)`.
    pub fn set_path_with<T: Fn(usize) -> f32>(
        &mut self,
        input: usize,
        output: usize,
        len: usize,
        tap: T,
    ) -> Result<(), ConvError> {
        if input >= self.inputs || output >= self.outputs {
            return Err(ConvError::PathOutOfRange { input, output });
        }
        if len == 0 {
            return Err(ConvError::EmptyIr);
        }
        if len > self.max_ir_len {
            return Err(ConvError::IrTooLong {
                ir_len: len,
                max_ir_len: self.max_ir_len,
            });
        }
        let b = self.block_size;
        let path = input * self.outputs + output;
        let base = path * self.plane;
        self.ir_re[base..base + self.plane].fill(0.0);
        self.ir_im[base..base + self.plane].fill(0.0);
        for p in 0..len.div_ceil(b) {
            let start = p * b;
            let chunk = (len - start).min(b);
            self.time_buf.fill(0.0);
            for (k, slot) in self.time_buf[..chunk].iter_mut().enumerate() {
                let v = tap(start + k);
                if !v.is_finite() {
                    return Err(ConvError::NonFiniteCoefficient { index: start + k });
                }
                *slot = v;
            }
            flush_tiny_in_place(&mut self.time_buf[..chunk]);
            let off = base + p * self.bins;
            self.fft.rfft_forward(
                self.fft_size,
                self.time_buf,
                &mut self.ir_re[off..off + self.bins],
                &mut self.ir_im[off..off + self.bins],
                self.fft_scratch,
            )?;
            flush_tiny_in_place(&mut self.ir_re[off..off + self.bins]);
            flush_tiny_in_place(&mut self.ir_im[off..off + self.bins]);
        }
        self.time_buf.fill(0.0);
        Ok(())
    }

    /// Processes one block of `B` samples on every input and produces one on every output.
    ///
    /// `inputs.len()` must be the number of inputs, `outputs.len()` the number of outputs, and
    /// every slice `block_size` samples long.
    pub fn process_block(
        &mut self,
        inputs: &[&[f32]],
        outputs: &mut [&mut [f32]],
    ) -> Result<(), ConvError> {
        let b = self.block_size;
        if inputs.len() != self.inputs {
            return Err(ConvError::MismatchedBufferLength {
                expected: self.inputs,
                actual: inputs.len(),
            });
        }
        if outputs.len() != self.outputs {
            return Err(ConvError::MismatchedBufferLength {
                expected: self.outputs,
                actual: outputs.len(),
            });
        }
        for s in inputs {
            if s.len() != b {
                return Err(ConvError::MismatchedBufferLength {
                    expected: b,
                    actual: s.len(),
                });
            }
        }
        for s in outputs.iter() {
            if s.len() != b {
                return Err(ConvError::MismatchedBufferLength {
                    expected: b,
                    actual: s.len(),
                });
            }
        }

        // One forward transform per input.
        self.fdl_head = if self.fdl_head + 1 == self.partitions {
            0
        } else {
            self.fdl_head + 1
        };
        for (i, x) in inputs.iter().enumerate() {
            let prev = &mut self.prev_input[i * b..(i + 1) * b];
            self.time_buf[..b].copy_from_slice(prev);
            copy_flush_tiny(&mut self.time_buf[b..2 * b], x);
            prev.copy_from_slice(&self.time_buf[b..2 * b]);
            let off = i * self.plane + self.fdl_head * self.bins;
            self.fft.rfft_forward(
                self.fft_size,
                self.time_buf,
                &mut self.fdl_re[off..off + self.bins],
                &mut self.fdl_im[off..off + self.bins],
                self.fft_scratch,
            )?;
            flush_tiny_in_place(&mut self.fdl_re[off..off + self.bins]);
            flush_tiny_in_place(&mut self.fdl_im[off..off + self.bins]);
        }

        // One accumulation per path and one inverse transform per output.
        for (o, y) in outputs.iter_mut().enumerate() {
            self.acc_re.fill(0.0);
            self.acc_im.fill(0.0);
            for i in 0..self.inputs {
                let fdl = i * self.plane..(i + 1) * self.plane;
                let path = (i * self.outputs + o) * self.plane;
                let ir = path..path + self.plane;
                if self.backend.is_scalar() {
                    cmac_fdl_scalar(
                        self.acc_re,
                        self.acc_im,
                        &self.fdl_re[fdl.clone()],
                        &self.fdl_im[fdl],
                        &self.ir_re[ir.clone()],
                        &self.ir_im[ir],
                        self.partitions,
                        self.bins,
                        self.fdl_head,
                    );
                } else {
                    cmac_fdl_simd(
                        self.backend.level(),
                        self.acc_re,
                        self.acc_im,
                        &self.fdl_re[fdl.clone()],
                        &self.fdl_im[fdl],
                        &self.ir_re[ir.clone()],
                        &self.ir_im[ir],
                        self.partitions,
                        self.bins,
                        self.fdl_head,
                    );
                }
            }
            flush_tiny_in_place(self.acc_re);
            flush_tiny_in_place(self.acc_im);
            self.fft.rfft_inverse(
                self.fft_size,
                self.acc_re,
                self.acc_im,
                self.time_buf,
                self.fft_scratch,
            )?;
            copy_flush_tiny(y, &self.time_buf[b..2 * b]);
        }
        Ok(())
    }

    /// Clears the input history and the accumulators (the filters stay).
    pub fn reset(&mut self) {
        self.fdl_re.fill(0.0);
        self.fdl_im.fill(0.0);
        self.prev_input.fill(0.0);
        self.time_buf.fill(0.0);
        self.acc_re.fill(0.0);
        self.acc_im.fill(0.0);
        self.fdl_head = 0;
    }

    /// Number of inputs.
    pub const fn inputs(&self) -> usize {
        self.inputs
    }

    /// Number of outputs.
    pub const fn outputs(&self) -> usize {
        self.outputs
    }

    /// Partition block size `B`.
    pub const fn block_size(&self) -> usize {
        self.block_size
    }

    /// Algorithmic latency beyond the host's `B`-sample framing (always `0`).
    pub const fn latency_samples(&self) -> usize {
        0
    }

    /// Engine capabilities and runtime metadata.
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
            active_ir_len: self.max_ir_len,
            latency_samples: 0,
        }
    }
}
