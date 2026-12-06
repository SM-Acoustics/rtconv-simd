// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! Per-path IR setup and multi-channel block execution for [`MimoConvolver`].

use super::MimoConvolver;
use crate::dsp::fft::FftEngine;
use crate::dsp::simd_kernels::{
    cmac_fdl_scalar, cmac_fdl_simd, copy_flush_tiny, flush_tiny_in_place,
};
use crate::error::ConvError;

impl<'a, F: FftEngine> MimoConvolver<'a, F> {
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
}
