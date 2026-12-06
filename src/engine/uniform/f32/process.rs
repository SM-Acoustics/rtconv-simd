// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! Block execution, in-place processing, and time-distributed FDL helpers for [`UniformConvolver`].

use super::UniformConvolver;
use crate::dsp::fft::FftEngine;
use crate::dsp::simd_kernels::{
    cmac_fdl_range_scalar, cmac_fdl_range_simd, cmac_fdl_scalar, cmac_fdl_simd, copy_flush_tiny,
    flush_tiny_in_place,
};
use crate::error::ConvError;

impl<'a, F: FftEngine> UniformConvolver<'a, F> {
    /// Builds the `2B` overlap-save frame `[prev_input, input]`, advances the FDL ring and stores
    /// the frame's spectrum in the new head slot.
    #[inline]
    pub(super) fn push_input(&mut self, input: &[f32]) -> Result<(), ConvError> {
        let b = self.block_size;
        self.time_buf[..b].copy_from_slice(self.prev_input);
        copy_flush_tiny(&mut self.time_buf[b..2 * b], input);
        self.prev_input.copy_from_slice(&self.time_buf[b..2 * b]);

        self.fdl_head = if self.fdl_head + 1 == self.num_partitions {
            0
        } else {
            self.fdl_head + 1
        };
        let head_off = self.fdl_head * self.bins;
        self.fft.rfft_forward(
            self.fft_size,
            self.time_buf,
            &mut self.fdl_re[head_off..head_off + self.bins],
            &mut self.fdl_im[head_off..head_off + self.bins],
            self.fft_scratch,
        )?;
        flush_tiny_in_place(&mut self.fdl_re[head_off..head_off + self.bins]);
        flush_tiny_in_place(&mut self.fdl_im[head_off..head_off + self.bins]);
        Ok(())
    }

    #[inline]
    fn cmac_and_ifft(&mut self, output: &mut [f32]) -> Result<(), ConvError> {
        let b = self.block_size;
        self.acc_re.fill(0.0);
        self.acc_im.fill(0.0);
        if self.backend.is_scalar() {
            cmac_fdl_scalar(
                self.acc_re,
                self.acc_im,
                self.fdl_re,
                self.fdl_im,
                self.ir_re,
                self.ir_im,
                self.num_partitions,
                self.bins,
                self.fdl_head,
            );
        } else {
            cmac_fdl_simd(
                self.backend.level(),
                self.acc_re,
                self.acc_im,
                self.fdl_re,
                self.fdl_im,
                self.ir_re,
                self.ir_im,
                self.num_partitions,
                self.bins,
                self.fdl_head,
            );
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
        copy_flush_tiny(output, &self.time_buf[b..2 * b]);
        Ok(())
    }

    /// Processes exactly `block_size` samples via 50% overlap-save FDL.
    pub fn process_block(&mut self, input: &[f32], output: &mut [f32]) -> Result<(), ConvError> {
        let b = self.block_size;
        if input.len() != b {
            return Err(ConvError::MismatchedBufferLength {
                expected: b,
                actual: input.len(),
            });
        }
        if output.len() != b {
            return Err(ConvError::MismatchedBufferLength {
                expected: b,
                actual: output.len(),
            });
        }
        self.push_input(input)?;
        self.cmac_and_ifft(output)
    }

    /// Processes `block_size` samples in place (`0 B` extra stack, zero heap).
    pub fn process_block_in_place(&mut self, buf: &mut [f32]) -> Result<(), ConvError> {
        let b = self.block_size;
        if buf.len() != b {
            return Err(ConvError::MismatchedBufferLength {
                expected: b,
                actual: buf.len(),
            });
        }
        self.push_input(buf)?;
        self.cmac_and_ifft(buf)
    }

    /// Resets only the spectral accumulator prior to time-distributed FDL steps.
    #[inline]
    pub fn reset_accumulator(&mut self) {
        self.acc_re.fill(0.0);
        self.acc_im.fill(0.0);
    }

    /// Accumulates past partitions `p in [start_p, end_p)` (`start_p >= 1`)
    /// using spectra already resident in the FDL ring buffer before the next
    /// input block arrives. Enables zero-latency work spreading in [`crate::HybridConvolver`].
    pub fn accumulate_past_partitions(&mut self, start_p: usize, end_p: usize) {
        let p_total = self.num_partitions;
        let lo = start_p.max(1);
        let hi = end_p.min(p_total);
        if lo >= hi || p_total <= 1 {
            return;
        }
        let back = (lo - 1) % p_total;
        let ring_start = (self.fdl_head + p_total - back) % p_total;

        if self.backend.is_scalar() {
            cmac_fdl_range_scalar(
                self.acc_re,
                self.acc_im,
                self.fdl_re,
                self.fdl_im,
                self.ir_re,
                self.ir_im,
                p_total,
                self.bins,
                ring_start,
                lo,
                hi,
            );
        } else {
            cmac_fdl_range_simd(
                self.backend.level(),
                self.acc_re,
                self.acc_im,
                self.fdl_re,
                self.fdl_im,
                self.ir_re,
                self.ir_im,
                p_total,
                self.bins,
                ring_start,
                lo,
                hi,
            );
        }
    }

    /// Completes a time-distributed FDL cycle once the new `block_size` input
    /// samples are ready: runs forward RFFT, accumulates partition `p = 0` onto
    /// the pre-accumulated past partitions, and runs inverse FFT into `output`.
    pub fn finish_distributed_block(
        &mut self,
        input: &[f32],
        output: &mut [f32],
    ) -> Result<(), ConvError> {
        let b = self.block_size;
        if input.len() != b {
            return Err(ConvError::MismatchedBufferLength {
                expected: b,
                actual: input.len(),
            });
        }
        if output.len() != b {
            return Err(ConvError::MismatchedBufferLength {
                expected: b,
                actual: output.len(),
            });
        }

        self.push_input(input)?;

        if self.backend.is_scalar() {
            cmac_fdl_range_scalar(
                self.acc_re,
                self.acc_im,
                self.fdl_re,
                self.fdl_im,
                self.ir_re,
                self.ir_im,
                self.num_partitions,
                self.bins,
                self.fdl_head,
                0,
                1,
            );
        } else {
            cmac_fdl_range_simd(
                self.backend.level(),
                self.acc_re,
                self.acc_im,
                self.fdl_re,
                self.fdl_im,
                self.ir_re,
                self.ir_im,
                self.num_partitions,
                self.bins,
                self.fdl_head,
                0,
                1,
            );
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
        copy_flush_tiny(output, &self.time_buf[b..2 * b]);

        Ok(())
    }
}
