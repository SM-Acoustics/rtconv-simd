// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics) and contributors
// SPDX-License-Identifier: MPL-2.0

//! Glitch-free filter exchange for [`UniformConvolver`] by frequency-domain crossfade
//! (issue #17; Wefers 2015, §4.4.2, "variant 3").
//!
//! ## Method
//! A new filter is prepared **off the audio callback** into a [`FilterBank`] (Class B: it runs
//! FFTs, uses its own scratch and needs no access to the engine). In the callback,
//! [`UniformConvolver::process_block_crossfade`] processes one block with *both* filters on the
//! same input history, crossfades the two outputs over exactly that block, and then adopts the new
//! filter by swapping two slice references (O(1), no copy, no allocation). From the next block on
//! the engine runs the new filter and `process_block` is the unchanged static path.
//!
//! The overlap-save output of a block is the second half of an `N = 2B`-point inverse FFT, with
//! the first half discarded. Take `y0` (old filter) and `y1` (new filter) as the two `N`-point
//! frames and the envelope `g(n) = ½ + ½·cos(2πn/N)`, which is `N`-periodic and rises from 0 at
//! `n = B` to 1 at `n = 2B`, that is `sin²(π·j/2B)` over the valid samples `n = B + j`. The fade
//! `z = (1 − g)·y0 + g·y1 = ½(y0 + y1) + ½·cos(2πn/N)·(y1 − y0)` has a 3-tap spectrum, so with
//! `S = ½(Y0 + Y1)` and `D = Y1 − Y0`:
//!
//! ```text
//! Z[k] = S[k] + ¼ (D[k-1] + D[k+1])        D[-1] = conj D[1],  D[N/2+1] = conj D[N/2-1]
//! ```
//!
//! and **one** inverse FFT yields the crossfaded block. The envelopes satisfy
//! `f_out + f_in = 1` (constant amplitude). With identical filters `D = 0` exactly and
//! `S = ½(Y + Y) = Y` exactly, so the output is bit-identical to static filtering.
//!
//! ## Cost and limits
//! The exchanged block pays a second multiply-accumulate pass over the `P` partitions (the new
//! filter's) plus an `O(N)` spectral pass; the FFT and IFFT counts are those of a static block.
//! That makes the exchanged block the worst callback: budget for it, not for the static one.
//!
//! The fade is fixed by the method: shape `sin²`, length one block. The new filter may be shorter
//! than the active one (it is zero-padded to the engine's partition count) but not longer: the
//! FDL ring keeps `num_partitions` blocks of input history. To exchange to a longer filter,
//! prepare the engine with a filter zero-padded to the longest length you will need.

use super::{UniformConfig, UniformConvolver};
use crate::dsp::fft::{FftBackend, FftSize};
use crate::dsp::simd_kernels::{
    cmac_fdl_scalar, cmac_fdl_simd, copy_flush_tiny, flush_tiny_in_place,
};
use crate::error::ConvError;

/// A prepared replacement filter for [`UniformConvolver::process_block_crossfade`], together with
/// the scratch its preparation and the exchanged block need. Built from the same
/// [`UniformConfig`] as the engine; all memory is the caller's.
///
/// Typical use: a Class B thread owns the bank, calls [`prepare`](FilterBank::prepare) when the
/// filter changes, and hands the bank to the audio callback (the hand-off, for example a
/// single-slot lock-free mailbox, is the application's). After the exchanged block the bank holds
/// the previous filter and is no longer [`ready`](FilterBank::is_ready).
pub struct FilterBank<'a> {
    block_size: usize,
    fft_size: FftSize,
    bins: usize,
    max_partitions: usize,
    ir_len: usize,
    ready: bool,
    ir_re: &'a mut [f32],
    ir_im: &'a mut [f32],
    // Spectrum of the new filter's output during the exchanged block.
    acc_re: &'a mut [f32],
    acc_im: &'a mut [f32],
    // Time-domain frame and FFT scratch of `prepare`.
    time_buf: &'a mut [f32],
    fft_scratch: &'a mut [f32],
}

impl<'a> FilterBank<'a> {
    /// `f32` elements of caller workspace a bank for `config` needs.
    pub fn workspace_len<F: FftBackend>(
        config: UniformConfig,
        fft: &F,
    ) -> Result<usize, ConvError> {
        let req = UniformConvolver::<F>::memory_requirements(config, fft)?;
        let n = req.fft_size.len();
        req.ir_spectra_f32
            .checked_add(2 * req.spectrum_bins)
            .and_then(|v| v.checked_add(n))
            .and_then(|v| v.checked_add(fft.scratch_len_f32(req.fft_size)))
            .ok_or(ConvError::ArithmeticOverflow)
    }

    /// Creates an empty bank (not ready) in `workspace`; `config` must be the engine's.
    pub fn new<F: FftBackend>(
        config: UniformConfig,
        workspace: &'a mut [f32],
        fft: &F,
    ) -> Result<Self, ConvError> {
        let required = Self::workspace_len(config, fft)?;
        if workspace.len() < required {
            return Err(ConvError::WorkspaceTooSmall {
                required,
                provided: workspace.len(),
            });
        }
        let req = UniformConvolver::<F>::memory_requirements(config, fft)?;
        let (b, n, bins) = (req.block_size, req.fft_size.len(), req.spectrum_bins);
        let plane = req.max_partitions * bins;
        let (ir_re, rest) = workspace.split_at_mut(plane);
        let (ir_im, rest) = rest.split_at_mut(plane);
        let (acc_re, rest) = rest.split_at_mut(bins);
        let (acc_im, rest) = rest.split_at_mut(bins);
        let (time_buf, rest) = rest.split_at_mut(n);
        let (fft_scratch, _) = rest.split_at_mut(fft.scratch_len_f32(req.fft_size));
        for s in [&mut *ir_re, ir_im, acc_re, acc_im, time_buf, fft_scratch] {
            s.fill(0.0);
        }
        Ok(Self {
            block_size: b,
            fft_size: req.fft_size,
            bins,
            max_partitions: req.max_partitions,
            ir_len: 0,
            ready: false,
            ir_re,
            ir_im,
            acc_re,
            acc_im,
            time_buf,
            fft_scratch,
        })
    }

    /// Transforms `ir` into the bank (Class B: runs FFTs, never allocates). On error the bank is
    /// left not ready. `fft` may be a separate instance from the engine's, so this can run on
    /// another thread.
    pub fn prepare<F: FftBackend>(&mut self, ir: &[f32], fft: &F) -> Result<(), ConvError> {
        self.ready = false;
        let b = self.block_size;
        if ir.is_empty() {
            return Err(ConvError::EmptyIr);
        }
        let cap = self.max_partitions * b;
        if ir.len() > cap {
            return Err(ConvError::IrTooLong {
                ir_len: ir.len(),
                max_ir_len: cap,
            });
        }
        if let Some(index) = ir.iter().position(|c| !c.is_finite()) {
            return Err(ConvError::NonFiniteCoefficient { index });
        }
        self.ir_re.fill(0.0);
        self.ir_im.fill(0.0);
        for p in 0..ir.len().div_ceil(b) {
            let start = p * b;
            let end = (start + b).min(ir.len());
            self.time_buf.fill(0.0);
            copy_flush_tiny(&mut self.time_buf[..end - start], &ir[start..end]);
            let off = p * self.bins;
            fft.rfft_forward(
                self.fft_size,
                self.time_buf,
                &mut self.ir_re[off..off + self.bins],
                &mut self.ir_im[off..off + self.bins],
                self.fft_scratch,
            )?;
            flush_tiny_in_place(&mut self.ir_re[off..off + self.bins]);
            flush_tiny_in_place(&mut self.ir_im[off..off + self.bins]);
        }
        self.ir_len = ir.len();
        self.ready = true;
        Ok(())
    }

    /// `true` once [`prepare`](Self::prepare) succeeded and the filter was not yet exchanged.
    #[inline]
    pub const fn is_ready(&self) -> bool {
        self.ready
    }

    /// Length in taps of the filter the bank holds (the previous one after an exchange).
    #[inline]
    pub const fn ir_len(&self) -> usize {
        self.ir_len
    }
}

/// `z = S + ¼ (D[k-1] + D[k+1])` in place into `y0`, with `S = ½ (y0 + y1)` and `D = y1 - y0`
/// (half spectra of `bins = N/2 + 1` bins; the conjugate-symmetric extension supplies the
/// out-of-range neighbours at DC and Nyquist).
fn crossfade_spectra(y0_re: &mut [f32], y0_im: &mut [f32], y1_re: &[f32], y1_im: &[f32]) {
    let bins = y0_re.len();
    debug_assert!(bins >= 3 && y0_im.len() == bins && y1_re.len() == bins && y1_im.len() == bins);
    let d = |re: &[f32], im: &[f32], k: usize| (y1_re[k] - re[k], y1_im[k] - im[k]);
    let (d0r, d0i) = d(y0_re, y0_im, 0);
    let (d1r, d1i) = d(y0_re, y0_im, 1);
    // `prev` = D[k-1], `cur` = D[k]; D[-1] = conj D[1].
    let (mut prev, mut cur) = ((d1r, -d1i), (d0r, d0i));
    for k in 0..bins {
        // D[k+1]; beyond Nyquist it is conj D[N/2-1], which is `prev` at k = N/2.
        let next = if k + 1 < bins {
            d(y0_re, y0_im, k + 1)
        } else {
            (prev.0, -prev.1)
        };
        let s_re = 0.5 * (y0_re[k] + y1_re[k]);
        let s_im = 0.5 * (y0_im[k] + y1_im[k]);
        y0_re[k] = s_re + 0.25 * (prev.0 + next.0);
        y0_im[k] = s_im + 0.25 * (prev.1 + next.1);
        prev = cur;
        cur = next;
    }
}

impl<'a, F: FftBackend> UniformConvolver<'a, F> {
    /// Processes one block while exchanging the filter for the one in `next`.
    ///
    /// The output is `(1 − g)·y0 + g·y1` with `y0` the old filter's and `y1` the new filter's
    /// output for this block and `g(j) = sin²(π·j / 2B)` for the block's sample `j` (constant
    /// amplitude, `f_out + f_in = 1`); the input history is shared, so from the next block on
    /// the output is exactly that of the new filter. Afterwards `next` holds the previous filter
    /// and is no longer ready. No allocation; the filter adoption is a swap of references.
    ///
    /// Errors leave the engine and the bank untouched: [`ConvError::MismatchedBufferLength`],
    /// [`ConvError::EmptyIr`] (bank not ready), [`ConvError::FilterBankMismatch`] (bank built for
    /// another configuration) and [`ConvError::IrTooLong`] (the new filter needs more partitions
    /// than this engine keeps).
    pub fn process_block_crossfade(
        &mut self,
        input: &[f32],
        output: &mut [f32],
        next: &mut FilterBank<'a>,
    ) -> Result<(), ConvError> {
        let b = self.block_size;
        for len in [input.len(), output.len()] {
            if len != b {
                return Err(ConvError::MismatchedBufferLength {
                    expected: b,
                    actual: len,
                });
            }
        }
        if !next.ready {
            return Err(ConvError::EmptyIr);
        }
        if next.block_size != b
            || next.fft_size.len() != self.fft_size.len()
            || next.ir_re.len() != self.ir_re.len()
        {
            return Err(ConvError::FilterBankMismatch);
        }
        if next.ir_len.div_ceil(b) > self.num_partitions {
            return Err(ConvError::IrTooLong {
                ir_len: next.ir_len,
                max_ir_len: self.num_partitions * b,
            });
        }

        self.push_input(input)?;

        // y0 (active filter) into `acc`, y1 (new filter) into the bank's accumulator.
        self.acc_re.fill(0.0);
        self.acc_im.fill(0.0);
        next.acc_re.fill(0.0);
        next.acc_im.fill(0.0);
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
            cmac_fdl_scalar(
                next.acc_re,
                next.acc_im,
                self.fdl_re,
                self.fdl_im,
                next.ir_re,
                next.ir_im,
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
            cmac_fdl_simd(
                self.backend.level(),
                next.acc_re,
                next.acc_im,
                self.fdl_re,
                self.fdl_im,
                next.ir_re,
                next.ir_im,
                self.num_partitions,
                self.bins,
                self.fdl_head,
            );
        }
        flush_tiny_in_place(self.acc_re);
        flush_tiny_in_place(self.acc_im);
        flush_tiny_in_place(next.acc_re);
        flush_tiny_in_place(next.acc_im);

        crossfade_spectra(self.acc_re, self.acc_im, next.acc_re, next.acc_im);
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

        // Adopt the new filter; the bank keeps the old one.
        core::mem::swap(&mut self.ir_re, &mut next.ir_re);
        core::mem::swap(&mut self.ir_im, &mut next.ir_im);
        core::mem::swap(&mut self.active_ir_len, &mut next.ir_len);
        next.ready = false;
        Ok(())
    }
}
