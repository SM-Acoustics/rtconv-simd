// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! The real FFT port of the convolution engines ([`FftEngine`]) and its default adapter,
//! [`rtfft::RtFft`].
//!
//! The engines own this contract; FFT crates plug in by implementing it. `rtfft` is the default
//! (`no_std`, no `alloc`, `N = 64 ..= 16384`, staged execution); the native and ESP-DSP backends
//! in `crates/` implement the same trait.
//!
//! Spectra are split-complex (SoA) and non-redundant:
//! - `spec_re` and `spec_im` each have length `N / 2 + 1` ([`FftSize::bins`]).
//! - Bin `0` is DC (`spec_im[0] == 0.0`).
//! - Bin `N / 2` is Nyquist (`spec_im[N / 2] == 0.0`).
//! - Bins `1..N/2` are the positive-frequency complex bins.
//!
//! Because `spec_im[0] == 0.0` and `spec_im[N/2] == 0.0`, every bin `0..=N/2` obeys the
//! standard complex multiply-accumulate rule without special cases, enabling contiguous
//! unit-stride SIMD CMAC over `0..N/2` plus 1 scalar Nyquist bin.

use crate::error::ConvError;

pub use rtfft::{FftSize, RtFft};

/// FFT size for a 50 % overlap-save partition of `block_size` samples (`N = 2 * block_size`,
/// `block_size` in `32..=8192`).
#[inline]
pub const fn size_for_block(block_size: usize) -> Result<FftSize, ConvError> {
    let Some(n) = block_size.checked_mul(2) else {
        return Err(ConvError::InvalidBlockSize { block_size });
    };
    match FftSize::from_len(n) {
        Ok(size) => Ok(size),
        Err(_) => Err(ConvError::InvalidBlockSize { block_size }),
    }
}

/// Real FFT contract of the convolution engines: `no_std`, allocation-free, caller-owned
/// scratch.
///
/// The names follow `rtfft`. A backend implements [`Self::forward`] and [`Self::inverse`]; the
/// staged methods default to one monolithic step.
pub trait FftEngine {
    /// Human-readable backend name.
    fn name(&self) -> &'static str;

    /// Whether the transform itself uses SIMD instructions (spectral CMAC in the engines is
    /// vectorized either way).
    fn is_simd(&self) -> bool;

    /// Returns `true` if `size` is supported by this engine.
    fn supports_size(&self, size: FftSize) -> bool;

    /// Required `f32` scratch length for `size`.
    fn scratch_len(&self, size: FftSize) -> usize;

    /// Forward real-to-complex FFT (`time_in[0..N]` -> `spec_re[0..N/2+1]`, `spec_im[0..N/2+1]`),
    /// unnormalized.
    fn forward(
        &self,
        size: FftSize,
        time_in: &[f32],
        spec_re: &mut [f32],
        spec_im: &mut [f32],
        scratch: &mut [f32],
    ) -> Result<(), ConvError>;

    /// Inverse complex-to-real FFT (`spec_re[0..N/2+1]`, `spec_im[0..N/2+1]` ->
    /// `time_out[0..N]`), normalized by `1 / N` so `inverse(forward(x)) ≈ x`.
    fn inverse(
        &self,
        size: FftSize,
        spec_re: &[f32],
        spec_im: &[f32],
        time_out: &mut [f32],
        scratch: &mut [f32],
    ) -> Result<(), ConvError>;

    /// Returns `true` if this engine splits a transform into bounded-cost, in-place steps via
    /// [`Self::forward_step`] and [`Self::inverse_step`].
    #[inline]
    fn supports_staged(&self) -> bool {
        false
    }

    /// Number of forward steps for `size` (`1` for monolithic engines).
    #[inline]
    fn forward_steps(&self, _size: FftSize) -> usize {
        1
    }

    /// Number of inverse steps for `size` (`1` for monolithic engines).
    #[inline]
    fn inverse_steps(&self, _size: FftSize) -> usize {
        1
    }

    /// Executes forward step `step` of `0..self.forward_steps(size)`.
    ///
    /// - `time_in` (`len == N`) is read on `step == 0`.
    /// - `spec_re` and `spec_im` (`len >= N / 2 + 1`) carry the transform state across steps
    ///   and hold the spectrum after the last one; callers leave them untouched between steps.
    /// - Monolithic engines run [`Self::forward`] on `step == 0`.
    fn forward_step(
        &self,
        size: FftSize,
        step: usize,
        time_in: &[f32],
        spec_re: &mut [f32],
        spec_im: &mut [f32],
        scratch: &mut [f32],
    ) -> Result<(), ConvError> {
        if step == 0 {
            self.forward(size, time_in, spec_re, spec_im, scratch)
        } else {
            Err(ConvError::InvalidStateTransition)
        }
    }

    /// Executes normalized inverse step `step` of `0..self.inverse_steps(size)`.
    ///
    /// - `spec_re` and `spec_im` (`len >= N / 2 + 1`) hold the spectrum on `step == 0` and are
    ///   transformed in place across steps.
    /// - `time_out` (`len == N`) is written on the last step.
    /// - Monolithic engines run [`Self::inverse`] on `step == 0`.
    fn inverse_step(
        &self,
        size: FftSize,
        step: usize,
        spec_re: &mut [f32],
        spec_im: &mut [f32],
        time_out: &mut [f32],
        scratch: &mut [f32],
    ) -> Result<(), ConvError> {
        if step == 0 {
            self.inverse(size, spec_re, spec_im, time_out, scratch)
        } else {
            Err(ConvError::InvalidStateTransition)
        }
    }
}

/// `rtfft` is the default adapter: its own inherent methods, with errors mapped into
/// [`ConvError`].
impl FftEngine for RtFft {
    #[inline]
    fn name(&self) -> &'static str {
        RtFft::name(self)
    }

    #[inline]
    fn is_simd(&self) -> bool {
        RtFft::is_simd(self)
    }

    #[inline]
    fn supports_size(&self, size: FftSize) -> bool {
        RtFft::supports_size(self, size)
    }

    #[inline]
    fn scratch_len(&self, size: FftSize) -> usize {
        RtFft::scratch_len(self, size)
    }

    #[inline]
    fn forward(
        &self,
        size: FftSize,
        time_in: &[f32],
        spec_re: &mut [f32],
        spec_im: &mut [f32],
        scratch: &mut [f32],
    ) -> Result<(), ConvError> {
        Ok(RtFft::forward(
            self, size, time_in, spec_re, spec_im, scratch,
        )?)
    }

    #[inline]
    fn inverse(
        &self,
        size: FftSize,
        spec_re: &[f32],
        spec_im: &[f32],
        time_out: &mut [f32],
        scratch: &mut [f32],
    ) -> Result<(), ConvError> {
        Ok(RtFft::inverse(
            self, size, spec_re, spec_im, time_out, scratch,
        )?)
    }

    #[inline]
    fn supports_staged(&self) -> bool {
        RtFft::supports_staged(self)
    }

    #[inline]
    fn forward_steps(&self, size: FftSize) -> usize {
        RtFft::forward_steps(self, size)
    }

    #[inline]
    fn inverse_steps(&self, size: FftSize) -> usize {
        RtFft::inverse_steps(self, size)
    }

    #[inline]
    fn forward_step(
        &self,
        size: FftSize,
        step: usize,
        time_in: &[f32],
        spec_re: &mut [f32],
        spec_im: &mut [f32],
        scratch: &mut [f32],
    ) -> Result<(), ConvError> {
        Ok(RtFft::forward_step(
            self, size, step, time_in, spec_re, spec_im, scratch,
        )?)
    }

    #[inline]
    fn inverse_step(
        &self,
        size: FftSize,
        step: usize,
        spec_re: &mut [f32],
        spec_im: &mut [f32],
        time_out: &mut [f32],
        scratch: &mut [f32],
    ) -> Result<(), ConvError> {
        Ok(RtFft::inverse_step(
            self, size, step, spec_re, spec_im, time_out, scratch,
        )?)
    }
}
