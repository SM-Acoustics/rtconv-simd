// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! Thin `#![no_std]`, zero-allocation adapter exposing the external [`rtfft::SimdFft`] engine
//! under `rtconv_simd`'s [`FftBackend`] contract (`N = 64 ..= 16384`).
//!
//! All Stockham radix-4/8 butterfly passes, staged DIT execution, and `f64`-derived IEEE 754 RNE
//! twiddle ROMs live in the standalone `rtfft` crate (`SM-Acoustics/rtfft-rs`), allowing
//! convolution and FFT kernels to evolve independently without duplicating code.

use crate::dsp::backend::SimdBackend;
use crate::dsp::fft::{FftBackend, FftSize};
use crate::error::ConvError;
use rtfft::FftBackend as _;

#[inline(always)]
const fn to_rtfft_size(size: FftSize) -> rtfft::FftSize {
    match size {
        FftSize::N64 => rtfft::FftSize::N64,
        FftSize::N128 => rtfft::FftSize::N128,
        FftSize::N256 => rtfft::FftSize::N256,
        FftSize::N512 => rtfft::FftSize::N512,
        FftSize::N1024 => rtfft::FftSize::N1024,
        FftSize::N2048 => rtfft::FftSize::N2048,
        FftSize::N4096 => rtfft::FftSize::N4096,
        FftSize::N8192 => rtfft::FftSize::N8192,
        FftSize::N16384 => rtfft::FftSize::N16384,
    }
}

#[inline(always)]
const fn to_rtfft_backend(backend: SimdBackend) -> rtfft::SimdBackend {
    if backend.is_scalar() {
        rtfft::SimdBackend::scalar()
    } else {
        rtfft::SimdBackend::from_level(backend.level())
    }
}

#[inline(always)]
const fn map_fft_error(err: rtfft::FftError) -> ConvError {
    match err {
        rtfft::FftError::UnsupportedFftSize { fft_size } => {
            ConvError::UnsupportedFftSize { fft_size }
        }
        rtfft::FftError::BackendUnavailable => ConvError::BackendUnavailable,
        rtfft::FftError::MismatchedBufferLength { expected, actual } => {
            ConvError::MismatchedBufferLength { expected, actual }
        }
        rtfft::FftError::WorkspaceTooSmall { required, provided } => {
            ConvError::WorkspaceTooSmall { required, provided }
        }
        rtfft::FftError::InvalidStateTransition => ConvError::InvalidStateTransition,
    }
}

/// Allocation-free, `#![no_std]` SIMD FFT backend supporting `N = 64 ..= 16384`, backed by the
/// external `rtfft` crate.
#[derive(Clone, Copy, Debug)]
pub struct SimdFft {
    backend: SimdBackend,
    inner: rtfft::SimdFft,
}

impl SimdFft {
    /// Creates a new `SimdFft` bound to a pre-validated [`SimdBackend`].
    #[inline]
    pub const fn new(backend: SimdBackend) -> Self {
        Self {
            backend,
            inner: rtfft::SimdFft::new(to_rtfft_backend(backend)),
        }
    }

    /// Returns the configured [`SimdBackend`].
    #[inline]
    pub const fn simd_backend(&self) -> SimdBackend {
        self.backend
    }

    /// Exact read-only twiddle table size in bytes (`163,616 B` by default: `65,504 B` `W^1` +
    /// `98,112 B` packed `TW_R4_PKT`; `16,388 B` single quarter-wave ROM under `compact-fft-rom`;
    /// `0 B` bit-reversal ROM).
    #[inline]
    pub const fn rom_table_bytes() -> usize {
        rtfft::SimdFft::rom_table_bytes()
    }
}

impl FftBackend for SimdFft {
    #[inline]
    fn name(&self) -> &'static str {
        self.inner.name()
    }

    #[inline]
    fn is_simd_accelerated(&self) -> bool {
        self.inner.is_simd_accelerated()
    }

    #[inline]
    fn supports_size(&self, size: FftSize) -> bool {
        self.inner.supports_size(to_rtfft_size(size))
    }

    #[inline]
    fn scratch_len_f32(&self, size: FftSize) -> usize {
        self.inner.scratch_len_f32(to_rtfft_size(size))
    }

    #[inline]
    fn rfft_forward(
        &self,
        size: FftSize,
        time_in: &[f32],
        spec_re: &mut [f32],
        spec_im: &mut [f32],
        scratch: &mut [f32],
    ) -> Result<(), ConvError> {
        self.inner
            .rfft_forward(to_rtfft_size(size), time_in, spec_re, spec_im, scratch)
            .map_err(map_fft_error)
    }

    #[inline]
    fn rfft_inverse(
        &self,
        size: FftSize,
        spec_re: &[f32],
        spec_im: &[f32],
        time_out: &mut [f32],
        scratch: &mut [f32],
    ) -> Result<(), ConvError> {
        self.inner
            .rfft_inverse(to_rtfft_size(size), spec_re, spec_im, time_out, scratch)
            .map_err(map_fft_error)
    }

    #[inline]
    fn supports_staged_fft(&self) -> bool {
        self.inner.supports_staged_fft()
    }

    #[inline]
    fn staged_forward_steps(&self, size: FftSize) -> usize {
        self.inner.staged_forward_steps(to_rtfft_size(size))
    }

    #[inline]
    fn staged_inverse_steps(&self, size: FftSize) -> usize {
        self.inner.staged_inverse_steps(to_rtfft_size(size))
    }

    #[inline]
    fn rfft_forward_step(
        &self,
        size: FftSize,
        step: usize,
        time_in: &[f32],
        spec_re: &mut [f32],
        spec_im: &mut [f32],
        scratch: &mut [f32],
    ) -> Result<(), ConvError> {
        self.inner
            .rfft_forward_step(
                to_rtfft_size(size),
                step,
                time_in,
                spec_re,
                spec_im,
                scratch,
            )
            .map_err(map_fft_error)
    }

    #[inline]
    fn rfft_inverse_step(
        &self,
        size: FftSize,
        step: usize,
        spec_re: &mut [f32],
        spec_im: &mut [f32],
        time_out: &mut [f32],
        scratch: &mut [f32],
    ) -> Result<(), ConvError> {
        self.inner
            .rfft_inverse_step(
                to_rtfft_size(size),
                step,
                spec_re,
                spec_im,
                time_out,
                scratch,
            )
            .map_err(map_fft_error)
    }
}
