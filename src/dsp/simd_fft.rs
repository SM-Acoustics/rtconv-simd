// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! Thin `#![no_std]`, zero-allocation adapter exposing the external [`rtfft::RtFft`] engine
//! under `rtconv_simd`'s [`FftEngine`] contract (`N = 64 ..= 16384`).
//!
//! All Stockham radix-4/8 butterfly passes, staged DIT execution, and `f64`-derived IEEE 754 RNE
//! twiddle ROMs live in the standalone `rtfft` crate (`SM-Acoustics/rtfft-rs`), allowing
//! convolution and FFT kernels to evolve independently without duplicating code.

use crate::dsp::backend::Backend;
use crate::dsp::fft::{FftEngine, FftSize};
use crate::error::ConvError;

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
const fn to_rtfft_backend(backend: Backend) -> rtfft::Backend {
    if backend.is_scalar() {
        rtfft::Backend::scalar()
    } else {
        rtfft::Backend::from_level(backend.level())
    }
}

#[inline(always)]
const fn map_fft_error(err: rtfft::FftError) -> ConvError {
    match err {
        rtfft::FftError::UnsupportedSize { size } => {
            ConvError::UnsupportedFftSize { fft_size: size }
        }
        rtfft::FftError::BackendUnavailable => ConvError::BackendUnavailable,
        rtfft::FftError::BufferLenMismatch { expected, actual } => {
            ConvError::MismatchedBufferLength { expected, actual }
        }
        rtfft::FftError::ScratchTooSmall { required, provided } => {
            ConvError::WorkspaceTooSmall { required, provided }
        }
        rtfft::FftError::InvalidStep => ConvError::InvalidStateTransition,
    }
}

/// Allocation-free, `#![no_std]` SIMD FFT engine supporting `N = 64 ..= 16384`, backed by the
/// external `rtfft` crate.
#[derive(Clone, Copy, Debug)]
pub struct RtFft {
    backend: Backend,
    inner: rtfft::RtFft,
}

impl Default for RtFft {
    #[inline]
    fn default() -> Self {
        Self::auto()
    }
}

impl RtFft {
    /// Creates an [`RtFft`] instance using the fastest runtime-available SIMD backend
    /// (`std` probe or compile-time baseline in `no_std`).
    #[inline]
    pub fn auto() -> Self {
        Self::new(Backend::auto())
    }

    /// Creates a new `RtFft` bound to a pre-validated [`Backend`].
    #[inline]
    pub const fn new(backend: Backend) -> Self {
        Self {
            backend,
            inner: rtfft::RtFft::with_backend(to_rtfft_backend(backend)),
        }
    }

    /// Creates a scalar reference [`RtFft`] instance.
    #[inline]
    pub const fn scalar() -> Self {
        Self::new(Backend::scalar())
    }

    /// Creates an [`RtFft`] bound to the compile-time target baseline.
    #[inline]
    pub const fn baseline() -> Self {
        Self::new(Backend::baseline())
    }

    /// Binds a specific [`FftSize`] into a fixed-size [`RtFftPlan`].
    #[inline]
    pub const fn plan(&self, size: FftSize) -> RtFftPlan {
        RtFftPlan {
            size,
            backend: self.backend,
            inner: self.inner.plan(to_rtfft_size(size)),
        }
    }

    /// Returns the configured [`Backend`].
    #[inline]
    pub const fn backend(&self) -> Backend {
        self.backend
    }

    /// Exact read-only twiddle table size in bytes (`163,616 B` by default: `65,504 B` `W^1` +
    /// `98,112 B` packed `TW_R4_PKT`; `16,388 B` single quarter-wave ROM under `compact-fft-rom`;
    /// `0 B` bit-reversal ROM).
    #[inline]
    pub const fn rom_table_bytes() -> usize {
        rtfft::RtFft::rom_bytes()
    }
}

impl FftEngine for RtFft {
    #[inline]
    fn name(&self) -> &'static str {
        self.inner.name()
    }

    #[inline]
    fn is_simd_accelerated(&self) -> bool {
        self.inner.is_simd()
    }

    #[inline]
    fn supports_size(&self, size: FftSize) -> bool {
        self.inner.supports_size(to_rtfft_size(size))
    }

    #[inline]
    fn scratch_len_f32(&self, size: FftSize) -> usize {
        self.inner.scratch_len(to_rtfft_size(size))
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
            .forward(to_rtfft_size(size), time_in, spec_re, spec_im, scratch)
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
            .inverse(to_rtfft_size(size), spec_re, spec_im, time_out, scratch)
            .map_err(map_fft_error)
    }

    #[inline]
    fn supports_staged_fft(&self) -> bool {
        self.inner.supports_staged()
    }

    #[inline]
    fn staged_forward_steps(&self, size: FftSize) -> usize {
        self.inner.forward_steps(to_rtfft_size(size))
    }

    #[inline]
    fn staged_inverse_steps(&self, size: FftSize) -> usize {
        self.inner.inverse_steps(to_rtfft_size(size))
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
            .forward_step(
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
            .inverse_step(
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

/// Fixed-size real FFT plan bound to a specific [`FftSize`] and [`Backend`].
#[derive(Clone, Copy, Debug)]
pub struct RtFftPlan {
    size: FftSize,
    backend: Backend,
    inner: rtfft::RtFftPlan,
}

impl RtFftPlan {
    /// Creates a plan using the default runtime/baseline backend.
    #[inline]
    pub fn new(size: FftSize) -> Self {
        Self::with_backend(size, Backend::auto())
    }

    /// Creates a plan bound to `backend`.
    #[inline]
    pub const fn with_backend(size: FftSize, backend: Backend) -> Self {
        Self {
            size,
            backend,
            inner: rtfft::RtFftPlan::with_backend(to_rtfft_size(size), to_rtfft_backend(backend)),
        }
    }

    /// Bound [`FftSize`].
    #[inline]
    pub const fn size(&self) -> FftSize {
        self.size
    }

    /// Bound [`Backend`].
    #[inline]
    pub const fn backend(&self) -> Backend {
        self.backend
    }

    /// Required scratch length in `f32` elements.
    #[inline]
    pub const fn scratch_len(&self) -> usize {
        self.inner.scratch_len()
    }

    /// Number of complex bins (`N / 2 + 1`).
    #[inline]
    pub const fn bins(&self) -> usize {
        self.size.bins()
    }

    /// Forward real-to-complex FFT.
    #[inline]
    pub fn forward(
        &self,
        time_in: &[f32],
        spec_re: &mut [f32],
        spec_im: &mut [f32],
        scratch: &mut [f32],
    ) -> Result<(), ConvError> {
        self.inner
            .forward(time_in, spec_re, spec_im, scratch)
            .map_err(map_fft_error)
    }

    /// Normalized inverse complex-to-real FFT.
    #[inline]
    pub fn inverse(
        &self,
        spec_re: &[f32],
        spec_im: &[f32],
        time_out: &mut [f32],
        scratch: &mut [f32],
    ) -> Result<(), ConvError> {
        self.inner
            .inverse(spec_re, spec_im, time_out, scratch)
            .map_err(map_fft_error)
    }
}
