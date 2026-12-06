// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! Allocation-free, `no_std` FFT backend abstraction ([`FftEngine`]) and
//! portable scalar fallback [`MicroFft`] powered by `microfft 0.6.0`.
//!
//! Spectra are represented in split-complex (SoA) non-redundant format:
//! - `spec_re` and `spec_im` each have length `N / 2 + 1` (`FftSize::bins()`).
//! - Bin `0` is DC (`spec_im[0] == 0.0`).
//! - Bin `N / 2` is Nyquist (`spec_im[N / 2] == 0.0`).
//! - Bins `1..N/2` are the positive-frequency complex bins.
//!
//! Because `spec_im[0] == 0.0` and `spec_im[N/2] == 0.0`, every bin `0..=N/2`
//! obeys the standard complex multiply-accumulate rule without special cases,
//! enabling contiguous unit-stride SIMD CMAC over `0..N/2` plus 1 scalar Nyquist bin.

mod microfft;

use crate::error::ConvError;

pub use microfft::MicroFft;

/// Supported power-of-two real FFT sizes for the core `no_std` engine (`N = 64 ..= 16384`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum FftSize {
    /// 64-point real FFT (33 complex bins, block size 32 in 50% overlap-save).
    N64 = 64,
    /// 128-point real FFT (65 complex bins, block size 64 in 50% overlap-save).
    N128 = 128,
    /// 256-point real FFT (129 complex bins, block size 128 in 50% overlap-save).
    N256 = 256,
    /// 512-point real FFT (257 complex bins, block size 256 in 50% overlap-save).
    N512 = 512,
    /// 1024-point real FFT (513 complex bins, block size 512 in 50% overlap-save).
    N1024 = 1024,
    /// 2048-point real FFT (1025 complex bins, block size 1024 in 50% overlap-save).
    N2048 = 2048,
    /// 4096-point real FFT (2049 complex bins, block size 2048 in 50% overlap-save).
    N4096 = 4096,
    /// 8192-point real FFT (4097 complex bins, block size 4096 in 50% overlap-save).
    N8192 = 8192,
    /// 16384-point real FFT (8193 complex bins, block size 8192 in 50% overlap-save).
    N16384 = 16384,
}

impl FftSize {
    /// All supported FFT sizes in ascending order (`N64` through `N16384`).
    pub const ALL: [Self; 9] = [
        Self::N64,
        Self::N128,
        Self::N256,
        Self::N512,
        Self::N1024,
        Self::N2048,
        Self::N4096,
        Self::N8192,
        Self::N16384,
    ];

    /// Converts a raw FFT length into [`FftSize`].
    #[inline]
    pub const fn from_len(len: usize) -> Result<Self, ConvError> {
        match len {
            64 => Ok(Self::N64),
            128 => Ok(Self::N128),
            256 => Ok(Self::N256),
            512 => Ok(Self::N512),
            1024 => Ok(Self::N1024),
            2048 => Ok(Self::N2048),
            4096 => Ok(Self::N4096),
            8192 => Ok(Self::N8192),
            16384 => Ok(Self::N16384),
            _ => Err(ConvError::UnsupportedFftSize { fft_size: len }),
        }
    }

    /// Converts an overlap-save block size (`B = N / 2`) into [`FftSize`].
    #[inline]
    pub const fn from_block_size(block_size: usize) -> Result<Self, ConvError> {
        match block_size {
            32 => Ok(Self::N64),
            64 => Ok(Self::N128),
            128 => Ok(Self::N256),
            256 => Ok(Self::N512),
            512 => Ok(Self::N1024),
            1024 => Ok(Self::N2048),
            2048 => Ok(Self::N4096),
            4096 => Ok(Self::N8192),
            8192 => Ok(Self::N16384),
            _ => Err(ConvError::InvalidBlockSize { block_size }),
        }
    }

    /// Full FFT length `N` in real time-domain samples.
    #[inline]
    pub const fn len(self) -> usize {
        self as usize
    }

    /// Base-2 logarithm of `N` (`6..=14`).
    #[inline]
    pub const fn log2(self) -> u32 {
        (self as usize).trailing_zeros()
    }

    /// Always `false` since all supported FFT sizes are strictly positive.
    #[inline]
    pub const fn is_empty(self) -> bool {
        false
    }

    /// Half FFT length `N / 2` (equals the 50% overlap-save block size `B`).
    #[inline]
    pub const fn half_len(self) -> usize {
        self.len() / 2
    }

    /// Number of non-redundant complex frequency bins (`N / 2 + 1`: DC, `1..N/2`, Nyquist).
    #[inline]
    pub const fn bins(self) -> usize {
        self.half_len() + 1
    }

    /// Alias for [`Self::bins`].
    #[inline]
    pub const fn spectrum_bins(self) -> usize {
        self.bins()
    }

    /// Minimum `f32` scratch length (`N`) required by native engines.
    #[inline]
    pub const fn scratch_len(self) -> usize {
        self.len()
    }
}

/// Core `no_std`, allocation-free FFT engine contract.
///
/// Designed so embedded and desktop targets use [`crate::dsp::simd_fft::RtFft`] or
/// [`MicroFft`] with zero `std`/`alloc`, while external crates
/// (such as `rtconv-kernels-native`) can plug in custom FFT backends without altering the core
/// convolver algorithms.
pub trait FftEngine {
    /// Human-readable backend name.
    fn name(&self) -> &'static str;

    /// Whether the FFT/IFFT transform itself uses SIMD instructions.
    ///
    /// Note: Even when this returns `false` (e.g., `microfft`), spectral CMAC
    /// in [`crate::UniformConvolver`] still uses `fearless_simd`.
    fn is_simd_accelerated(&self) -> bool;

    /// Returns `true` if `size` is supported by this engine.
    fn supports_size(&self, size: FftSize) -> bool;

    /// Required `f32` scratch buffer length for `size`.
    fn scratch_len_f32(&self, size: FftSize) -> usize;

    /// Computes forward real-to-complex FFT (`time_in[0..N]` -> `spec_re[0..N/2+1]`, `spec_im[0..N/2+1]`).
    fn rfft_forward(
        &self,
        size: FftSize,
        time_in: &[f32],
        spec_re: &mut [f32],
        spec_im: &mut [f32],
        scratch: &mut [f32],
    ) -> Result<(), ConvError>;

    /// Computes normalized inverse complex-to-real FFT (`spec_re[0..N/2+1]`, `spec_im[0..N/2+1]` -> `time_out[0..N]`).
    ///
    /// Output must be normalized by `1 / N` so `rfft_inverse(rfft_forward(x)) ≈ x`.
    fn rfft_inverse(
        &self,
        size: FftSize,
        spec_re: &[f32],
        spec_im: &[f32],
        time_out: &mut [f32],
        scratch: &mut [f32],
    ) -> Result<(), ConvError>;

    /// Returns `true` if this engine supports zero-extra-RAM, in-place time-distributed
    /// transform subdivision via [`Self::rfft_forward_step`] and [`Self::rfft_inverse_step`].
    #[inline]
    fn supports_staged_fft(&self) -> bool {
        false
    }

    /// Number of bounded-cost forward RFFT steps for `size` (`1` for monolithic backends).
    #[inline]
    fn staged_forward_steps(&self, _size: FftSize) -> usize {
        1
    }

    /// Number of bounded-cost inverse C2R IFFT steps for `size` (`1` for monolithic backends).
    #[inline]
    fn staged_inverse_steps(&self, _size: FftSize) -> usize {
        1
    }

    /// Executes one bounded-cost forward RFFT step (`step` in `0..self.staged_forward_steps(size)`).
    ///
    /// - `time_in` (`len == N`) is read on `step == 0` (unused on subsequent steps for staged engines).
    /// - `spec_re` and `spec_im` (`len >= N / 2 + 1`) carry the in-place transform state across
    ///   steps and hold the completed split-complex spectrum after the final step.
    /// - Engines with `supports_staged_fft() == false` fall back to [`Self::rfft_forward`] on `step == 0`.
    fn rfft_forward_step(
        &self,
        size: FftSize,
        step: usize,
        time_in: &[f32],
        spec_re: &mut [f32],
        spec_im: &mut [f32],
        scratch: &mut [f32],
    ) -> Result<(), ConvError> {
        if step == 0 {
            self.rfft_forward(size, time_in, spec_re, spec_im, scratch)
        } else {
            Err(ConvError::InvalidStateTransition)
        }
    }

    /// Executes one bounded-cost normalized inverse C2R IFFT step
    /// (`step` in `0..self.staged_inverse_steps(size)`).
    ///
    /// - `spec_re` and `spec_im` (`len >= N / 2 + 1`) hold the input spectrum on `step == 0`
    ///   and are transformed in-place across steps.
    /// - `time_out` (`len == N`) is written on the final step
    ///   (`step + 1 == self.staged_inverse_steps(size)`).
    /// - Engines with `supports_staged_fft() == false` fall back to [`Self::rfft_inverse`] on `step == 0`.
    fn rfft_inverse_step(
        &self,
        size: FftSize,
        step: usize,
        spec_re: &mut [f32],
        spec_im: &mut [f32],
        time_out: &mut [f32],
        scratch: &mut [f32],
    ) -> Result<(), ConvError> {
        if step == 0 {
            self.rfft_inverse(size, spec_re, spec_im, time_out, scratch)
        } else {
            Err(ConvError::InvalidStateTransition)
        }
    }
}
