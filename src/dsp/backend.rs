// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! SIMD backend selection (`fearless_simd::Level`) wrapping [`rtcore_dsp::Backend`].

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
use crate::error::ConvError;
use fearless_simd::Level;
use rtcore_dsp::Backend as CoreBackend;

/// Pre-validated SIMD backend selection passed during `prepare()`.
///
/// Selection happens strictly at initialization time — never inside the audio callback.
#[derive(Clone, Copy, Debug)]
pub struct Backend {
    core: CoreBackend,
}

impl Default for Backend {
    #[inline]
    fn default() -> Self {
        Self::auto()
    }
}

impl Backend {
    /// Selects the fastest available SIMD backend (runtime probe on `std`, baseline on `no_std`).
    #[inline]
    pub fn auto() -> Self {
        Self {
            core: CoreBackend::auto(),
        }
    }

    /// Forces the pure scalar reference kernel (no SIMD dispatch).
    #[inline]
    pub const fn scalar() -> Self {
        Self {
            core: CoreBackend::scalar(),
        }
    }

    /// Uses the compile-time target baseline (`Level::baseline()`), always available in `no_std`.
    #[inline]
    pub const fn baseline() -> Self {
        Self {
            core: CoreBackend::baseline(),
        }
    }

    /// Uses a caller-supplied `fearless_simd::Level`.
    #[inline]
    pub const fn from_level(level: Level) -> Self {
        Self {
            core: CoreBackend::from_level(level),
        }
    }

    /// Wraps an existing [`rtcore_dsp::Backend`].
    #[inline]
    pub const fn from_core(core: CoreBackend) -> Self {
        Self { core }
    }

    /// Returns the underlying [`rtcore_dsp::Backend`].
    #[inline]
    pub const fn as_core(&self) -> CoreBackend {
        self.core
    }

    /// Performs one-time runtime CPU feature detection via `fearless_simd::Level::new()`.
    #[cfg(any(feature = "std", target_arch = "wasm32"))]
    #[inline]
    pub fn detect() -> Self {
        Self {
            core: CoreBackend::detect(),
        }
    }

    /// Attempts runtime detection, falling back to [`Self::baseline()`] on `no_std` targets.
    #[inline]
    pub fn detect_or_baseline() -> Self {
        Self {
            core: CoreBackend::detect_or_baseline(),
        }
    }

    /// Selects SSE2 explicitly on x86/x86-64 if available.
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    #[inline]
    pub fn try_sse2() -> Result<Self, ConvError> {
        CoreBackend::try_sse2()
            .map(Self::from_core)
            .map_err(|_| ConvError::BackendUnavailable)
    }

    /// Selects SSE4.2 (x86-64-v2) explicitly if supported by the current host.
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    #[inline]
    pub fn try_sse4_2() -> Result<Self, ConvError> {
        CoreBackend::try_sse4_2()
            .map(Self::from_core)
            .map_err(|_| ConvError::BackendUnavailable)
    }

    /// Selects AVX2 + FMA (x86-64-v3) explicitly if supported by the current host.
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    #[inline]
    pub fn try_avx2() -> Result<Self, ConvError> {
        CoreBackend::try_avx2()
            .map(Self::from_core)
            .map_err(|_| ConvError::BackendUnavailable)
    }

    /// Selects AVX-512 (Ice Lake+) explicitly if supported by the current host.
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    #[inline]
    pub fn try_avx512() -> Result<Self, ConvError> {
        CoreBackend::try_avx512()
            .map(Self::from_core)
            .map_err(|_| ConvError::BackendUnavailable)
    }

    /// Returns `true` if this backend executes the pure scalar reference path.
    #[inline]
    pub const fn is_scalar(&self) -> bool {
        self.core.is_scalar()
    }

    /// Returns `true` if vector SIMD instructions are active.
    #[inline]
    pub fn is_simd(&self) -> bool {
        self.core.is_simd()
    }

    /// Alias for [`Self::is_simd`].
    #[inline]
    pub fn is_simd_active(&self) -> bool {
        self.core.is_simd_active()
    }

    /// Returns the underlying `fearless_simd::Level`.
    #[inline]
    pub const fn level(&self) -> Level {
        self.core.level()
    }

    /// Human-readable backend name.
    #[inline]
    pub fn name(&self) -> &'static str {
        self.core.name()
    }
}
