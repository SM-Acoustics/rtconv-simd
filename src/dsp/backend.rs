// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! SIMD backend selection (`fearless_simd::Level`), made once at preparation time.

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
use crate::error::ConvError;
use fearless_simd::Level;

/// Pre-validated SIMD backend selection passed during `prepare()`.
///
/// Selection happens strictly at initialization time — never inside the audio callback.
#[derive(Clone, Copy, Debug)]
pub struct Backend {
    level: Level,
    scalar_override: bool,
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
        Self::detect_or_baseline()
    }

    /// Forces the pure scalar reference kernel (no SIMD dispatch).
    #[inline]
    pub const fn scalar() -> Self {
        Self {
            level: Level::fallback(),
            scalar_override: true,
        }
    }

    /// Uses the compile-time target baseline (`Level::baseline()`), always available in `no_std`.
    #[inline]
    pub const fn baseline() -> Self {
        Self {
            level: Level::baseline(),
            scalar_override: false,
        }
    }

    /// Uses a caller-supplied `fearless_simd::Level` (e.g. detected externally on `no_std`).
    #[inline]
    pub const fn from_level(level: Level) -> Self {
        Self {
            level,
            scalar_override: false,
        }
    }

    /// Performs one-time runtime CPU feature detection via `fearless_simd::Level::new()`.
    ///
    /// Available when the `std` feature is enabled (or on `wasm32`). Call once at setup,
    /// never inside the real-time audio callback.
    #[cfg(any(feature = "std", target_arch = "wasm32"))]
    #[inline]
    pub fn detect() -> Self {
        Self {
            level: Level::new(),
            scalar_override: false,
        }
    }

    /// Attempts runtime detection, falling back to [`Self::baseline()`] on `no_std` targets.
    #[inline]
    pub fn detect_or_baseline() -> Self {
        match Level::try_detect() {
            Some(level) => Self {
                level,
                scalar_override: false,
            },
            None => Self::baseline(),
        }
    }

    /// Selects SSE2 explicitly on x86/x86-64 if available in the detected `Level`.
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    #[inline]
    pub fn try_sse2() -> Result<Self, ConvError> {
        let lvl = Self::detect_or_baseline().level;
        match lvl.as_sse2() {
            Some(tok) => Ok(Self::from_level(Level::Sse2(tok))),
            None => Err(ConvError::BackendUnavailable),
        }
    }

    /// Selects SSE4.2 (x86-64-v2) explicitly if supported by the current host.
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    #[inline]
    pub fn try_sse4_2() -> Result<Self, ConvError> {
        let lvl = Self::detect_or_baseline().level;
        match lvl.as_sse4_2() {
            Some(tok) => Ok(Self::from_level(Level::Sse4_2(tok))),
            None => Err(ConvError::BackendUnavailable),
        }
    }

    /// Selects AVX2 + FMA (x86-64-v3) explicitly if supported by the current host.
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    #[inline]
    pub fn try_avx2() -> Result<Self, ConvError> {
        let lvl = Self::detect_or_baseline().level;
        match lvl.as_avx2() {
            Some(tok) => Ok(Self::from_level(Level::Avx2(tok))),
            None => Err(ConvError::BackendUnavailable),
        }
    }

    /// Selects AVX-512 (Ice Lake+) explicitly if supported by the current host.
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    #[inline]
    pub fn try_avx512() -> Result<Self, ConvError> {
        let lvl = Self::detect_or_baseline().level;
        match lvl.as_avx512() {
            Some(tok) => Ok(Self::from_level(Level::Avx512(tok))),
            None => Err(ConvError::BackendUnavailable),
        }
    }

    /// Returns `true` if this backend executes the pure scalar reference path.
    #[inline]
    pub const fn is_scalar(&self) -> bool {
        self.scalar_override
    }

    /// Returns `true` if vector SIMD instructions are actually active
    /// (neither explicit scalar override nor `fearless_simd::Fallback`).
    #[inline]
    pub fn is_simd(&self) -> bool {
        !self.scalar_override && !self.level.is_fallback()
    }

    /// Alias for [`Self::is_simd`].
    #[inline]
    pub fn is_simd_active(&self) -> bool {
        self.is_simd()
    }

    /// Returns the underlying `fearless_simd::Level`.
    #[inline]
    pub const fn level(&self) -> Level {
        self.level
    }

    /// Human-readable backend name.
    #[inline]
    pub fn name(&self) -> &'static str {
        if self.scalar_override {
            return "scalar-reference";
        }
        if self.level.is_fallback() {
            return "fearless_simd::Fallback";
        }
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        {
            if self.level.as_avx512().is_some() {
                return "fearless_simd::Avx512";
            }
            if self.level.as_avx2().is_some() {
                return "fearless_simd::Avx2+FMA";
            }
            if self.level.as_sse4_2().is_some() {
                return "fearless_simd::Sse4_2";
            }
            if self.level.as_sse2().is_some() {
                return "fearless_simd::Sse2";
            }
        }
        #[cfg(target_arch = "aarch64")]
        {
            if self.level.as_neon().is_some() {
                return "fearless_simd::Neon";
            }
        }
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        {
            if self.level.as_wasm_simd128().is_some() {
                return "fearless_simd::WasmSimd128";
            }
        }
        "fearless_simd::Fallback"
    }
}
