// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! Backend selection, made once at setup: `scalar`, `rust-simd`, `native` or `auto`.

use rtconv_simd::ConvError;
use rtconv_simd::fft::{Backend as SimdBackend, FftEngine, FftSize, RtFft};

#[cfg(feature = "native-kernels")]
use crate::fft_backend::NativeFft;

/// What the caller asks for.
///
/// | Choice | Transform | Spectral multiply-accumulate |
/// | :--- | :--- | :--- |
/// | `Scalar` | `RtFft` on the scalar reference | scalar Rust (the reference oracle) |
/// | `RustSimd` | `RtFft` on the detected SIMD backend | `rtcore_dsp::simd` |
/// | `Native` | pffft ([`NativeFft`](crate::NativeFft)) | `rtcore_dsp::simd` |
/// | `Auto` | as `RustSimd` (see below) | as `RustSimd` |
///
/// ## The `Auto` rule
/// `Auto` resolves to `RustSimd`, **whether or not `native-kernels` is compiled in**. It never picks
/// `Native`, although pffft measured faster on the one x86-64 CPU benchmarked so far (all of
/// `docs/NATIVE_KERNELS.md`'s scenarios except the worst callback of a plan with a staged 16384-point
/// transform, a tie): one CPU is not enough to change a default, and a default that followed a Cargo
/// feature would change for every crate in a build as soon as any of them enabled it (numerics,
/// workspace sizes, C allocation at setup). Where the numbers hold on your target, ask for `Native`.
///
/// `Native` is explicit and never falls back silently: without the feature, [`select`] returns
/// [`ConvError::BackendUnavailable`].
///
/// This is the choice of kernels, unrelated to the `rtconv_simd::auto` module (which chooses the
/// engine and partition size, and does not take a custom backend).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum BackendChoice {
    /// Scalar Rust.
    Scalar,
    /// The Rust SIMD backend (`rtfft` and the `rtcore_dsp::simd` kernels).
    RustSimd,
    /// pffft transforms (feature `native-kernels`).
    Native,
    /// The rule above.
    #[default]
    Auto,
}

/// What a selection resolved to (never "auto").
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BackendKind {
    /// Scalar Rust.
    Scalar,
    /// `rtfft` and the `rtcore_dsp::simd` kernels.
    RustSimd,
    /// pffft transforms.
    Native,
}

/// One of the transform backends, chosen at run time, as a single `FftEngine` type so that an
/// engine can be declared once. Static `match` dispatch: no allocation, no trait object.
#[derive(Debug)]
pub enum AnyFft {
    /// `RtFft` on the scalar reference.
    Scalar(RtFft),
    /// `RtFft` on a SIMD backend.
    RustSimd(RtFft),
    /// pffft.
    #[cfg(feature = "native-kernels")]
    Native(NativeFft),
}

macro_rules! delegate {
    ($any:expr, $fft:ident => $call:expr) => {
        match $any {
            AnyFft::Scalar($fft) => $call,
            AnyFft::RustSimd($fft) => $call,
            #[cfg(feature = "native-kernels")]
            AnyFft::Native($fft) => $call,
        }
    };
}

impl AnyFft {
    /// Which backend this is.
    pub fn kind(&self) -> BackendKind {
        match self {
            Self::Scalar(_) => BackendKind::Scalar,
            Self::RustSimd(_) => BackendKind::RustSimd,
            #[cfg(feature = "native-kernels")]
            Self::Native(_) => BackendKind::Native,
        }
    }
}

// Every method is forwarded, including those with a default: falling back to a default would
// silently drop the staged transform of `RtFft`.
impl FftEngine for AnyFft {
    fn name(&self) -> &'static str {
        delegate!(self, fft => FftEngine::name(fft))
    }

    fn is_simd(&self) -> bool {
        delegate!(self, fft => FftEngine::is_simd(fft))
    }

    fn supports_size(&self, size: FftSize) -> bool {
        delegate!(self, fft => FftEngine::supports_size(fft, size))
    }

    fn scratch_len(&self, size: FftSize) -> usize {
        delegate!(self, fft => FftEngine::scratch_len(fft, size))
    }

    fn forward(
        &self,
        size: FftSize,
        time_in: &[f32],
        spec_re: &mut [f32],
        spec_im: &mut [f32],
        scratch: &mut [f32],
    ) -> Result<(), ConvError> {
        delegate!(self, fft => FftEngine::forward(fft, size, time_in, spec_re, spec_im, scratch))
    }

    fn inverse(
        &self,
        size: FftSize,
        spec_re: &[f32],
        spec_im: &[f32],
        time_out: &mut [f32],
        scratch: &mut [f32],
    ) -> Result<(), ConvError> {
        delegate!(self, fft => FftEngine::inverse(fft, size, spec_re, spec_im, time_out, scratch))
    }

    fn supports_staged(&self) -> bool {
        delegate!(self, fft => FftEngine::supports_staged(fft))
    }

    fn forward_steps(&self, size: FftSize) -> usize {
        delegate!(self, fft => FftEngine::forward_steps(fft, size))
    }

    fn inverse_steps(&self, size: FftSize) -> usize {
        delegate!(self, fft => FftEngine::inverse_steps(fft, size))
    }

    fn forward_step(
        &self,
        size: FftSize,
        step: usize,
        time_in: &[f32],
        spec_re: &mut [f32],
        spec_im: &mut [f32],
        scratch: &mut [f32],
    ) -> Result<(), ConvError> {
        delegate!(self, fft => FftEngine::forward_step(fft, size, step, time_in, spec_re, spec_im, scratch))
    }

    fn inverse_step(
        &self,
        size: FftSize,
        step: usize,
        spec_re: &mut [f32],
        spec_im: &mut [f32],
        time_out: &mut [f32],
        scratch: &mut [f32],
    ) -> Result<(), ConvError> {
        delegate!(self, fft => FftEngine::inverse_step(fft, size, step, spec_re, spec_im, time_out, scratch))
    }
}

/// What an engine's `prepare` takes: `backend.simd` and `backend.fft`.
#[derive(Debug)]
pub struct Backend {
    /// SIMD level of the spectral kernels (Rust in every choice).
    pub simd: SimdBackend,
    /// The transform.
    pub fft: AnyFft,
}

/// Builds the backend for `choice`. Setup-time only: it detects the CPU and, for `Native`,
/// allocates. Never call it from the audio callback.
///
/// Returns [`ConvError::BackendUnavailable`] when `Native` is asked for and cannot be provided
/// (feature off, or pffft could not allocate; use `NativeFft::new` to see which).
pub fn select(choice: BackendChoice) -> Result<Backend, ConvError> {
    match choice {
        BackendChoice::Scalar => Ok(Backend {
            simd: SimdBackend::scalar(),
            fft: AnyFft::Scalar(RtFft::scalar()),
        }),
        BackendChoice::RustSimd | BackendChoice::Auto => {
            let simd = SimdBackend::detect_or_baseline();
            Ok(Backend {
                simd,
                fft: AnyFft::RustSimd(RtFft::with_backend(simd.into())),
            })
        }
        BackendChoice::Native => native(),
    }
}

#[cfg(feature = "native-kernels")]
fn native() -> Result<Backend, ConvError> {
    let fft = NativeFft::new().map_err(|_| ConvError::BackendUnavailable)?;
    Ok(Backend {
        simd: SimdBackend::detect_or_baseline(),
        fft: AnyFft::Native(fft),
    })
}

#[cfg(not(feature = "native-kernels"))]
fn native() -> Result<Backend, ConvError> {
    Err(ConvError::BackendUnavailable)
}
