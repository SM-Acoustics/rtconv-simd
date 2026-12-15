// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! `rtconv_simd`: zero-latency, allocation-free, `#![no_std]` FIR convolution with SIMD
//! kernels written against the vendor-neutral `rtcore_dsp::simd` port and real FFTs from `rtfft`, Q1.31 and Q1.15 block-floating-point stacks for FPU-less MCUs,
//! FIR artifact decoding, and a zero-configuration automatic layer.
//!
//! ## Core Guarantees
//! - `#![no_std]` and `#![forbid(unsafe_code)]`; `alloc` is never used (the `std` feature only
//!   enables runtime CPU detection in `rtcore_dsp::Backend::auto()`).
//! - All working buffers are caller-supplied slices sized with checked arithmetic (or `const fn`
//!   for `auto`); `prepare`, `process_*`, and `reset` never allocate.
//! - Phase-agnostic: any finite causal FIR is applied verbatim (order, gain, phase, delay).
//!   The exception is magnitudes below [`dsp::simd_kernels::DENORMAL_GUARD`] (`2^-63`, ≈ −379 dBFS):
//!   `f32` engines flush them to zero, an application-level substitution outside the arithmetic
//!   (which stays IEEE 754 conforming), to stay out of subnormal arithmetic, which is up to two
//!   orders of magnitude slower on x86 without FTZ/DAZ and about 10 % slower on the ESP32-P4 FPU.
//!
//! ## Entry points
//! - `Convolver` / `StereoConvolver` (feature `auto`, default): load a WAV / raw / text FIR
//!   ([`Fir`]) into a `Workspace` and let the crate pick the numeric domain (`f32` with an FPU,
//!   Q1.31 / BFP-32 without), engine, and partition size.
//! - [`DirectConvolver`]: time-domain FIR (sample, block, and zero-alloc in-place API).
//! - [`UniformConvolver`]: uniform frequency-domain delay line with 50 % overlap-save.
//!   [`FilterBank`] + `process_block_crossfade` exchange its filter without a glitch.
//! - [`MimoConvolver`]: `P` inputs x `Q` outputs of FIR paths with shared transforms (one forward
//!   FFT per input, one inverse per output): crossovers, binaural, true stereo.
//! - [`HybridConvolver`]: zero-latency direct head + partitioned FFT tail ([`TailMode::Spread`] /
//!   [`TailMode::Burst`]).
//! - `NonUniformConvolver` / `nonuniform` (feature `nonuniform`): multi-stage zero-latency NUPC.
//! - `q31` (feature `q31`, or automatic on FPU-less `auto` builds): 32-bit-mantissa Q1.31 /
//!   BFP-32 real FFT (`N64..=N2048`) and Q1.31 convolution engines (`Q31DirectConvolver`,
//!   `Q31UniformConvolver`, `Q31HybridConvolver`, `Q31NonUniformConvolver`) for 24/32-bit audio
//!   without an FPU, with zero dependency on Q1.15.
//! - `q15` (opt-in legacy features `q15`, `q15-fft`, `q15-nonuniform`): manual Q1.15 / BFP
//!   engines (never selected by `auto`).

#![no_std]
#![forbid(unsafe_code)]
#![warn(missing_docs)]

#[cfg(test)]
extern crate std;

/// README code blocks compiled and run as doctests so the documentation cannot drift.
#[cfg(all(doctest, feature = "auto"))]
#[doc = include_str!("../README.md")]
pub struct ReadmeDoctests;

#[cfg(feature = "auto")]
pub mod auto;
pub mod dsp;
pub mod engine;
pub mod error;
pub mod formats;
#[cfg(feature = "nonuniform")]
pub mod plan;

/// The FFT port of the engines ([`FftEngine`](fft::FftEngine)), its default adapter
/// ([`RtFft`](fft::RtFft), from `rtfft`), and the SIMD [`Backend`](fft::Backend) chosen once at
/// setup (from `rtcore_dsp`).
pub mod fft {
    pub use crate::dsp::Backend;
    pub use crate::dsp::fft::{FftEngine, FftSize, RtFft, size_for_block};
}

/// Q1.31 / BFP-32 fixed-point engines and transforms (feature `q31`, `auto-q31`, or FPU-less
/// targets).
#[cfg(rtconv_q31)]
pub mod q31 {
    pub use crate::engine::direct::q31::{
        Q31DirectCapabilities, Q31DirectConfig, Q31DirectConvolver, Q31DirectMemoryReq, Q31Symmetry,
    };
    pub use crate::engine::direct::q31_approx::{
        Q31ApproxDirectCapabilities, Q31ApproxDirectConfig, Q31ApproxDirectConvolver,
    };
    pub use crate::engine::hybrid::q31::{
        Q31HybridCapabilities, Q31HybridConfig, Q31HybridConvolver, Q31HybridMemoryReq,
    };
    pub use crate::engine::nonuniform::q31::{
        Q31NonUniformCapabilities, Q31NonUniformConvolver, Q31NonUniformMemoryReq,
    };
    pub use crate::engine::uniform::q31::{
        Q31UniformCapabilities, Q31UniformConfig, Q31UniformConvolver, Q31UniformMemoryReq,
    };

    /// Q1.31 / BFP-32 real FFT kernels and fixed-point conversion helpers.
    #[cfg(rtconv_fft_q31)]
    pub mod fft {
        pub use crate::dsp::fixed::fft_q31::*;
    }
}

/// Opt-in legacy Q1.15 / BFP-16 fixed-point engines and transforms (never used by [`auto`]).
#[cfg(feature = "q15")]
pub mod q15 {
    pub use crate::engine::direct::q15::{
        Q15DirectCapabilities, Q15DirectConfig, Q15DirectConvolver, Q15DirectMemoryReq,
    };
    #[cfg(feature = "q15-nonuniform")]
    pub use crate::engine::nonuniform::q15::{
        Q15NonUniformCapabilities, Q15NonUniformConvolver, Q15NonUniformMemoryReq,
    };
    #[cfg(feature = "q15-fft")]
    pub use crate::engine::uniform::q15::{
        Q15UniformCapabilities, Q15UniformConfig, Q15UniformConvolver, Q15UniformMemoryReq,
    };

    /// Q1.15 / BFP-16 real FFT kernels.
    #[cfg(feature = "q15-fft")]
    pub mod fft {
        pub use crate::dsp::fixed::fft_q15::*;
    }
}

/// Zero-latency Non-Uniform Partitioned Convolution (NUPC) engine, plans, budgets, and Viterbi
/// optimizer (feature `nonuniform`).
#[cfg(feature = "nonuniform")]
pub mod nonuniform {
    pub use crate::engine::nonuniform::NonUniformConvolver;
    pub use crate::plan::*;
}

// ------------------------------------------------------------------------------------------
// Clean top-level API exports
// ------------------------------------------------------------------------------------------

#[cfg(feature = "auto")]
pub use auto::{
    Convolver, ConvolverInfo, Domain, Hints, Objective, SelectedEngine, StereoConvolver, Workspace,
    stereo_workspace_len, stereo_workspace_len_with, workspace_len, workspace_len_with,
};
pub use engine::direct::f32::{DirectConfig, DirectConvolver};
pub use engine::hybrid::f32::{HybridConfig, HybridConvolver, TailMode};
#[cfg(feature = "nonuniform")]
pub use engine::nonuniform::NonUniformConvolver;
pub use engine::uniform::f32::{FilterBank, UniformConfig, UniformConvolver};
pub use engine::uniform::mimo::{MimoConfig, MimoConvolver};
pub use engine::{Capabilities, EngineKind};
pub use error::ConvError;
pub use formats::artifact::{Container, Fir, FirError, RawFloatPolicy, SampleEncoding};
