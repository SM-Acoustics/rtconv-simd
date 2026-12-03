// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! `rtconv_simd`: zero-latency, allocation-free, `#![no_std]` FIR convolution with
//! `fearless_simd` acceleration, Q1.31 and Q1.15 block-floating-point stacks for FPU-less MCUs, FIR
//! artifact decoding, and a zero-configuration automatic layer.
//!
//! ## Core Guarantees
//! - `#![no_std]` and `#![forbid(unsafe_code)]`; `alloc` is never used (the `std` feature only
//!   enables runtime CPU detection via `fearless_simd::Level::new()`).
//! - All working buffers are caller-supplied slices sized with checked arithmetic (or `const fn`
//!   for [`auto`]); `prepare`, `process_*`, and `reset` never allocate.
//! - Phase-agnostic: any finite causal FIR is applied verbatim (order, gain, phase, delay).
//!   The exception is magnitudes below [`simd_kernels::DENORMAL_GUARD`] (`2^-63`, ≈ −379 dBFS):
//!   `f32` engines flush them to zero, an application-level substitution outside the arithmetic
//!   (which stays IEEE 754 conforming), to stay out of subnormal arithmetic, which is up to two
//!   orders of magnitude slower on x86 without FTZ/DAZ and about 10 % slower on the ESP32-P4 FPU.
//!
//! ## Entry points
//! - [`auto::AutoConvolver`] / [`auto::AutoStereoConvolver`] (feature `auto`, default): load a
//!   WAV / raw / text FIR artifact ([`artifact::FirArtifact`]) and let the crate choose the
//!   numeric domain (`f32` with an FPU, Q1.31 / BFP-32 without), engine, and partition size.
//! - [`DirectConvolver`]: time-domain FIR (sample and block API).
//! - [`UniformConvolver`]: uniform frequency-domain delay line with 50 % overlap-save.
//!   [`FilterBank`] + `process_block_crossfade` exchange its filter without a glitch (issue #17).
//! - [`MimoConvolver`]: `P` inputs x `Q` outputs of FIR paths with shared transforms (one forward
//!   FFT per input, one inverse per output): crossovers, binaural, true stereo.
//! - [`HybridConvolver`]: zero-latency direct head + partitioned FFT tail (BURST / SPREAD).
//! - `NonUniformConvolver` (feature `nonuniform`): multi-stage zero-latency NUPC.
//! - `dsp::fixed::fft_q31` (feature `fixed-fft-q31`) and `FixedQ31*` engines (feature
//!   `fixed-q31`, or automatic on FPU-less `auto` builds): 32-bit-mantissa Q1.31 / BFP-32 real
//!   FFT (`N64..=N2048`) and Q1.31 convolution engines (`FixedQ31DirectConvolver`,
//!   `FixedQ31UniformConvolver`, `FixedQ31HybridConvolver`, `FixedQ31NonUniformConvolver`) for
//!   24/32-bit audio without an FPU, with zero dependency on Q1.15.
//! - `FixedQ15*` / `dsp::fixed::fft_q15` (opt-in legacy features `fixed-q15`, `fixed-fft`,
//!   `fixed-nonuniform`): manual Q1.15 / BFP engines (never selected by `auto`). There is no
//!   Q1.15 hybrid: 16 bits are too few for a head-plus-tail sum.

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

mod legacy;
pub use legacy::*;

#[cfg(feature = "auto")]
pub use auto::{
    AutoConvolver, AutoEngine, AutoInfo, AutoStereoConvolver, AutoWorkspace, HAS_HARDWARE_FPU,
    NativeElem, NumericDomain,
};
pub use dsp::backend::SimdBackend;
pub use dsp::fft::{FftBackend, FftSize, MicroFftBackend};
pub use dsp::simd_fft::SimdFixedFftBackend;
pub use engine::direct::f32::{DirectConfig, DirectConvolver, DirectMemoryRequirements};
#[cfg(feature = "fixed-q15")]
pub use engine::direct::q15::{
    FixedQ15DirectCapabilities, FixedQ15DirectConfig, FixedQ15DirectConvolver,
    FixedQ15DirectMemoryRequirements,
};
#[cfg(rtconv_q31)]
pub use engine::direct::q31::{
    FixedQ31DirectCapabilities, FixedQ31DirectConfig, FixedQ31DirectConvolver,
    FixedQ31DirectMemoryRequirements, FixedQ31Symmetry,
};
#[cfg(rtconv_q31)]
pub use engine::direct::q31_approx::{
    FixedQ31ApproxDirectCapabilities, FixedQ31ApproxDirectConfig, FixedQ31ApproxDirectConvolver,
};
pub use engine::hybrid::f32::{HybridConfig, HybridConvolver, HybridMemoryRequirements};
#[cfg(rtconv_q31)]
pub use engine::hybrid::q31::{
    FixedQ31HybridCapabilities, FixedQ31HybridConfig, FixedQ31HybridConvolver,
    FixedQ31HybridMemoryRequirements,
};
#[cfg(feature = "nonuniform")]
pub use engine::nonuniform::NonUniformConvolver;
#[cfg(feature = "fixed-nonuniform")]
pub use engine::nonuniform::q15::{
    FixedQ15NonUniformCapabilities, FixedQ15NonUniformConvolver,
    FixedQ15NonUniformMemoryRequirements,
};
#[cfg(rtconv_q31)]
pub use engine::nonuniform::q31::{
    FixedQ31NonUniformCapabilities, FixedQ31NonUniformConvolver,
    FixedQ31NonUniformMemoryRequirements,
};
pub use engine::uniform::f32::{
    FilterBank, UniformConfig, UniformConvolver, UniformMemoryRequirements,
};
pub use engine::uniform::mimo::{MimoConfig, MimoConvolver, MimoMemoryRequirements};
#[cfg(feature = "fixed-fft")]
pub use engine::uniform::q15::{
    FixedQ15UniformCapabilities, FixedQ15UniformConfig, FixedQ15UniformConvolver,
    FixedQ15UniformMemoryRequirements,
};
#[cfg(rtconv_q31)]
pub use engine::uniform::q31::{
    FixedQ31UniformCapabilities, FixedQ31UniformConfig, FixedQ31UniformConvolver,
    FixedQ31UniformMemoryRequirements,
};
pub use engine::{Capabilities, EngineKind};
pub use error::ConvError;
pub use fearless_simd::Level;
pub use formats::artifact::{
    ArtifactError, Container, FirArtifact, RawFloatPolicy, SampleEncoding,
};
#[cfg(feature = "nonuniform")]
pub use plan::{
    BlockModePartition, BlockModePolicy, BlockModeSegment, BudgetVerdict, ClearancePolicy,
    CostModel, MAX_NONUNIFORM_STAGES, MAX_OPTIMIZER_FDL_STAGES, NonUniformBudget,
    NonUniformCapabilities, NonUniformConfig, NonUniformMemoryRequirements, NonUniformPlan,
    NonUniformStageConfig, NonUniformStageKind, NonUniformStagePlan, OPTIMIZER_BLOCK_SIZES,
    OptimizationReport, OptimizerScratchCell, block_mode_scratch_len, optimize_block_mode,
    optimizer_scratch_len, preset_esp32_c6_q15, preset_esp32_p4_f32, stage_work_item_ops,
};
