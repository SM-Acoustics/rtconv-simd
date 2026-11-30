// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics) and contributors
// SPDX-License-Identifier: MPL-2.0

//! Convolution engines, organized first by **algorithm** and then by **numeric domain**.
//!
//! | Algorithm | What it is | Domains |
//! | :--- | :--- | :--- |
//! | [`direct`] | time-domain FIR, `O(N)` per sample, no transform | `f32`, Q1.15, Q1.31 (exact and approximate) |
//! | [`uniform`] | uniformly partitioned FFT convolution (overlap-save FDL); `uniform::mimo` is its `P x Q` form with shared transforms | `f32`, Q1.15, Q1.31 (`f32` only for MIMO) |
//! | [`hybrid`] | direct head plus uniform FFT tail | `f32`, Q1.31 (no Q1.15 by design) |
//! | [`nonuniform`] | multi-stage zero-latency partitioned convolution (NUPC), planned by [`crate::plan`] | `f32`, Q1.15, Q1.31 |
//!
//! Every engine takes plain coefficient slices (or an index closure) and a caller-owned
//! workspace, and never allocates, blocks, reads a clock, or knows what is calling it.

pub mod direct;
pub mod hybrid;
#[cfg(feature = "nonuniform")]
pub mod nonuniform;
pub mod uniform;

/// Convolution engine variant.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EngineKind {
    /// Time-domain direct FIR convolver.
    Direct,
    /// Uniformly partitioned FFT overlap-save FDL convolver.
    Uniform,
    /// Zero-latency hybrid direct head + FFT tail convolver.
    Hybrid,
    /// Zero-latency non-uniform partitioned convolver (NUPC).
    #[cfg(feature = "nonuniform")]
    NonUniform,
}

impl EngineKind {
    /// Former name of [`EngineKind::Uniform`].
    #[deprecated(since = "0.3.0", note = "renamed to `EngineKind::Uniform`")]
    #[allow(non_upper_case_globals)]
    pub const Partitioned: EngineKind = EngineKind::Uniform;
}

/// Runtime metadata describing the active engine configuration and backends.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Capabilities {
    /// Active engine architecture.
    pub engine: EngineKind,
    /// Selected SIMD backend label.
    pub simd_backend: &'static str,
    /// Whether vector SIMD instructions are actually executed for FIR/CMAC kernels
    /// (`false` when scalar override or `fearless_simd::Fallback` is active).
    pub simd_active: bool,
    /// Active FFT backend label (or `"none"` for `DirectConvolver`).
    pub fft_backend: &'static str,
    /// Whether the FFT/IFFT transform itself is SIMD-vectorized.
    pub fft_is_simd: bool,
    /// Processing or tail partition block size, if applicable.
    pub block_size: Option<usize>,
    /// FFT length in samples, if applicable.
    pub fft_size: Option<usize>,
    /// Maximum configured impulse response length.
    pub max_ir_len: usize,
    /// Active impulse response length.
    pub active_ir_len: usize,
    /// Algorithmic latency in samples.
    pub latency_samples: usize,
}
