// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! Zero-configuration convolution: load a FIR artifact, get the right engine.
//!
//! [`AutoConvolver`] picks, at `prepare` time and without any user tuning:
//!
//! 1. **Numeric domain** from the workspace element type. [`NativeElem`] resolves at compile
//!    time to `f32` on targets with a hardware FPU (x86/x86-64, AArch64, WASM, ARM `eabihf`,
//!    RISC-V with the `F` extension such as ESP32-P4 `riscv32imafc`) and to `i32` (Q1.31 with
//!    32-bit-mantissa block-floating-point FFTs) on FPU-less targets (RISC-V without `F` such
//!    as ESP32-C6 `riscv32imac`, soft-float ARM such as Cortex-M0/M3, AVR, MSP430); see
//!    [`HAS_HARDWARE_FPU`]. The `native-q15` feature selects the compact Q1.15 profile instead
//!    (`i16`, about half the workspace bytes, 16-bit dynamic range: for extremely limited
//!    targets, not for professional audio). Passing an explicit `&mut [f32]`, `&mut [i32]` or
//!    `&mut [i16]` workspace overrides the choice where that domain is compiled.
//! 2. **Engine and partition size** from the IR length and the environment, with an engine-level
//!    cost model per target ([`SelectionProfile`], built on the kernel tables of
//!    [`CostModel`](crate::plan::CostModel), Wefers 2015 / García 2002). Each candidate gets a predicted **mean** cost
//!    and a predicted **worst callback**; the objective ([`AutoObjective`]) is by default the
//!    worst callback, the quantity a real-time deadline depends on. Inputs: the filter length,
//!    the numeric domain, the compilation target (its profile), and, optionally,
//!    [`AutoHints`] (callback length, objective, stream sample rate). The constants of each
//!    profile were fitted to measurements and carry a [`Provenance`]; nothing here is a claim
//!    about a CPU that was not measured.
//!    - `f32`: chooses among [`DirectConvolver`](crate::DirectConvolver), zero-latency
//!      [`HybridConvolver`](crate::HybridConvolver) with tail spreading (`B ∈ {32..=8192}`), and
//!      cost-optimized
//!      [`NonUniformConvolver`](crate::engine::nonuniform::NonUniformConvolver) (Viterbi DP under
//!      [`ClearancePolicy::Strategy2`], running zero-alloc in the caller workspace). On the
//!      measured host the hybrid wins up to tens of thousands of taps in the worst callback; the
//!      non-uniform engine wins the mean earlier but concentrates its transforms.
//!    - `Q1.15`: direct FIR up to [`Q15_DIRECT_MAX_TAPS`] taps, otherwise cost-optimized
//!      [`FixedQ15NonUniformConvolver`] (`B <= 1024 / N2048`) planned with
//!      [`CostModel::esp32_c6_q15_estimate`](crate::plan::CostModel::esp32_c6_q15_estimate) inside the caller workspace. The planner runs on
//!      an exact integer image of that model, so it needs no floating point.
//! 3. **Gain headroom** for Q1.15: filters whose peak tap exceeds `1.0` are scaled by `2^-s`
//!    on load and the output is scaled back by `2^s` with saturation (telemetry in
//!    [`AutoConvolver::saturation_count`]).
//!
//! ## Q1.31 domain (native without an FPU; feature `fixed-q31` or `native-q31` elsewhere)
//! An `i32` workspace (`NativeElem = i32` on FPU-less targets and under `native-q31`) selects
//! the Q1.31 engines for 24/32-bit audio, chosen by the cost model of the target (measured on the
//! ESP32-C6, `hardware/esp32c6-embassy/measurements/`): `FixedQ31DirectConvolver` for short
//! filters (about 230 taps; FIR Type I folding for symmetric linear-phase filters, except on
//! `riscv32` where it is slower), `FixedQ31HybridConvolver` for medium ones (its block equals
//! the callback length: a longer block would run its whole tail step in one callback), and
//! `FixedQ31NonUniformConvolver` planned by the integer planner beyond (about 4,400 taps at
//! 64-sample callbacks, earlier for 32). The opt-in
//! feature `approx-q31-direct` makes the direct path run the approximate, **not bit-exact**
//! `FixedQ31ApproxDirectConvolver` for the filters it accepts (odd length, exactly
//! even-symmetric, sum of magnitudes below about 4.0); [`AutoConvolver::info`] then reports
//! [`AutoEngine::FixedQ31ApproxDirect`]. Every other filter, and every build without the
//! feature, keeps the exact engines. Same zero
//! latency, gain headroom and single-workspace model; [`AutoConvolver::process_i32`] is the
//! native I/O. A Q1.31 workspace needs about twice the bytes of a Q1.15 one
//! ([`workspace_len_q31`]); targets that cannot afford it opt into the compact Q1.15 profile
//! with `native-q15`, which then compiles no Q1.31 engine unless `fixed-q31` is enabled.
//!
//! ## Compact Q1.15 profile (`native-q15`)
//! `NativeElem = i16` with the Q1.15 engines: direct FIR up to [`Q15_DIRECT_MAX_TAPS`] taps,
//! otherwise [`FixedQ15NonUniformConvolver`] with 16-bit block-floating-point spectra. The
//! format bounds the dynamic range to about 98 dB (16-bit samples) and long IRs to the
//! spectrum-storage limit (about 82 dB measured on a 4,096-tap rePhase correction), so it is
//! meant for extremely RAM-limited targets, voice and monitoring paths, not for professional
//! audio. An `i16` workspace selects it explicitly on any target.
//!
//! ## FPU-less builds (`cfg(rtconv_no_fpu)`, or the `native-q15` / `native-q31` features)
//! The `f32` engines are **not part of** [`AutoConvolver`] there: the engine enum only holds
//! the fixed-point families, `f32` workspaces are not accepted ([`AutoElem`] is implemented for
//! `i32` and `i16` only), and [`AutoConvolver::prepare_f32`] quantizes the taps to Q1.31 from
//! their IEEE bit patterns (round to nearest even, exact headroom shift) and prepares the
//! native fixed-point engines. `f32` I/O ([`AutoConvolver::process_f32`]) is converted with
//! integer arithmetic. Nothing in the automatic layer then executes a floating-point operation, so no
//! soft-float routine, `f32` FFT or twiddle ROM is linked. The explicit `f32` engines
//! ([`DirectConvolver`](crate::DirectConvolver), [`HybridConvolver`](crate::HybridConvolver),
//! [`NonUniformConvolver`](crate::engine::nonuniform::NonUniformConvolver)) stay public for deliberate soft-float
//! use.
//!
//! Every engine has **zero algorithmic latency**; all memory comes from one caller workspace
//! whose size is a `const fn` ([`workspace_len`]), so it can be a `static` array:
//!
//! ```
//! use rtconv_simd::auto::{AutoConvolver, AutoWorkspace, workspace_len};
//!
//! // Typically `include_bytes!("filter.wav")` exported by rePhase (WAV, raw `.bin` or text).
//! let bytes: &[u8] = b"0.5\n0.25\n-0.125\n";
//! let mut ws = AutoWorkspace::<{ workspace_len(1024) }>::new();
//! let mut conv = AutoConvolver::from_bytes(bytes, 0, ws.as_mut_slice()).unwrap();
//! let input = [1.0f32, 0.0, 0.0, 0.0];
//! let mut output = [0.0f32; 4];
//! conv.process_f32(&input, &mut output).unwrap();
//! assert!((output[1] - 0.25).abs() < 1e-3);
//! ```

// Links to the `f32` engines use explicit `crate::` targets because FPU-less builds do not
// import those types into this module; with an FPU the same links are merely redundant.
#![cfg_attr(not(rtconv_no_fpu), allow(rustdoc::redundant_explicit_links))]

#[cfg(not(rtconv_no_fpu))]
use crate::dsp::backend::SimdBackend;
use crate::dsp::fixed::block_float::q31_to_q15;
#[cfg(not(rtconv_no_fpu))]
use crate::dsp::simd_fft::SimdFixedFftBackend;
#[cfg(not(rtconv_no_fpu))]
use crate::engine::direct::f32::{DirectConfig, DirectConvolver};
use crate::engine::direct::q15::{FixedQ15DirectConfig, FixedQ15DirectConvolver};
#[cfg(not(rtconv_no_fpu))]
use crate::engine::hybrid::f32::{HybridConfig, HybridConvolver};
#[cfg(not(rtconv_no_fpu))]
use crate::engine::nonuniform::NonUniformConvolver;
use crate::engine::nonuniform::q15::FixedQ15NonUniformConvolver;
use crate::error::ConvError;
use crate::formats::artifact::FirArtifact;
#[cfg(any(not(rtconv_no_fpu), rtconv_q31))]
use crate::formats::numconv::q31_to_f32_rne;
use crate::formats::numconv::{
    Ieee, f32_to_q15_rne_sat, f32_to_q31_rne, ieee_exceeds_q15_headroom, q15_to_f32_exact,
};
#[cfg(not(rtconv_no_fpu))]
use crate::plan::optimizer::optimize_in_f32_scratch;
use crate::plan::optimizer::{
    ESP32_C6_Q15_INTEGER_MODEL, optimize_in_i16_scratch, optimizer_scratch_len_f32,
    optimizer_scratch_len_i16,
};
use crate::plan::{ClearancePolicy, OPTIMIZER_BLOCK_SIZES};

mod select;
pub use select::{
    AutoHints, AutoObjective, COST_SCALE, Cost, DEFAULT_CALLBACK_LEN, EngineCosts, KernelCosts,
    MAX_CALLBACK_LEN, Provenance, SelectionProfile,
};

mod crossover;
pub use crossover::crossover_from_artifact;

// ------------------------------------------------------------------------------------------
// Compile-time FPU detection
// ------------------------------------------------------------------------------------------

/// `true` when the compilation target executes `f32` arithmetic in hardware.
///
/// Decided by the build script from the target triple and cfgs: FPU-less for RISC-V ISAs
/// without `F`/`D`/`G` (e.g. ESP32-C6 `riscv32imac`, ESP32-C3 `riscv32imc`), 32-bit ARM with
/// a soft-float ABI and no VFP (Cortex-M0/M3, `thumbv7em-none-eabi`), Xtensa ESP32-S2, AVR,
/// and MSP430; hardware FPU otherwise (x86/x86-64, AArch64, WASM, `eabihf` ARM such as
/// Cortex-M4F/M7, RISC-V `imafc`/`gc` such as ESP32-P4). Stable Rust does not expose the RISC-V
/// `F` extension as `cfg(target_feature)`, which is why a build script is used. The
/// `native-q15` and `native-q31` features force the fixed-point domain on any target.
pub const HAS_HARDWARE_FPU: bool = !cfg!(rtconv_no_fpu);

/// Workspace element of the native numeric domain: `f32` with a hardware FPU, `i32` (Q1.31)
/// without one, `i16` (Q1.15) in the compact `native-q15` profile. See [`HAS_HARDWARE_FPU`].
#[cfg(not(rtconv_no_fpu))]
pub type NativeElem = f32;

/// Workspace element of the native numeric domain: `i16` (Q1.15) in the compact `native-q15`
/// profile (without `native-q31`), on any target. See [`HAS_HARDWARE_FPU`].
#[cfg(all(rtconv_no_fpu, not(rtconv_native_q31)))]
pub type NativeElem = i16;

/// Workspace element of the native numeric domain: `i32` (Q1.31) on FPU-less targets (unless
/// `native-q15` selects the compact profile) and with the `native-q31` feature on any target.
#[cfg(rtconv_native_q31)]
pub type NativeElem = i32;

/// Numeric domain an [`AutoConvolver`] runs in.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NumericDomain {
    /// IEEE `f32` engines (direct / hybrid / non-uniform, `fearless_simd` where available).
    Float32,
    /// Q1.15 fixed-point engines with block-floating-point FFTs (no FPU required): the compact
    /// profile, native with `native-q15`.
    FixedQ15,
    /// Q1.31 fixed-point engines for 24/32-bit audio: native on FPU-less targets and with
    /// `native-q31`, available elsewhere with `fixed-q31`.
    FixedQ31,
}

/// Native numeric domain for the compilation target.
pub const NATIVE_DOMAIN: NumericDomain = if cfg!(rtconv_native_q31) {
    NumericDomain::FixedQ31
} else if HAS_HARDWARE_FPU {
    NumericDomain::Float32
} else {
    NumericDomain::FixedQ15
};

// ------------------------------------------------------------------------------------------
// Engine selection and const sizing
// ------------------------------------------------------------------------------------------

/// Engine chosen by the automatic planner.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AutoEngine {
    /// `f32` direct FIR ([`DirectConvolver`](crate::DirectConvolver)).
    Direct,
    /// `f32` zero-latency hybrid with SPREAD tail ([`HybridConvolver`](crate::HybridConvolver)),
    /// head = partition = `B`.
    Hybrid {
        /// Head length and tail partition size `B`.
        block_size: usize,
    },
    /// `f32` zero-latency cost-optimized non-uniform convolver
    /// ([`NonUniformConvolver`](crate::engine::nonuniform::NonUniformConvolver)).
    NonUniform,
    /// Q1.15 direct FIR ([`FixedQ15DirectConvolver`]).
    FixedDirect,
    /// Q1.15/BFP zero-latency cost-optimized non-uniform convolver
    /// ([`FixedQ15NonUniformConvolver`]).
    FixedNonUniform,
    /// Q1.31 direct FIR (`FixedQ31DirectConvolver`, FIR Type I folding when symmetric, except on
    /// `riscv32`).
    FixedQ31Direct,
    /// Q1.31 **approximate** direct FIR (`FixedQ31ApproxDirectConvolver`, not bit-exact): only
    /// ever chosen with the `approx-q31-direct` feature, for filters of up to
    /// [`Q31_DIRECT_MAX_TAPS`] taps that it accepts (odd length, exactly even-symmetric, sum of
    /// magnitudes below about 4.0). Every other filter keeps the exact engines.
    FixedQ31ApproxDirect,
    /// Q1.31 zero-latency hybrid (`FixedQ31HybridConvolver`): exact direct head plus FFT tail,
    /// head = partition = `B` (burst tail, no spreading).
    FixedQ31Hybrid {
        /// Head length and tail partition size `B`.
        block_size: usize,
    },
    /// Q1.31 zero-latency cost-optimized non-uniform convolver (`FixedQ31NonUniformConvolver`).
    FixedQ31NonUniform,
}

/// Longest IR handled by the Q1.15 direct engine before switching to the non-uniform engine.
///
/// Heuristic from operation counts (the NUPC head alone costs 32–64 MACs plus a radix-2 FFT pair
/// per partition block); not yet validated by on-device cycle measurements.
pub const Q15_DIRECT_MAX_TAPS: usize = 128;

const AUTO_F32_MAX_FDL_STAGES: usize = 4;
const AUTO_Q15_MAX_FDL_STAGES: usize = 3;
const AUTO_F32_MAX_BLOCK: usize = 8192;
const AUTO_Q15_MAX_BLOCK: usize = 1024;

const fn max(a: usize, b: usize) -> usize {
    if a > b { a } else { b }
}

const fn min(a: usize, b: usize) -> usize {
    if a < b { a } else { b }
}

/// Largest usable FDL block size for `AutoConvolver` at `taps`, capped at `min(ceiling, max(32, taps / 4))`
/// and obeying `Strategy2` causal clearance for callbacks of `callback` samples.
///
/// Zero optimality loss across all built-in cost models because amortizing a larger segment's
/// open FFT/IFFT cost requires multiple tail partitions (`taps >= 4 * B`), while tightening the
/// `const fn` workspace upper bound and optimizer scratch.
const fn auto_max_block(taps: usize, ceiling: usize, callback: usize) -> usize {
    let quarter = max(32, taps / 4);
    let cap = min(ceiling, quarter);
    let mut best = 0;
    let mut i = 0;
    while i < OPTIMIZER_BLOCK_SIZES.len() {
        let b = OPTIMIZER_BLOCK_SIZES[i];
        if b <= cap && ClearancePolicy::Strategy2.min_offset_samples(b, callback) < taps {
            best = b;
        }
        i += 1;
    }
    best
}

/// Longest filter, in taps, that the automatic layer sizes and selects for: `2^22` (4,194,304 taps,
/// 16 MiB of `f32`, about 87 s at 48 kHz).
///
/// Above it the `const fn` sizing functions return `usize::MAX` (so a `static` array of that size
/// fails to compile and `vec![0; n]` fails instead of allocating a wrapped, tiny size, and
/// preparing against any real workspace returns
/// [`ConvError::WorkspaceTooSmall`]), and the selection
/// treats the filter as `AUTO_MAX_TAPS` long. Without this bound the integer cost and size
/// arithmetic would overflow for absurd lengths: a panic in debug builds and a silent wrap in
/// release builds (found by `tests/absurd_use_cases.rs`).
pub const AUTO_MAX_TAPS: usize = 1 << 22;

const fn clamp_taps(taps: usize) -> usize {
    if taps > AUTO_MAX_TAPS {
        AUTO_MAX_TAPS
    } else {
        taps
    }
}

/// Selects the `f32` engine for `taps` coefficients with no hints (64-sample callbacks,
/// worst-callback objective), from the cost model of the compilation target
/// ([`SelectionProfile::for_target_f32`]).
///
/// A `const fn` evaluated at compile time in workspace sizing; on FPU-less builds the automatic
/// layer never calls it at run time.
pub const fn select_f32(taps: usize) -> AutoEngine {
    select_f32_with(taps, &AutoHints::DEFAULT)
}

/// [`select_f32`] for a given callback length and objective ([`AutoHints`]).
pub const fn select_f32_with(taps: usize, hints: &AutoHints) -> AutoEngine {
    SelectionProfile::for_target_f32().select_f32(clamp_taps(taps), hints)
}

/// Selects the Q1.15 engine for `taps` coefficients.
pub const fn select_q15(taps: usize) -> AutoEngine {
    if taps <= Q15_DIRECT_MAX_TAPS {
        AutoEngine::FixedDirect
    } else {
        AutoEngine::FixedNonUniform
    }
}

/// `const fn` upper bound on `f32` workspace elements required by both
/// `optimize_in_f32_scratch` and `NonUniformConvolver::memory_requirements` for any causal
/// Strategy-2 plan of `taps` samples with `<= AUTO_F32_MAX_FDL_STAGES` strictly increasing FDL
/// stages (`B <= auto_max_block(taps, AUTO_F32_MAX_BLOCK)`).
///
/// An upper bound by construction (the derivation sketch below), checked rather than proved
/// exhaustively: `tests/auto_hints.rs` and `tests/auto_convolver.rs` compare it with the real
/// requirement for every `taps <= 20,000` and at spot checks up to 131,072; in that range it is
/// within about 1.4x-2.0x of the exact post-DP requirement.
///
/// Derivation sketch for any such plan with direct head `L_0 < taps` and `S <= s_eff` FDL stages
/// `(D_s, len_s, B_s)` (`B_1 < ... < B_S <= b_cap`, non-final stages multiples of `B_s`):
/// - Shared real input ring: `max_s(max(2 * B_s, D_s + 1)) <= max(2 * b_cap, taps)` since `D_s < taps`.
/// - `state + spectral = 2*L_0 + shared_in + sum(4*P_s*(B_s + 1) + 2*(B_s + 1))`
///   `<= 4*taps + max(2*b_cap, taps) + 4*(b_cap - 1) + 4*(taps/32 + s_eff) + 2*sum_B + 2*s_eff`
///   using `sum(P_s * B_s) <= (taps - L_0) + (b_cap - 1)`, `2*L_0 + 4*(taps - L_0) <= 4*taps`,
///   and `sum(ceil(len_s / B_s)) <= taps / 32 + s_eff`.
/// - Power-of-two output delay rings: `delay = sum(2 * B_s) <= 2 * sum_B`.
/// - Shared scratch: `2 * max_fft_size = 4 * B_S <= 4 * b_cap` (`SimdFixedFftBackend`).
/// - Also bounds `optimizer_scratch_len_f32(taps, b_cap, AUTO_F32_MAX_FDL_STAGES)` so the DP runs
///   in-place inside the engine workspace before convolver preparation.
const fn nupc_upper_bound_f32(taps: usize, callback: usize) -> usize {
    if taps == 0 {
        return 0;
    }
    let b_max = auto_max_block(taps, AUTO_F32_MAX_BLOCK, callback);
    if b_max == 0 {
        return 2 * taps;
    }
    let mut eligible_count = 0usize;
    let mut i = 0;
    while i < OPTIMIZER_BLOCK_SIZES.len() {
        let b = OPTIMIZER_BLOCK_SIZES[i];
        if b <= b_max && ClearancePolicy::Strategy2.min_offset_samples(b, callback) < taps {
            eligible_count += 1;
        }
        i += 1;
    }
    let s_eff = min(AUTO_F32_MAX_FDL_STAGES, eligible_count);
    let b_cap = OPTIMIZER_BLOCK_SIZES[eligible_count - 1];
    let mut sum_b = 0usize;
    let mut j = 0;
    while j < s_eff {
        sum_b += OPTIMIZER_BLOCK_SIZES[eligible_count - 1 - j];
        j += 1;
    }
    let shared_in = max(2 * b_cap, taps);
    let state_spec =
        4 * taps + shared_in + 4 * (b_cap - 1) + 4 * (taps / 32 + s_eff) + 2 * sum_b + 2 * s_eff;
    let delay = 2 * sum_b;
    let scratch = 4 * b_cap;
    let engine_ub = state_spec + delay + scratch;
    let opt_sc = optimizer_scratch_len_f32(taps, b_cap, AUTO_F32_MAX_FDL_STAGES);
    max(engine_ub, opt_sc)
}

/// `const fn` upper bound (by construction, checked in the same way as the `f32` one) on `i16`
/// workspace elements required by both
/// `optimize_in_i16_scratch` and `FixedQ15NonUniformConvolver::memory_requirements` for any
/// causal Strategy-2 plan of `taps` samples with `<= AUTO_Q15_MAX_FDL_STAGES` strictly increasing
/// FDL stages (`B <= auto_max_block(taps, AUTO_Q15_MAX_BLOCK)`).
const fn nupc_upper_bound_q15(taps: usize, callback: usize) -> usize {
    if taps <= Q15_DIRECT_MAX_TAPS {
        return 2 * taps;
    }
    nupc_upper_bound_fixed(taps, callback)
}

/// Words (`i16` for Q1.15, `i32` for Q1.31) of the fixed-point NUPC engine plus the in-place
/// integer planner scratch for `taps > 32`. The Q1.31 engine needs no more words than the Q1.15
/// one (its accumulators take `4 * bins` instead of `8 * bins` words, everything else counts
/// alike), and the `i32` planner scratch no more than the `i16` one.
const fn nupc_upper_bound_fixed(taps: usize, callback: usize) -> usize {
    let b_max = auto_max_block(taps, AUTO_Q15_MAX_BLOCK, callback);
    if b_max == 0 {
        return 2 * taps;
    }
    let mut eligible_count = 0usize;
    let mut i = 0;
    while i < OPTIMIZER_BLOCK_SIZES.len() {
        let b = OPTIMIZER_BLOCK_SIZES[i];
        if b <= b_max && ClearancePolicy::Strategy2.min_offset_samples(b, callback) < taps {
            eligible_count += 1;
        }
        i += 1;
    }
    let s_eff = min(AUTO_Q15_MAX_FDL_STAGES, eligible_count);
    let b_cap = OPTIMIZER_BLOCK_SIZES[eligible_count - 1];
    let mut sum_b = 0usize;
    let mut j = 0;
    while j < s_eff {
        sum_b += OPTIMIZER_BLOCK_SIZES[eligible_count - 1 - j];
        j += 1;
    }
    // state + spectral: 2*L_0 + shared_in + sum(4*P_s*(B_s+1) + 2*P_s + 8*(B_s+1))
    let shared_in = max(2 * b_cap, taps);
    let state_spec =
        4 * taps + shared_in + 4 * (b_cap - 1) + 6 * (taps / 32 + s_eff) + 8 * sum_b + 8 * s_eff;
    // Power-of-two Q1.23 output rings: 2 words/sample * sum(2 * B_s) = 4 * sum_B
    let delay = 4 * sum_b;
    // Shared scratch: spec_re + spec_im (2*(b_cap+1)) + time_scratch (2 * b_cap)
    let scratch = 4 * b_cap + 2;
    let engine_ub = state_spec + delay + scratch;
    let opt_sc = optimizer_scratch_len_i16(taps, b_cap, AUTO_Q15_MAX_FDL_STAGES);
    max(engine_ub, opt_sc)
}

/// Workspace (`f32` elements) of `Hybrid(b)` for `taps` taps with
/// [`SimdFixedFftBackend`](crate::dsp::simd_fft::SimdFixedFftBackend): exact.
const fn hybrid_len_f32(taps: usize, b: usize) -> usize {
    let head = if taps < b { taps } else { b };
    let mut total = 2 * head + 2 * b; // direct head + tail staging
    if taps > b {
        let p = (taps - b).div_ceil(b);
        // ir + fdl spectra, prev block, time frame, accumulator, FFT scratch (N = 2B).
        total += 4 * p * (b + 1) + b + 2 * b + 2 * (b + 1) + 2 * b;
    }
    total
}

/// Engine workspace (`f32` elements) required by [`select_f32`]`(taps)` with
/// [`SimdFixedFftBackend`](crate::dsp::simd_fft::SimdFixedFftBackend).
///
/// Exact for `Direct` and `Hybrid`; an upper bound by construction for cost-optimized `NonUniform`
/// (covering both in-place Viterbi DP scratch and the resulting convolver workspace), verified
/// exhaustively for `taps <= 20,000` in the tests and within about 2x of the exact requirement.
pub const fn engine_len_f32(taps: usize) -> usize {
    engine_len_f32_with(taps, &AutoHints::DEFAULT)
}

/// [`engine_len_f32`] for the engine [`select_f32_with`] picks under `hints`.
pub const fn engine_len_f32_with(taps: usize, hints: &AutoHints) -> usize {
    if taps > AUTO_MAX_TAPS {
        return usize::MAX;
    }
    match select_f32_with(taps, hints) {
        AutoEngine::Hybrid { block_size: b } => hybrid_len_f32(taps, b),
        AutoEngine::NonUniform => nupc_upper_bound_f32(taps, hints.callback()),
        _ => 2 * taps,
    }
}

/// Engine workspace (`i16` elements) required by [`select_q15`]`(taps)`.
///
/// Exact (`2 * taps`) for `FixedDirect` (`<= Q15_DIRECT_MAX_TAPS`); an upper bound by construction
/// for cost-optimized `FixedNonUniform` (covering both in-place Viterbi DP scratch and
/// `FixedQ15NonUniformConvolver::memory_requirements`), verified exhaustively in the tests.
pub const fn engine_len_q15(taps: usize) -> usize {
    engine_len_q15_with(taps, &AutoHints::DEFAULT)
}

/// [`engine_len_q15`] for planning against callbacks of `hints.callback_len` samples.
pub const fn engine_len_q15_with(taps: usize, hints: &AutoHints) -> usize {
    if taps > AUTO_MAX_TAPS {
        usize::MAX
    } else if taps <= Q15_DIRECT_MAX_TAPS {
        2 * taps
    } else {
        nupc_upper_bound_q15(taps, hints.callback())
    }
}

/// Largest `f32` engine workspace over the filter lengths `1..=max_taps`, in `O(1)`.
///
/// Every engine the selection can pick for a length `t <= max_taps` is bounded by one of three
/// terms, each non-decreasing in `t` (so evaluating it at `max_taps` bounds all shorter
/// filters): the direct engine (`2 * t`), the hybrid with the largest block the selection
/// allows (`hybrid_block_cap`; its workspace grows with the block and with `t`), and, only for
/// lengths from the profile's `nupc_min_taps`, the non-uniform bound. `tests/auto_hints.rs`
/// checks the claim against the selection at every length up to 20,000 taps.
const fn worst_engine_len_f32(max_taps: usize, hints: &AutoHints) -> usize {
    let profile = SelectionProfile::for_target_f32();
    let mut worst = 2 * max_taps;
    let cap = select::hybrid_block_cap(max_taps);
    if max_taps > cap {
        worst = max(worst, hybrid_len_f32(max_taps, cap));
    }
    if max_taps >= profile.nupc_gate(hints.objective) {
        worst = max(worst, nupc_upper_bound_f32(max_taps, hints.callback()));
    }
    worst
}

/// Total `f32` workspace for any IR of up to `max_taps` taps in the `f32` domain
/// (engine memory for the worst engine choice + `max_taps` IR decode scratch).
pub const fn workspace_len_f32(max_taps: usize) -> usize {
    workspace_len_f32_with(max_taps, &AutoHints::DEFAULT)
}

/// [`workspace_len_f32`] for the engines [`select_f32_with`] picks under `hints`.
pub const fn workspace_len_f32_with(max_taps: usize, hints: &AutoHints) -> usize {
    if max_taps > AUTO_MAX_TAPS {
        return usize::MAX;
    }
    worst_engine_len_f32(max_taps, hints) + max_taps
}

/// Total `i16` workspace for any IR of up to `max_taps` taps in the Q1.15 domain
/// (engine memory for the worst engine choice + `2 * max_taps` words of Q1.31 IR decode
/// scratch).
pub const fn workspace_len_q15(max_taps: usize) -> usize {
    workspace_len_q15_with(max_taps, &AutoHints::DEFAULT)
}

/// [`workspace_len_q15`] for callbacks of `hints.callback_len` samples.
pub const fn workspace_len_q15_with(max_taps: usize, hints: &AutoHints) -> usize {
    if max_taps > AUTO_MAX_TAPS {
        return usize::MAX;
    }
    let direct = if max_taps < Q15_DIRECT_MAX_TAPS {
        max_taps
    } else {
        Q15_DIRECT_MAX_TAPS
    };
    max(engine_len_q15_with(max_taps, hints), 2 * direct) + 2 * max_taps
}

/// Longest filter that the opt-in approximate Q1.31 direct engine accepts, and, with the
/// `approx-q31-direct` feature, the length up to which [`select_q31`] keeps the direct family
/// (the approximate engine is about 2.7 times faster than the exact one on the ESP32-C6, which
/// moves its crossover with the hybrid beyond this length). Without that feature the selection
/// is by the cost model and this constant plays no part.
pub const Q31_DIRECT_MAX_TAPS: usize = 256;

/// Selects the Q1.31 engine for `taps` coefficients, by length only, with no hints (64-sample
/// callbacks, worst-callback objective), from the cost model of the target
/// ([`SelectionProfile::for_target_q31`]): the direct engine for short filters, the Q1.31 hybrid
/// for medium ones, the non-uniform engine beyond.
///
/// With the `approx-q31-direct` feature, `AutoConvolver` may still replace
/// [`AutoEngine::FixedQ31Direct`] by [`AutoEngine::FixedQ31ApproxDirect`] when the filter taps
/// qualify; that depends on the tap values, so read it from [`AutoConvolver::info`].
pub const fn select_q31(taps: usize) -> AutoEngine {
    select_q31_with(taps, &AutoHints::DEFAULT)
}

/// [`select_q31`] for a given callback length and objective ([`AutoHints`]).
pub const fn select_q31_with(taps: usize, hints: &AutoHints) -> AutoEngine {
    let taps = clamp_taps(taps);
    #[cfg(feature = "approx-q31-direct")]
    if taps <= Q31_DIRECT_MAX_TAPS {
        return AutoEngine::FixedQ31Direct;
    }
    SelectionProfile::for_target_q31().select_q31(taps, hints)
}

/// Workspace (`i32` words) of the Q1.31 direct path for `taps` taps: `3 * taps` for the exact
/// engine, and with `approx-q31-direct` at least what the approximate engine needs.
const fn direct_len_q31(taps: usize) -> usize {
    #[cfg(feature = "approx-q31-direct")]
    {
        max(
            3 * taps,
            crate::engine::direct::q31_approx::FixedQ31ApproxDirectConvolver::workspace_len(taps),
        )
    }
    #[cfg(not(feature = "approx-q31-direct"))]
    {
        3 * taps
    }
}

/// Workspace (`i32` words) of `FixedQ31HybridConvolver` with `head_len = tail_block_size = b`
/// for `taps` taps: exact (head `3 * min(taps, b)`, staging `3 * b`, and for the tail
/// `4 * P * (b + 1) + 2 * P + 8 * b + 6` with `P = ceil((taps - b) / b)`).
const fn hybrid_len_q31(taps: usize, b: usize) -> usize {
    let head = if taps < b { taps } else { b };
    let mut total = 3 * head + 3 * b;
    if taps > b {
        let p = (taps - b).div_ceil(b);
        total += 4 * p * (b + 1) + 2 * p + 8 * b + 6;
    }
    total
}

/// Engine workspace (`i32` words) required by [`select_q31`]`(taps)`: exact (`3 * taps`) for the
/// direct engine (more with `approx-q31-direct`, whose engine needs its own history), exact for
/// the hybrid, upper bound (engine + in-place planner scratch) for the non-uniform engine.
pub const fn engine_len_q31(taps: usize) -> usize {
    engine_len_q31_with(taps, &AutoHints::DEFAULT)
}

/// [`engine_len_q31`] for the engine [`select_q31_with`] picks under `hints`.
pub const fn engine_len_q31_with(taps: usize, hints: &AutoHints) -> usize {
    if taps > AUTO_MAX_TAPS {
        return usize::MAX;
    }
    match select_q31_with(taps, hints) {
        AutoEngine::FixedQ31Hybrid { block_size: b } => hybrid_len_q31(taps, b),
        AutoEngine::FixedQ31NonUniform => nupc_upper_bound_fixed(taps, hints.callback()),
        _ => direct_len_q31(taps),
    }
}

/// [`worst_engine_len_f32`] for the Q1.31 selection (direct `3 * t`, the exact hybrid of the
/// largest allowed block, and the non-uniform bound from the profile's `nupc_min_taps`).
const fn worst_engine_len_q31(max_taps: usize, hints: &AutoHints) -> usize {
    let profile = SelectionProfile::for_target_q31();
    let mut worst = direct_len_q31(max_taps);
    let cap = min(select::hybrid_block_cap(max_taps), 1024);
    if max_taps > cap {
        worst = max(worst, hybrid_len_q31(max_taps, cap));
    }
    if max_taps >= profile.nupc_gate(hints.objective) {
        worst = max(worst, nupc_upper_bound_fixed(max_taps, hints.callback()));
    }
    worst
}

/// Total `i32` workspace for any IR of up to `max_taps` taps in the Q1.31 domain (worst engine
/// choice + `max_taps` words of Q1.31 IR decode scratch). Memory criterion: a Q1.31 workspace
/// has about as many words as the Q1.15 one but twice the bytes, so targets that cannot afford
/// it select the compact Q1.15 profile with `native-q15` or an `i16` workspace.
pub const fn workspace_len_q31(max_taps: usize) -> usize {
    workspace_len_q31_with(max_taps, &AutoHints::DEFAULT)
}

/// [`workspace_len_q31`] for the engines [`select_q31_with`] picks under `hints`.
pub const fn workspace_len_q31_with(max_taps: usize, hints: &AutoHints) -> usize {
    if max_taps > AUTO_MAX_TAPS {
        return usize::MAX;
    }
    let direct = if max_taps < Q31_DIRECT_MAX_TAPS {
        max_taps
    } else {
        Q31_DIRECT_MAX_TAPS
    };
    max(
        worst_engine_len_q31(max_taps, hints),
        direct_len_q31(direct),
    ) + max_taps
}

/// Workspace elements ([`NativeElem`]) for one channel of up to `max_taps` taps on the
/// compilation target.
pub const fn workspace_len(max_taps: usize) -> usize {
    workspace_len_with(max_taps, &AutoHints::DEFAULT)
}

/// [`workspace_len`] for the engines selected under `hints`.
pub const fn workspace_len_with(max_taps: usize, hints: &AutoHints) -> usize {
    if cfg!(rtconv_native_q31) {
        workspace_len_q31_with(max_taps, hints)
    } else if HAS_HARDWARE_FPU {
        workspace_len_f32_with(max_taps, hints)
    } else {
        workspace_len_q15_with(max_taps, hints)
    }
}

/// Statically sized, zero-initialized workspace in the native element type.
///
/// Place it in a `static` (e.g. via a `StaticCell`) on embedded targets; for long IRs it is
/// too large for a typical task stack.
pub struct AutoWorkspace<const N: usize> {
    buf: [NativeElem; N],
}

impl<const N: usize> AutoWorkspace<N> {
    /// Creates a zeroed workspace (usable in `const`/`static` initializers).
    pub const fn new() -> Self {
        Self {
            buf: [0 as NativeElem; N],
        }
    }

    /// Mutable view passed to [`AutoConvolver::from_artifact`].
    pub fn as_mut_slice(&mut self) -> &mut [NativeElem] {
        &mut self.buf
    }
}

impl<const N: usize> Default for AutoWorkspace<N> {
    fn default() -> Self {
        Self::new()
    }
}

// ------------------------------------------------------------------------------------------
// Workspace element trait (domain dispatch)
// ------------------------------------------------------------------------------------------

mod sealed {
    pub trait Sealed {}
    #[cfg(not(rtconv_no_fpu))]
    impl Sealed for f32 {}
    impl Sealed for i16 {}
    #[cfg(rtconv_q31)]
    impl Sealed for i32 {}
}

/// Workspace element type selecting the numeric domain (`f32`, `i16` = Q1.15 or `i32` =
/// Q1.31). Sealed.
///
/// Implemented for `f32` only on targets with a hardware FPU, and for `i32` wherever the Q1.31
/// engines are compiled (FPU-less targets outside the compact profile, `fixed-q31`,
/// `native-q31`); `i16` is always accepted (see the module documentation).
pub trait AutoElem: sealed::Sealed + Copy + 'static {
    /// Domain selected by this element type.
    const DOMAIN: NumericDomain;

    #[doc(hidden)]
    fn prepare<'a>(
        artifact: &FirArtifact<'_>,
        channel: usize,
        workspace: &'a mut [Self],
        hints: &AutoHints,
    ) -> Result<AutoConvolver<'a>, ConvError>;

    #[doc(hidden)]
    fn prepare_f32_taps<'a>(
        ir: &[f32],
        workspace: &'a mut [Self],
        hints: &AutoHints,
    ) -> Result<AutoConvolver<'a>, ConvError>;
}

/// Exact integer headroom shift for `f32` taps (smallest `s <= 31` with
/// `max|h|·2^-s <= 32767/32768`), rejecting non-finite taps.
fn f32_taps_headroom(ir: &[f32]) -> Result<u32, ConvError> {
    let mut shift = 0u32;
    for (index, &h) in ir.iter().enumerate() {
        let v = Ieee::from_f32_bits(h.to_bits());
        if matches!(v, Ieee::NonFinite { .. }) {
            return Err(ConvError::NonFiniteCoefficient { index });
        }
        while shift < 31 && ieee_exceeds_q15_headroom(v, shift) {
            shift += 1;
        }
    }
    Ok(shift)
}

#[cfg(not(rtconv_no_fpu))]
impl AutoElem for f32 {
    const DOMAIN: NumericDomain = NumericDomain::Float32;

    fn prepare<'a>(
        artifact: &FirArtifact<'_>,
        channel: usize,
        workspace: &'a mut [f32],
        hints: &AutoHints,
    ) -> Result<AutoConvolver<'a>, ConvError> {
        let taps = artifact.frames();
        let engine_len = engine_len_f32_with(taps, hints);
        let need = engine_len.saturating_add(taps);
        if workspace.len() < need {
            return Err(ConvError::WorkspaceTooSmall {
                required: need,
                provided: workspace.len(),
            });
        }
        let (engine_ws, scratch) = workspace.split_at_mut(engine_len);
        let ir = &mut scratch[..taps];
        artifact.decode_f32(channel, ir)?;
        Self::prepare_f32_taps(ir, engine_ws, hints).map(|c| c.with_rate(artifact.sample_rate()))
    }

    fn prepare_f32_taps<'a>(
        ir: &[f32],
        workspace: &'a mut [f32],
        hints: &AutoHints,
    ) -> Result<AutoConvolver<'a>, ConvError> {
        AutoConvolver::prepare_f32_engines(ir, workspace, hints)
    }
}

impl AutoElem for i16 {
    const DOMAIN: NumericDomain = NumericDomain::FixedQ15;

    fn prepare<'a>(
        artifact: &FirArtifact<'_>,
        channel: usize,
        workspace: &'a mut [i16],
        hints: &AutoHints,
    ) -> Result<AutoConvolver<'a>, ConvError> {
        let taps = artifact.frames();
        let engine_len = engine_len_q15_with(taps, hints);
        let need = engine_len.saturating_add(taps.saturating_mul(2));
        if workspace.len() < need {
            return Err(ConvError::WorkspaceTooSmall {
                required: need,
                provided: workspace.len(),
            });
        }
        let shift = artifact.q15_headroom_shift(channel)?;
        let (engine_ws, scratch) = workspace.split_at_mut(engine_len);
        // Q1.31 taps stored as (hi, lo) `i16` word pairs in the scratch tail, so the FFT
        // partitions get per-partition BFP coefficients from 24/32-bit/float sources.
        let pairs = &mut scratch[..2 * taps];
        artifact.for_each_q31(channel, shift, |i, v| {
            pairs[2 * i] = (v >> 16) as i16;
            pairs[2 * i + 1] = v as i16;
        })?;
        let pairs = &*pairs;
        let tap = |i: usize| ((pairs[2 * i] as i32) << 16) | (pairs[2 * i + 1] as u16 as i32);
        AutoConvolver::prepare_q31_with_hints(taps, tap, shift, engine_ws, hints)
            .map(|c| c.with_rate(artifact.sample_rate()))
    }

    fn prepare_f32_taps<'a>(
        ir: &[f32],
        workspace: &'a mut [i16],
        hints: &AutoHints,
    ) -> Result<AutoConvolver<'a>, ConvError> {
        if ir.is_empty() {
            return Err(ConvError::EmptyIr);
        }
        let shift = f32_taps_headroom(ir)?;
        // Finite taps always convert (`None` is NaN only, rejected above).
        let tap = |i: usize| f32_to_q31_rne(ir[i], shift).map_or(0, |(v, _)| v);
        AutoConvolver::prepare_q31_with_hints(ir.len(), tap, shift, workspace, hints)
    }
}

#[cfg(rtconv_q31)]
impl AutoElem for i32 {
    const DOMAIN: NumericDomain = NumericDomain::FixedQ31;

    fn prepare<'a>(
        artifact: &FirArtifact<'_>,
        channel: usize,
        workspace: &'a mut [i32],
        hints: &AutoHints,
    ) -> Result<AutoConvolver<'a>, ConvError> {
        let taps = artifact.frames();
        let engine_len = engine_len_q31_with(taps, hints);
        let need = engine_len.saturating_add(taps);
        if workspace.len() < need {
            return Err(ConvError::WorkspaceTooSmall {
                required: need,
                provided: workspace.len(),
            });
        }
        let shift = artifact.q15_headroom_shift(channel)?;
        let (engine_ws, scratch) = workspace.split_at_mut(engine_len);
        let ir = &mut scratch[..taps];
        artifact.decode_q31(channel, shift, ir)?;
        let ir = &*ir;
        AutoConvolver::prepare_q31_domain_with(taps, |i| ir[i], shift, engine_ws, hints)
            .map(|c| c.with_rate(artifact.sample_rate()))
    }

    fn prepare_f32_taps<'a>(
        ir: &[f32],
        workspace: &'a mut [i32],
        hints: &AutoHints,
    ) -> Result<AutoConvolver<'a>, ConvError> {
        if ir.is_empty() {
            return Err(ConvError::EmptyIr);
        }
        let shift = f32_taps_headroom(ir)?;
        let tap = |i: usize| f32_to_q31_rne(ir[i], shift).map_or(0, |(v, _)| v);
        AutoConvolver::prepare_q31_domain_with(ir.len(), tap, shift, workspace, hints)
    }
}

// ------------------------------------------------------------------------------------------
// AutoConvolver
// ------------------------------------------------------------------------------------------

/// Runtime description of the configuration chosen by [`AutoConvolver`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AutoInfo {
    /// Numeric domain.
    pub domain: NumericDomain,
    /// Selected engine.
    pub engine: AutoEngine,
    /// FIR length in taps.
    pub taps: usize,
    /// Algorithmic latency in samples (always `0`).
    pub latency_samples: usize,
    /// Fixed-point load-time attenuation `2^-gain_shift` compensated at the output (`0` for
    /// `f32`).
    pub gain_shift: u32,
    /// Sample rate declared by the artifact (WAV only).
    pub sample_rate: Option<u32>,
}

/// Engines reachable from the automatic layer. On FPU-less builds only the fixed-point
/// families exist, so the `f32` engines, the `f32` FFT and its twiddle ROM are never linked.
#[allow(clippy::large_enum_variant)]
enum Engine<'a> {
    #[cfg(not(rtconv_no_fpu))]
    Direct(DirectConvolver<'a>),
    #[cfg(not(rtconv_no_fpu))]
    Hybrid(HybridConvolver<'a, SimdFixedFftBackend>),
    #[cfg(not(rtconv_no_fpu))]
    NonUniform(NonUniformConvolver<'a, SimdFixedFftBackend>),
    FixedDirect(FixedQ15DirectConvolver<'a>),
    FixedNonUniform(FixedQ15NonUniformConvolver<'a>),
    #[cfg(rtconv_q31)]
    Q31Direct(crate::engine::direct::q31::FixedQ31DirectConvolver<'a>),
    #[cfg(feature = "approx-q31-direct")]
    Q31ApproxDirect(crate::engine::direct::q31_approx::FixedQ31ApproxDirectConvolver<'a>),
    #[cfg(rtconv_q31)]
    Q31Hybrid(crate::engine::hybrid::q31::FixedQ31HybridConvolver<'a>),
    #[cfg(rtconv_q31)]
    Q31NonUniform(crate::engine::nonuniform::q31::FixedQ31NonUniformConvolver<'a>),
}

/// Zero-latency, zero-allocation convolver that configures itself from the FIR it is given.
///
/// All signal buffers, FDL spectra, and Q1.15 accumulators live inside the caller-supplied
/// workspace; the `AutoConvolver` value itself holds only compact engine metadata and scheduler
/// state.
pub struct AutoConvolver<'a> {
    engine: Engine<'a>,
    info: AutoInfo,
    conversion_saturations: u64,
}

fn check_hints(hints: &AutoHints) -> Result<(), ConvError> {
    if hints.is_valid() {
        Ok(())
    } else {
        Err(ConvError::InvalidBlockSize {
            block_size: hints.callback_len,
        })
    }
}

/// Conversion chunk of the Q1.15 I/O paths (and the interleaved stereo ones): two stack buffers
/// of this many samples. Not the callback length: engines take any block length.
const IO_CHUNK: usize = 64;
/// Conversion chunk for non-native I/O on the Q1.31 engines and for interleaved Q1.31 stereo
/// (two 32-byte stack buffers): small enough that the converting wrapper plus the deepest
/// Q1.31 engine chain stays under 512 B of stack on RV32 (the non-uniform engine processes
/// sample by sample, so short chunks cost only a call per chunk).
#[cfg(rtconv_q31)]
const IO_CHUNK_Q31: usize = 8;
/// Conversion chunk of `i32` I/O on the `f32` engines (two 128-byte stack buffers).
#[cfg(not(rtconv_no_fpu))]
const IO_CHUNK_F32: usize = 32;

impl<'a> AutoConvolver<'a> {
    /// Parses `bytes` with [`FirArtifact::parse`] and prepares `channel` (see
    /// [`Self::from_artifact`]).
    pub fn from_bytes<E: AutoElem>(
        bytes: &[u8],
        channel: usize,
        workspace: &'a mut [E],
    ) -> Result<Self, ConvError> {
        Self::from_bytes_with(bytes, channel, workspace, &AutoHints::DEFAULT)
    }

    /// [`Self::from_bytes`] with environment hints ([`AutoHints`]).
    pub fn from_bytes_with<E: AutoElem>(
        bytes: &[u8],
        channel: usize,
        workspace: &'a mut [E],
        hints: &AutoHints,
    ) -> Result<Self, ConvError> {
        let artifact = FirArtifact::parse(bytes)?;
        Self::from_artifact_with(&artifact, channel, workspace, hints)
    }

    /// Prepares `channel` of `artifact` in the numeric domain of `E` (use [`NativeElem`] /
    /// [`AutoWorkspace`] for the target's natural domain). The workspace must hold at least
    /// [`workspace_len_f32`] / [`workspace_len_q31`] / [`workspace_len_q15`] of the IR length;
    /// its tail is used as IR decode scratch during preparation.
    pub fn from_artifact<E: AutoElem>(
        artifact: &FirArtifact<'_>,
        channel: usize,
        workspace: &'a mut [E],
    ) -> Result<Self, ConvError> {
        Self::from_artifact_with(artifact, channel, workspace, &AutoHints::DEFAULT)
    }

    /// [`Self::from_artifact`] with environment hints ([`AutoHints`]): the callback length the
    /// engine is planned for, the objective it minimizes, and the stream sample rate checked
    /// against the artifact's. The workspace must hold [`workspace_len_f32_with`] /
    /// [`workspace_len_q31_with`] / [`workspace_len_q15_with`] of the IR length and the same
    /// hints.
    ///
    /// # Errors
    /// [`ConvError::InvalidBlockSize`] if `hints.callback_len` is `0` or above
    /// [`MAX_CALLBACK_LEN`]; [`ConvError::SampleRateMismatch`] if the stream rate is known, the
    /// artifact declares one, and they differ.
    pub fn from_artifact_with<E: AutoElem>(
        artifact: &FirArtifact<'_>,
        channel: usize,
        workspace: &'a mut [E],
        hints: &AutoHints,
    ) -> Result<Self, ConvError> {
        check_hints(hints)?;
        if let (Some(stream_hz), Some(artifact_hz)) = (hints.stream_rate, artifact.sample_rate())
            && stream_hz != artifact_hz
        {
            return Err(ConvError::SampleRateMismatch {
                artifact_hz,
                stream_hz,
            });
        }
        E::prepare(artifact, channel, workspace, hints)
    }

    /// Prepares the native domain ([`NativeElem`]) from `f32` taps.
    ///
    /// - Hardware FPU: the `f32` engines (`workspace.len() >= engine_len_f32(ir.len())`).
    /// - FPU-less build or `native-q31` (`i32`): the **Q1.31** engines
    ///   (`>= engine_len_q31(ir.len())` words).
    /// - Compact profile `native-q15` (`i16`): the **Q1.15** engines
    ///   (`>= engine_len_q15(ir.len())` words).
    ///
    /// In the fixed-point domains no floating-point operation is executed: each tap is
    /// decomposed from [`f32::to_bits`] (sign, exponent, significand per IEEE Std 754-1985
    /// §3.2.1), the headroom shift `s` is the smallest with `max|h| * 2^-s <= 32767/32768`
    /// (exact integer comparison, as [`FirArtifact::q15_headroom_shift`]), and the taps are
    /// converted to Q1.31 as `RNE(h * 2^(31 - s))` (round to nearest, ties to even, §4.1). The
    /// result is identical to [`Self::from_artifact`] on a raw `f32` artifact holding the same
    /// taps.
    pub fn prepare_f32(ir: &[f32], workspace: &'a mut [NativeElem]) -> Result<Self, ConvError> {
        Self::prepare_f32_with(ir, workspace, &AutoHints::DEFAULT)
    }

    /// [`Self::prepare_f32`] with environment hints ([`AutoHints`]); the workspace must hold
    /// [`engine_len_f32_with`] / [`engine_len_q31_with`] / [`engine_len_q15_with`] words.
    ///
    /// # Errors
    /// [`ConvError::InvalidBlockSize`] if `hints.callback_len` is `0` or above
    /// [`MAX_CALLBACK_LEN`].
    pub fn prepare_f32_with(
        ir: &[f32],
        workspace: &'a mut [NativeElem],
        hints: &AutoHints,
    ) -> Result<Self, ConvError> {
        check_hints(hints)?;
        NativeElem::prepare_f32_taps(ir, workspace, hints)
    }

    /// `f32` engines from `f32` taps (hardware-FPU builds).
    #[cfg(not(rtconv_no_fpu))]
    fn prepare_f32_engines(
        ir: &[f32],
        workspace: &'a mut [f32],
        hints: &AutoHints,
    ) -> Result<Self, ConvError> {
        if ir.is_empty() {
            return Err(ConvError::EmptyIr);
        }
        let taps = ir.len();
        let backend = SimdBackend::detect_or_baseline();
        let engine_kind = select_f32_with(taps, hints);
        let engine = match engine_kind {
            AutoEngine::Hybrid { block_size } => {
                let fft = SimdFixedFftBackend::new(backend);
                let cfg = HybridConfig {
                    head_len: block_size,
                    tail_block_size: block_size,
                    max_ir_len: taps,
                };
                Engine::Hybrid(HybridConvolver::prepare_with_tail_spreading(
                    ir, cfg, workspace, backend, fft, true,
                )?)
            }
            AutoEngine::NonUniform => {
                let fft = SimdFixedFftBackend::new(backend);
                let model = select::planner_model_f32();
                let (plan, _) = optimize_in_f32_scratch(
                    taps,
                    hints.callback(),
                    auto_max_block(taps, AUTO_F32_MAX_BLOCK, hints.callback()),
                    AUTO_F32_MAX_FDL_STAGES,
                    &model,
                    ClearancePolicy::Strategy2,
                    workspace,
                )?;
                Engine::NonUniform(NonUniformConvolver::prepare(
                    ir, plan, workspace, backend, fft,
                )?)
            }
            _ => Engine::Direct(DirectConvolver::prepare(
                ir,
                DirectConfig { max_ir_len: taps },
                workspace,
                backend,
            )?),
        };
        Ok(Self {
            engine,
            info: AutoInfo {
                domain: NumericDomain::Float32,
                engine: engine_kind,
                taps,
                latency_samples: 0,
                gain_shift: 0,
                sample_rate: None,
            },
            conversion_saturations: 0,
        })
    }

    /// Prepares the Q1.15 domain from Q1.15 taps already scaled by `2^-gain_shift`; the output
    /// is multiplied back by `2^gain_shift` with saturation
    /// (`workspace.len() >= engine_len_q15(ir.len())`).
    pub fn prepare_q15(
        ir: &[i16],
        gain_shift: u32,
        workspace: &'a mut [i16],
    ) -> Result<Self, ConvError> {
        Self::prepare_q15_with_hints(ir, gain_shift, workspace, &AutoHints::DEFAULT)
    }

    /// [`Self::prepare_q15`] planned for callbacks of `hints.callback_len` samples.
    pub fn prepare_q15_with_hints(
        ir: &[i16],
        gain_shift: u32,
        workspace: &'a mut [i16],
        hints: &AutoHints,
    ) -> Result<Self, ConvError> {
        check_hints(hints)?;
        if ir.is_empty() {
            return Err(ConvError::EmptyIr);
        }
        let taps = ir.len();
        let engine_kind = select_q15(taps);
        let engine = match engine_kind {
            AutoEngine::FixedDirect => Engine::FixedDirect(FixedQ15DirectConvolver::prepare(
                ir,
                FixedQ15DirectConfig { max_ir_len: taps },
                workspace,
            )?),
            _ => {
                let plan = optimize_in_i16_scratch(
                    taps,
                    hints.callback(),
                    auto_max_block(taps, AUTO_Q15_MAX_BLOCK, hints.callback()),
                    AUTO_Q15_MAX_FDL_STAGES,
                    &ESP32_C6_Q15_INTEGER_MODEL,
                    ClearancePolicy::Strategy2,
                    workspace,
                )?;
                Engine::FixedNonUniform(FixedQ15NonUniformConvolver::prepare(ir, plan, workspace)?)
            }
        };
        Ok(Self::fixed(
            engine,
            engine_kind,
            taps,
            gain_shift,
            NumericDomain::FixedQ15,
        ))
    }

    /// Prepares the Q1.15 domain from Q1.31 taps (`tap(i) / 2^31`, already scaled by
    /// `2^-gain_shift`). FFT partitions keep per-partition block-floating-point coefficients;
    /// the direct paths round to Q1.15 (`workspace.len() >= engine_len_q15(taps)`).
    pub fn prepare_q31_with<F: Fn(usize) -> i32>(
        taps: usize,
        tap: F,
        gain_shift: u32,
        workspace: &'a mut [i16],
    ) -> Result<Self, ConvError> {
        Self::prepare_q31_with_hints(taps, tap, gain_shift, workspace, &AutoHints::DEFAULT)
    }

    /// [`Self::prepare_q31_with`] planned for callbacks of `hints.callback_len` samples.
    pub fn prepare_q31_with_hints<F: Fn(usize) -> i32>(
        taps: usize,
        tap: F,
        gain_shift: u32,
        workspace: &'a mut [i16],
        hints: &AutoHints,
    ) -> Result<Self, ConvError> {
        check_hints(hints)?;
        if taps == 0 {
            return Err(ConvError::EmptyIr);
        }
        let engine_kind = select_q15(taps);
        let engine = match engine_kind {
            AutoEngine::FixedDirect => {
                let mut ir = [0i16; Q15_DIRECT_MAX_TAPS];
                for (i, d) in ir[..taps].iter_mut().enumerate() {
                    *d = q31_to_q15(tap(i));
                }
                Engine::FixedDirect(FixedQ15DirectConvolver::prepare(
                    &ir[..taps],
                    FixedQ15DirectConfig { max_ir_len: taps },
                    workspace,
                )?)
            }
            _ => {
                let plan = optimize_in_i16_scratch(
                    taps,
                    hints.callback(),
                    auto_max_block(taps, AUTO_Q15_MAX_BLOCK, hints.callback()),
                    AUTO_Q15_MAX_FDL_STAGES,
                    &ESP32_C6_Q15_INTEGER_MODEL,
                    ClearancePolicy::Strategy2,
                    workspace,
                )?;
                Engine::FixedNonUniform(FixedQ15NonUniformConvolver::prepare_q31_with(
                    taps, tap, plan, None, workspace,
                )?)
            }
        };
        Ok(Self::fixed(
            engine,
            engine_kind,
            taps,
            gain_shift,
            NumericDomain::FixedQ15,
        ))
    }

    /// Prepares the **Q1.31** domain from `taps` Q1.31 taps (`tap(i) / 2^31`, already scaled
    /// by `2^-gain_shift`; the output is multiplied back by `2^gain_shift` with saturation).
    /// Direct FIR (with FIR Type I folding when symmetric, except on `riscv32`; the approximate
    /// engine instead, for the filters it accepts, with the `approx-q31-direct` feature) up to
    /// [`Q31_DIRECT_MAX_TAPS`],
    /// otherwise the integer-planned `FixedQ31NonUniformConvolver`
    /// (`workspace.len() >= engine_len_q31(taps)`).
    #[cfg(rtconv_q31)]
    pub fn prepare_q31_domain<F: Fn(usize) -> i32>(
        taps: usize,
        tap: F,
        gain_shift: u32,
        workspace: &'a mut [i32],
    ) -> Result<Self, ConvError> {
        Self::prepare_q31_domain_with(taps, tap, gain_shift, workspace, &AutoHints::DEFAULT)
    }

    /// [`Self::prepare_q31_domain`] with environment hints ([`AutoHints`]).
    #[cfg(rtconv_q31)]
    pub fn prepare_q31_domain_with<F: Fn(usize) -> i32>(
        taps: usize,
        tap: F,
        gain_shift: u32,
        workspace: &'a mut [i32],
        hints: &AutoHints,
    ) -> Result<Self, ConvError> {
        use crate::engine::direct::q31::{FixedQ31DirectConfig, FixedQ31DirectConvolver};
        use crate::engine::hybrid::q31::{FixedQ31HybridConfig, FixedQ31HybridConvolver};
        use crate::engine::nonuniform::q31::FixedQ31NonUniformConvolver;
        check_hints(hints)?;
        if taps == 0 {
            return Err(ConvError::EmptyIr);
        }
        let engine_kind = select_q31_with(taps, hints);
        // Opt-in: the approximate engine replaces the exact direct one only for filters it
        // accepts; everything else (and every build without the feature) stays exact.
        #[cfg(feature = "approx-q31-direct")]
        let engine_kind = if engine_kind == AutoEngine::FixedQ31Direct
            && crate::engine::direct::q31_approx::FixedQ31ApproxDirectConvolver::check_filter(
                taps, &tap,
            )
            .is_ok()
        {
            AutoEngine::FixedQ31ApproxDirect
        } else {
            engine_kind
        };
        let engine = match engine_kind {
            #[cfg(feature = "approx-q31-direct")]
            AutoEngine::FixedQ31ApproxDirect => Engine::Q31ApproxDirect(
                crate::engine::direct::q31_approx::FixedQ31ApproxDirectConvolver::prepare_with(
                    taps,
                    tap,
                    crate::engine::direct::q31_approx::FixedQ31ApproxDirectConfig {
                        max_ir_len: taps,
                    },
                    workspace,
                )?,
            ),
            AutoEngine::FixedQ31Direct => Engine::Q31Direct(FixedQ31DirectConvolver::prepare_with(
                taps,
                tap,
                FixedQ31DirectConfig { max_ir_len: taps },
                workspace,
            )?),
            AutoEngine::FixedQ31Hybrid { block_size } => {
                Engine::Q31Hybrid(FixedQ31HybridConvolver::prepare_with(
                    taps,
                    tap,
                    FixedQ31HybridConfig {
                        head_len: block_size,
                        tail_block_size: block_size,
                        max_ir_len: taps,
                    },
                    workspace,
                )?)
            }
            _ => {
                let plan = optimize_in_i16_scratch(
                    taps,
                    hints.callback(),
                    auto_max_block(taps, AUTO_Q15_MAX_BLOCK, hints.callback()),
                    AUTO_Q15_MAX_FDL_STAGES,
                    &ESP32_C6_Q15_INTEGER_MODEL,
                    ClearancePolicy::Strategy2,
                    workspace,
                )?;
                Engine::Q31NonUniform(FixedQ31NonUniformConvolver::prepare_with(
                    taps, tap, plan, None, workspace,
                )?)
            }
        };
        Ok(Self::fixed(
            engine,
            engine_kind,
            taps,
            gain_shift,
            NumericDomain::FixedQ31,
        ))
    }

    fn fixed(
        engine: Engine<'a>,
        engine_kind: AutoEngine,
        taps: usize,
        gain_shift: u32,
        domain: NumericDomain,
    ) -> Self {
        Self {
            engine,
            info: AutoInfo {
                domain,
                engine: engine_kind,
                taps,
                latency_samples: 0,
                gain_shift: gain_shift.min(if domain == NumericDomain::FixedQ31 {
                    31
                } else {
                    15
                }),
                sample_rate: None,
            },
            conversion_saturations: 0,
        }
    }

    fn with_rate(mut self, rate: Option<u32>) -> Self {
        self.info.sample_rate = rate;
        self
    }

    /// Configuration chosen at preparation time.
    #[inline]
    pub const fn info(&self) -> AutoInfo {
        self.info
    }

    /// Output samples clipped by fixed-point saturation or I/O format conversion since
    /// preparation or [`Self::reset`].
    pub fn saturation_count(&self) -> u64 {
        let engine = match &self.engine {
            Engine::FixedDirect(c) => c.saturation_count(),
            Engine::FixedNonUniform(c) => c.saturation_count(),
            #[cfg(rtconv_q31)]
            Engine::Q31Direct(c) => c.saturation_count(),
            #[cfg(feature = "approx-q31-direct")]
            Engine::Q31ApproxDirect(c) => c.saturation_count(),
            #[cfg(rtconv_q31)]
            Engine::Q31Hybrid(c) => c.saturation_count(),
            #[cfg(rtconv_q31)]
            Engine::Q31NonUniform(c) => c.saturation_count(),
            #[cfg(not(rtconv_no_fpu))]
            _ => 0,
        };
        engine.saturating_add(self.conversion_saturations)
    }

    /// Clears all signal state (history, FDL rings, delay lines) keeping the filter.
    pub fn reset(&mut self) {
        match &mut self.engine {
            #[cfg(not(rtconv_no_fpu))]
            Engine::Direct(c) => c.reset(),
            #[cfg(not(rtconv_no_fpu))]
            Engine::Hybrid(c) => c.reset(),
            #[cfg(not(rtconv_no_fpu))]
            Engine::NonUniform(c) => c.reset(),
            Engine::FixedDirect(c) => c.reset(),
            Engine::FixedNonUniform(c) => c.reset(),
            #[cfg(rtconv_q31)]
            Engine::Q31Direct(c) => c.reset(),
            #[cfg(feature = "approx-q31-direct")]
            Engine::Q31ApproxDirect(c) => c.reset(),
            #[cfg(rtconv_q31)]
            Engine::Q31Hybrid(c) => c.reset(),
            #[cfg(rtconv_q31)]
            Engine::Q31NonUniform(c) => c.reset(),
        }
        self.conversion_saturations = 0;
    }

    fn check_len(input: usize, output: usize) -> Result<(), ConvError> {
        if input != output {
            return Err(ConvError::MismatchedBufferLength {
                expected: input,
                actual: output,
            });
        }
        Ok(())
    }

    #[inline]
    fn count_conversion(&mut self, sat: bool) {
        if sat {
            self.conversion_saturations = self.conversion_saturations.saturating_add(1);
        }
    }

    #[inline]
    fn apply_gain_q15(&mut self, block: &mut [i16]) {
        let s = self.info.gain_shift;
        if s == 0 {
            return;
        }
        for y in block.iter_mut() {
            let v = (*y as i32) << s;
            let c = v.clamp(i16::MIN as i32, i16::MAX as i32);
            if c != v {
                self.conversion_saturations = self.conversion_saturations.saturating_add(1);
            }
            *y = c as i16;
        }
    }

    /// `true` when the prepared engine is a Q1.31 engine.
    #[cfg(rtconv_q31)]
    #[inline]
    fn is_q31(&self) -> bool {
        #[cfg(feature = "approx-q31-direct")]
        if matches!(self.engine, Engine::Q31ApproxDirect(_)) {
            return true;
        }
        matches!(
            self.engine,
            Engine::Q31Direct(_) | Engine::Q31Hybrid(_) | Engine::Q31NonUniform(_)
        )
    }

    /// Processes `f32` samples (full scale `±1.0`), any block length.
    ///
    /// In the fixed-point domains samples are converted in short chunks on the stack with
    /// integer arithmetic only (bit-identical on every target): input `RNE(x * 2^15)` or
    /// `RNE(x * 2^31)` with saturation (NaN → `0`, clips counted in
    /// [`Self::saturation_count`]), output exactly `q / 2^15` or `RNE(q / 2^31)` to `f32`.
    pub fn process_f32(&mut self, input: &[f32], output: &mut [f32]) -> Result<(), ConvError> {
        Self::check_len(input.len(), output.len())?;
        #[cfg(not(rtconv_no_fpu))]
        match &mut self.engine {
            Engine::Direct(c) => return c.process_block(input, output),
            Engine::Hybrid(c) => return c.process_block(input, output),
            Engine::NonUniform(c) => return c.process_block(input, output),
            _ => {}
        }
        #[cfg(rtconv_q31)]
        if self.is_q31() {
            return self.process_f32_on_q31(input, output);
        }
        self.process_f32_on_q15(input, output)
    }

    /// `f32` I/O on the Q1.31 engines. Out of line so that the native paths do not carry its
    /// conversion buffers in their stack frame.
    #[cfg(rtconv_q31)]
    #[inline(never)]
    fn process_f32_on_q31(&mut self, input: &[f32], output: &mut [f32]) -> Result<(), ConvError> {
        let mut qi = [0i32; IO_CHUNK_Q31];
        let mut qo = [0i32; IO_CHUNK_Q31];
        for (xi, yo) in input
            .chunks(IO_CHUNK_Q31)
            .zip(output.chunks_mut(IO_CHUNK_Q31))
        {
            let n = xi.len();
            for (d, &x) in qi[..n].iter_mut().zip(xi) {
                let (q, sat) = f32_to_q31_rne(x, 0).unwrap_or((0, false));
                self.count_conversion(sat);
                *d = q;
            }
            self.process_q31_engine(&qi[..n], &mut qo[..n])?;
            for (d, &q) in yo.iter_mut().zip(&qo[..n]) {
                *d = q31_to_f32_rne(q);
            }
        }
        Ok(())
    }

    /// `f32` I/O on the Q1.15 engines (out of line, see [`Self::process_f32_on_q31`]).
    #[inline(never)]
    fn process_f32_on_q15(&mut self, input: &[f32], output: &mut [f32]) -> Result<(), ConvError> {
        let mut qi = [0i16; IO_CHUNK];
        let mut qo = [0i16; IO_CHUNK];
        for (xi, yo) in input.chunks(IO_CHUNK).zip(output.chunks_mut(IO_CHUNK)) {
            let n = xi.len();
            for (d, &s) in qi[..n].iter_mut().zip(xi) {
                let (q, sat) = f32_to_q15_rne_sat(s);
                self.count_conversion(sat);
                *d = q;
            }
            self.process_q15_engine(&qi[..n], &mut qo[..n])?;
            for (d, &q) in yo.iter_mut().zip(&qo[..n]) {
                *d = q15_to_f32_exact(q);
            }
        }
        Ok(())
    }

    /// Processes Q1.15 / 16-bit PCM samples (e.g. straight from I2S), any block length.
    ///
    /// In the `f32` domain samples are converted in chunks of 64 on the stack and the output is
    /// rounded to nearest with saturation; in the Q1.31 domain input is widened exactly
    /// (`x << 16`) and the output rounded to nearest even with saturation.
    pub fn process_i16(&mut self, input: &[i16], output: &mut [i16]) -> Result<(), ConvError> {
        Self::check_len(input.len(), output.len())?;
        #[cfg(rtconv_q31)]
        if self.is_q31() {
            return self.process_i16_on_q31(input, output);
        }
        #[cfg(rtconv_no_fpu)]
        {
            self.process_q15_engine(input, output)
        }
        #[cfg(not(rtconv_no_fpu))]
        {
            self.process_i16_any(input, output)
        }
    }

    /// `i16` I/O on the Q1.31 engines (out of line, see [`Self::process_f32_on_q31`]).
    #[cfg(rtconv_q31)]
    #[inline(never)]
    fn process_i16_on_q31(&mut self, input: &[i16], output: &mut [i16]) -> Result<(), ConvError> {
        let mut qi = [0i32; IO_CHUNK_Q31];
        let mut qo = [0i32; IO_CHUNK_Q31];
        for (xi, yo) in input
            .chunks(IO_CHUNK_Q31)
            .zip(output.chunks_mut(IO_CHUNK_Q31))
        {
            let n = xi.len();
            for (d, &x) in qi[..n].iter_mut().zip(xi) {
                *d = (x as i32) << 16;
            }
            self.process_q31_engine(&qi[..n], &mut qo[..n])?;
            for (d, &q) in yo.iter_mut().zip(&qo[..n]) {
                let (v, sat) = q31_to_q15_rne_sat(q);
                self.count_conversion(sat);
                *d = v;
            }
        }
        Ok(())
    }

    /// Processes Q1.31 / 24- or 32-bit PCM samples (e.g. a 24-bit ADC MSB-aligned in a 32-bit
    /// I2S slot), any block length.
    ///
    /// Native for the Q1.31 engines. In the Q1.15 domain the input is rounded to nearest even
    /// with saturation and the output widened exactly; in the `f32` domain the conversions are
    /// the integer ones of [`Self::process_f32`].
    pub fn process_i32(&mut self, input: &[i32], output: &mut [i32]) -> Result<(), ConvError> {
        Self::check_len(input.len(), output.len())?;
        #[cfg(rtconv_q31)]
        if self.is_q31() {
            return self.process_q31_engine(input, output);
        }
        self.process_i32_converted(input, output)
    }

    /// `i32` I/O on the `f32` or Q1.15 engines (out of line, see
    /// [`Self::process_f32_on_q31`]).
    #[inline(never)]
    fn process_i32_converted(
        &mut self,
        input: &[i32],
        output: &mut [i32],
    ) -> Result<(), ConvError> {
        #[cfg(not(rtconv_no_fpu))]
        if !matches!(
            self.engine,
            Engine::FixedDirect(_) | Engine::FixedNonUniform(_)
        ) {
            let mut fi = [0.0f32; IO_CHUNK_F32];
            let mut fo = [0.0f32; IO_CHUNK_F32];
            for (xi, yo) in input
                .chunks(IO_CHUNK_F32)
                .zip(output.chunks_mut(IO_CHUNK_F32))
            {
                let n = xi.len();
                for (d, &x) in fi[..n].iter_mut().zip(xi) {
                    *d = q31_to_f32_rne(x);
                }
                self.process_f32(&fi[..n], &mut fo[..n])?;
                for (d, &y) in yo.iter_mut().zip(&fo[..n]) {
                    let (q, sat) = f32_to_q31_rne(y, 0).unwrap_or((0, false));
                    self.count_conversion(sat);
                    *d = q;
                }
            }
            return Ok(());
        }
        let mut qi = [0i16; IO_CHUNK];
        let mut qo = [0i16; IO_CHUNK];
        for (xi, yo) in input.chunks(IO_CHUNK).zip(output.chunks_mut(IO_CHUNK)) {
            let n = xi.len();
            for (d, &x) in qi[..n].iter_mut().zip(xi) {
                let (v, sat) = q31_to_q15_rne_sat(x);
                self.count_conversion(sat);
                *d = v;
            }
            self.process_q15_engine(&qi[..n], &mut qo[..n])?;
            for (d, &q) in yo.iter_mut().zip(&qo[..n]) {
                *d = (q as i32) << 16;
            }
        }
        Ok(())
    }

    #[cfg(not(rtconv_no_fpu))]
    fn process_i16_any(&mut self, input: &[i16], output: &mut [i16]) -> Result<(), ConvError> {
        if matches!(
            self.engine,
            Engine::FixedDirect(_) | Engine::FixedNonUniform(_)
        ) {
            return self.process_q15_engine(input, output);
        }
        let mut fi = [0.0f32; IO_CHUNK];
        let mut fo = [0.0f32; IO_CHUNK];
        for (xi, yo) in input.chunks(IO_CHUNK).zip(output.chunks_mut(IO_CHUNK)) {
            let n = xi.len();
            for (d, &s) in fi[..n].iter_mut().zip(xi) {
                *d = crate::dsp::fixed::q15::q15_to_f32(s);
            }
            match &mut self.engine {
                Engine::Direct(c) => c.process_block(&fi[..n], &mut fo[..n])?,
                Engine::Hybrid(c) => c.process_block(&fi[..n], &mut fo[..n])?,
                Engine::NonUniform(c) => c.process_block(&fi[..n], &mut fo[..n])?,
                _ => unreachable_engine()?,
            }
            for (d, &y) in yo.iter_mut().zip(&fo[..n]) {
                let (q, sat) = f32_to_q15_sat(y);
                self.count_conversion(sat);
                *d = q;
            }
        }
        Ok(())
    }

    fn process_q15_engine(&mut self, input: &[i16], output: &mut [i16]) -> Result<(), ConvError> {
        match &mut self.engine {
            Engine::FixedDirect(c) => c.process_block(input, output)?,
            Engine::FixedNonUniform(c) => c.process_block(input, output)?,
            #[cfg(any(not(rtconv_no_fpu), rtconv_q31))]
            _ => return Err(ConvError::InvalidStateTransition),
        }
        self.apply_gain_q15(output);
        Ok(())
    }

    #[cfg(rtconv_q31)]
    fn process_q31_engine(&mut self, input: &[i32], output: &mut [i32]) -> Result<(), ConvError> {
        match &mut self.engine {
            Engine::Q31Direct(c) => c.process_block(input, output)?,
            #[cfg(feature = "approx-q31-direct")]
            Engine::Q31ApproxDirect(c) => c.process_block(input, output)?,
            Engine::Q31Hybrid(c) => c.process_block(input, output)?,
            Engine::Q31NonUniform(c) => c.process_block(input, output)?,
            _ => return Err(ConvError::InvalidStateTransition),
        }
        let s = self.info.gain_shift;
        if s > 0 {
            for y in output.iter_mut() {
                let v = (*y as i64) << s;
                let c = v.clamp(-(i32::MAX as i64), i32::MAX as i64);
                self.count_conversion(c != v);
                *y = c as i32;
            }
        }
        Ok(())
    }
}

/// `RNE(q / 2^16)` saturated to `i16` (Q1.31 → Q1.15).
#[inline]
fn q31_to_q15_rne_sat(q: i32) -> (i16, bool) {
    let r = crate::dsp::fixed::block_float::round_shift_even_i64(q as i64, 16);
    if r > i16::MAX as i64 {
        (i16::MAX, true)
    } else if r < i16::MIN as i64 {
        (i16::MIN, true)
    } else {
        (r as i16, false)
    }
}

/// Typed refusal for a domain/engine mismatch (cannot occur through the public API).
#[cfg(not(rtconv_no_fpu))]
#[inline]
fn unreachable_engine() -> Result<(), ConvError> {
    Err(ConvError::InvalidStateTransition)
}

/// Rounds `x * 32768` to nearest with saturation, reporting whether it clipped (NaN → 0).
/// Hardware-FPU path for `i16` I/O on the `f32` engines (unchanged behaviour).
#[cfg(not(rtconv_no_fpu))]
#[inline]
fn f32_to_q15_sat(x: f32) -> (i16, bool) {
    if x.is_nan() {
        return (0, false);
    }
    let s = x * 32768.0;
    let r = if s >= 0.0 { s + 0.5 } else { s - 0.5 };
    if r >= 32767.0 {
        (i16::MAX, r >= 32768.0)
    } else if r <= -32768.0 {
        (i16::MIN, r < -32769.0)
    } else {
        (r as i16, false)
    }
}

// ------------------------------------------------------------------------------------------
// Stereo
// ------------------------------------------------------------------------------------------

/// Two independent [`AutoConvolver`]s for a stereo FIR artifact (`L/R`), or the same mono FIR
/// applied to both channels (dual mono).
pub struct AutoStereoConvolver<'a> {
    left: AutoConvolver<'a>,
    right: AutoConvolver<'a>,
}

/// Workspace elements ([`NativeElem`]) for a stereo pair of up to `max_taps` taps per channel.
pub const fn stereo_workspace_len(max_taps: usize) -> usize {
    workspace_len(max_taps).saturating_mul(2)
}

/// [`stereo_workspace_len`] for the engines selected under `hints`.
pub const fn stereo_workspace_len_with(max_taps: usize, hints: &AutoHints) -> usize {
    workspace_len_with(max_taps, hints).saturating_mul(2)
}

impl<'a> AutoStereoConvolver<'a> {
    /// Prepares channels 0/1 of a stereo artifact, or channel 0 twice for a mono artifact.
    /// The workspace is split in two equal halves.
    pub fn from_artifact<E: AutoElem>(
        artifact: &FirArtifact<'_>,
        workspace: &'a mut [E],
    ) -> Result<Self, ConvError> {
        Self::from_artifact_with(artifact, workspace, &AutoHints::DEFAULT)
    }

    /// [`Self::from_artifact`] with environment hints ([`AutoHints`]); each channel gets half of
    /// the workspace, sized with [`stereo_workspace_len_with`].
    pub fn from_artifact_with<E: AutoElem>(
        artifact: &FirArtifact<'_>,
        workspace: &'a mut [E],
        hints: &AutoHints,
    ) -> Result<Self, ConvError> {
        let half = workspace.len() / 2;
        let (wl, wr) = workspace.split_at_mut(half);
        let right_ch = if artifact.channels() >= 2 { 1 } else { 0 };
        Ok(Self {
            left: AutoConvolver::from_artifact_with(artifact, 0, wl, hints)?,
            right: AutoConvolver::from_artifact_with(artifact, right_ch, wr, hints)?,
        })
    }

    /// Parses `bytes` and prepares a stereo pair (see [`Self::from_artifact`]).
    pub fn from_bytes<E: AutoElem>(
        bytes: &[u8],
        workspace: &'a mut [E],
    ) -> Result<Self, ConvError> {
        let artifact = FirArtifact::parse(bytes)?;
        Self::from_artifact(&artifact, workspace)
    }

    /// [`Self::from_bytes`] with environment hints ([`AutoHints`]).
    pub fn from_bytes_with<E: AutoElem>(
        bytes: &[u8],
        workspace: &'a mut [E],
        hints: &AutoHints,
    ) -> Result<Self, ConvError> {
        let artifact = FirArtifact::parse(bytes)?;
        Self::from_artifact_with(&artifact, workspace, hints)
    }

    /// Left channel convolver.
    pub fn left(&mut self) -> &mut AutoConvolver<'a> {
        &mut self.left
    }

    /// Right channel convolver.
    pub fn right(&mut self) -> &mut AutoConvolver<'a> {
        &mut self.right
    }

    /// Processes planar `f32` stereo blocks.
    pub fn process_f32(
        &mut self,
        in_l: &[f32],
        in_r: &[f32],
        out_l: &mut [f32],
        out_r: &mut [f32],
    ) -> Result<(), ConvError> {
        self.left.process_f32(in_l, out_l)?;
        self.right.process_f32(in_r, out_r)
    }

    /// Processes planar Q1.15 stereo blocks.
    pub fn process_i16(
        &mut self,
        in_l: &[i16],
        in_r: &[i16],
        out_l: &mut [i16],
        out_r: &mut [i16],
    ) -> Result<(), ConvError> {
        self.left.process_i16(in_l, out_l)?;
        self.right.process_i16(in_r, out_r)
    }

    /// Processes planar Q1.31 / 24- or 32-bit stereo blocks (native for the Q1.31 engines, see
    /// [`AutoConvolver::process_i32`]).
    pub fn process_i32(
        &mut self,
        in_l: &[i32],
        in_r: &[i32],
        out_l: &mut [i32],
        out_r: &mut [i32],
    ) -> Result<(), ConvError> {
        self.left.process_i32(in_l, out_l)?;
        self.right.process_i32(in_r, out_r)
    }

    /// Processes interleaved `L R L R ...` Q1.31 frames in place (32-bit I2S slots, e.g. a
    /// 24-bit codec MSB-aligned). Native for the Q1.31 engines, converted as
    /// [`AutoConvolver::process_i32`] elsewhere.
    ///
    /// Each chunk is processed one channel at a time through two short stack buffers: the left
    /// outputs are written back before the right inputs are read, which only touches the
    /// right slots afterwards.
    #[cfg(rtconv_q31)]
    pub fn process_interleaved_i32(&mut self, frames: &mut [i32]) -> Result<(), ConvError> {
        if !frames.len().is_multiple_of(2) {
            return Err(ConvError::MismatchedBufferLength {
                expected: frames.len() + 1,
                actual: frames.len(),
            });
        }
        let mut x = [0i32; IO_CHUNK_Q31];
        let mut y = [0i32; IO_CHUNK_Q31];
        // `[L, R]` frames; the remainder is empty because the length was checked to be even.
        let (pairs, _) = frames.as_chunks_mut::<2>();
        for chunk in pairs.chunks_mut(IO_CHUNK_Q31) {
            let n = chunk.len();
            for (offset, conv) in [(0, &mut self.left), (1, &mut self.right)] {
                for (d, frame) in x[..n].iter_mut().zip(chunk.iter()) {
                    *d = frame[offset];
                }
                conv.process_i32(&x[..n], &mut y[..n])?;
                for (frame, &v) in chunk.iter_mut().zip(&y[..n]) {
                    frame[offset] = v;
                }
            }
        }
        Ok(())
    }

    /// Processes interleaved `L R L R ...` Q1.15 frames (typical I2S DMA layout) in place.
    pub fn process_interleaved_i16(&mut self, frames: &mut [i16]) -> Result<(), ConvError> {
        if !frames.len().is_multiple_of(2) {
            return Err(ConvError::MismatchedBufferLength {
                expected: frames.len() + 1,
                actual: frames.len(),
            });
        }
        let mut l = [0i16; IO_CHUNK];
        let mut r = [0i16; IO_CHUNK];
        let mut lo = [0i16; IO_CHUNK];
        let mut ro = [0i16; IO_CHUNK];
        for chunk in frames.chunks_mut(2 * IO_CHUNK) {
            let n = chunk.len() / 2;
            for i in 0..n {
                l[i] = chunk[2 * i];
                r[i] = chunk[2 * i + 1];
            }
            self.left.process_i16(&l[..n], &mut lo[..n])?;
            self.right.process_i16(&r[..n], &mut ro[..n])?;
            for i in 0..n {
                chunk[2 * i] = lo[i];
                chunk[2 * i + 1] = ro[i];
            }
        }
        Ok(())
    }

    /// Resets both channels.
    pub fn reset(&mut self) {
        self.left.reset();
        self.right.reset();
    }
}
