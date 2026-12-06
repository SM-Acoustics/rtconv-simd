// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! Zero-configuration convolution: load a FIR artifact, get the right engine.
//!
//! [`Convolver`] operates exclusively in the two professional numeric domains (`f32` and
//! `Q1.31` / BFP-32) and picks, at `prepare` time and without any user tuning:
//!
//! 1. **Numeric domain** from the workspace element type. [`NativeElem`] resolves at compile
//!    time to `f32` on targets with a hardware FPU (x86/x86-64, AArch64, WASM, ARM `eabihf`,
//!    RISC-V with the `F` extension such as ESP32-P4 `riscv32imafc`) and to `i32` (Q1.31 with
//!    32-bit-mantissa block-floating-point FFTs) on FPU-less targets (RISC-V without `F` such
//!    as ESP32-C6 `riscv32imac`, soft-float ARM such as Cortex-M0/M3, AVR, MSP430); see
//!    [`HAS_HARDWARE_FPU`]. Passing an explicit `&mut [f32]` or `&mut [i32]` workspace overrides
//!    the choice where that domain is compiled. Legacy Q1.15 engines (`Q15*`) remain
//!    available for explicit manual use behind the opt-in `q15` / `q15-fft` /
//!    `q15-nonuniform` features and are never compiled or selected by `auto`.
//! 2. **Engine and partition size** from the IR length and the environment, with an engine-level
//!    cost model per target ([`SelectionProfile`], built on the kernel tables of
//!    [`CostModel`](crate::plan::CostModel), Wefers 2015 / García 2002). Each candidate gets a predicted **mean** cost
//!    and a predicted **worst callback**; the objective ([`Objective`]) is by default the
//!    worst callback, the quantity a real-time deadline depends on. Inputs: the filter length,
//!    the numeric domain, the compilation target (its profile), and, optionally,
//!    [`Hints`] (callback length, objective, stream sample rate). The constants of each
//!    profile were fitted to measurements and carry a [`Provenance`]; nothing here is a claim
//!    about a CPU that was not measured.
//!    - `f32`: chooses among [`DirectConvolver`](crate::DirectConvolver), zero-latency
//!      [`HybridConvolver`](crate::HybridConvolver) with tail spreading (`B ∈ {32..=8192}`), and
//!      cost-optimized
//!      [`NonUniformConvolver`](crate::engine::nonuniform::NonUniformConvolver) (Viterbi DP under
//!      [`ClearancePolicy::Strategy2`](crate::plan::optimizer::ClearancePolicy::Strategy2), running zero-alloc in the caller workspace). On the
//!      measured host the hybrid wins up to tens of thousands of taps in the worst callback; the
//!      non-uniform engine wins the mean earlier but concentrates its transforms.
//!    - `Q1.31`: chooses among `Q31DirectConvolver` (with FIR Type I folding where faster;
//!      or opt-in `Q31ApproxDirectConvolver` under `q31-approx-direct` for Type I filters up
//!      to [`Q31_DIRECT_MAX_TAPS`] taps), zero-latency `Q31HybridConvolver` (burst tail),
//!      and cost-optimized `Q31NonUniformConvolver` (`B <= 1024 / N2048`) planned with an
//!      exact integer Viterbi DP inside the caller workspace.
//! 3. **Gain headroom** for Q1.31: filters whose peak tap exceeds `1.0` are scaled by `2^-s`
//!    on load and the output is scaled back by `2^s` with symmetric saturation (telemetry in
//!    [`Convolver::saturation_count`]).
//!
//! ## Q1.31 domain (native without an FPU; feature `q31` or `auto-q31` elsewhere)
//! An `i32` workspace (`NativeElem = i32` on FPU-less targets and under `auto-q31`) selects
//! the Q1.31 engines for 24/32-bit audio, chosen by the cost model of the target (measured on the
//! ESP32-C6, `hardware/esp32c6-embassy/measurements/`): `Q31DirectConvolver` for short
//! filters (about 230 taps; FIR Type I folding for symmetric linear-phase filters, except on
//! `riscv32` where it is slower), `Q31HybridConvolver` for medium ones (its block equals
//! the callback length: a longer block would run its whole tail step in one callback), and
//! `Q31NonUniformConvolver` planned by the integer planner beyond (about 4,400 taps at
//! 64-sample callbacks, earlier for 32). The opt-in
//! feature `q31-approx-direct` makes the direct path run the approximate, **not bit-exact**
//! `Q31ApproxDirectConvolver` for the filters it accepts (odd length, exactly
//! even-symmetric, sum of magnitudes below about 4.0); [`Convolver::info`] then reports
//! [`SelectedEngine::Q31ApproxDirect`]. Every other filter, and every build without the
//! feature, keeps the exact engines. Same zero latency, gain headroom and single-workspace model;
//! [`Convolver::process_i32`] is the native I/O, while [`Convolver::process_i16`] and
//! [`Convolver::process_f32`] convert at the boundary with integer arithmetic.
//!
//! ## FPU-less builds (`cfg(rtconv_no_fpu)`, or the `auto-q31` feature)
//! The `f32` engines are **not part of** [`Convolver`] there: the engine enum only holds
//! the Q1.31 family, `f32` workspaces are not accepted ([`AutoElem`] is implemented for `i32`
//! only), and [`Convolver::prepare_f32`] quantizes the taps to Q1.31 from their IEEE bit
//! patterns (round to nearest even, exact headroom shift) and prepares the native Q1.31 engines.
//! `f32` I/O ([`Convolver::process_f32`]) is converted with integer arithmetic. Nothing in
//! the automatic layer then executes a floating-point operation, so no soft-float routine, `f32`
//! FFT or twiddle ROM is linked. The explicit `f32` engines
//! ([`DirectConvolver`](crate::DirectConvolver), [`HybridConvolver`](crate::HybridConvolver),
//! [`NonUniformConvolver`](crate::engine::nonuniform::NonUniformConvolver)) stay public for deliberate soft-float
//! use.
//!
//! Every engine has **zero algorithmic latency**; all memory comes from one caller workspace
//! whose size is a `const fn` ([`workspace_len`]), so it can be a `static` array:
//!
//! ```
//! use rtconv_simd::auto::{Convolver, Workspace, workspace_len};
//!
//! // Typically `include_bytes!("filter.wav")` exported by rePhase (WAV, raw `.bin` or text).
//! let bytes: &[u8] = b"0.5\n0.25\n-0.125\n";
//! let mut ws = Workspace::<{ workspace_len(1024) }>::new();
//! let mut conv = Convolver::from_bytes(bytes, 0, ws.as_mut_slice()).unwrap();
//! let input = [1.0f32, 0.0, 0.0, 0.0];
//! let mut output = [0.0f32; 4];
//! conv.process_f32(&input, &mut output).unwrap();
//! assert!((output[1] - 0.25).abs() < 1e-3);
//! ```

// Links to the `f32` engines use explicit `crate::` targets because FPU-less builds do not
// import those types into this module; with an FPU the same links are merely redundant.
#![cfg_attr(not(rtconv_no_fpu), allow(rustdoc::redundant_explicit_links))]

mod convolver;
mod crossover;
mod elem;
mod in_place;
mod process;
mod select;
mod stereo;
mod workspace;

pub use convolver::{Convolver, ConvolverInfo};
pub use crossover::crossover_from_fir;
pub use elem::AutoElem;
pub use select::{
    COST_SCALE, Cost, DEFAULT_CALLBACK_LEN, EngineCosts, Hints, KernelCosts, MAX_CALLBACK_LEN,
    Objective, Provenance, SelectionProfile,
};
pub use stereo::{StereoConvolver, stereo_workspace_len, stereo_workspace_len_with};
pub use workspace::{
    AUTO_MAX_TAPS, Domain, HAS_HARDWARE_FPU, NATIVE_DOMAIN, NativeElem, Q31_DIRECT_MAX_TAPS,
    SelectedEngine, Workspace, engine_len_f32, engine_len_f32_with, engine_len_q31,
    engine_len_q31_with, select_f32, select_f32_with, select_q31, select_q31_with, workspace_len,
    workspace_len_f32, workspace_len_f32_with, workspace_len_q31, workspace_len_q31_with,
    workspace_len_with,
};

/// Conversion chunk of `i16` I/O on `f32` engines and interleaved `i16` stereo.
pub(super) const IO_CHUNK: usize = 64;

/// Conversion chunk for non-native I/O on Q1.31 engines and interleaved Q1.31 stereo
/// (two 32-byte stack buffers): keeps wrapper + deepest Q1.31 engine under 512 B on RV32.
#[cfg(rtconv_q31)]
pub(super) const IO_CHUNK_Q31: usize = 8;

/// Conversion chunk of `i32` I/O on `f32` engines (128-byte stack buffer).
#[cfg(not(rtconv_no_fpu))]
pub(super) const IO_CHUNK_F32: usize = 32;

/// `RNE(q / 2^16)` saturated to `i16` (Q1.31 → Q1.15).
#[cfg(rtconv_q31)]
#[inline]
pub(super) fn q31_to_q15_rne_sat(q: i32) -> (i16, bool) {
    let r = crate::dsp::fixed::round_shift_even_i64(q as i64, 16);
    if r > i16::MAX as i64 {
        (i16::MAX, true)
    } else if r < i16::MIN as i64 {
        (i16::MIN, true)
    } else {
        (r as i16, false)
    }
}

/// Rounds `x * 32768` to nearest with saturation, reporting whether it clipped (NaN → 0).
/// Hardware-FPU path for `i16` I/O on the `f32` engines.
#[cfg(not(rtconv_no_fpu))]
#[inline]
pub(super) fn f32_to_q15_sat(x: f32) -> (i16, bool) {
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
