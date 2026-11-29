// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics) and contributors
// SPDX-License-Identifier: MPL-2.0

//! Deterministic integer-only scenarios shared by the ESP32-C6 firmware and the host test
//! `tests/esp32c6_device_scenarios.rs`.
//!
//! Every scenario synthesizes its filter and stimulus with integer arithmetic, runs a public
//! `rtconv-simd` engine block by block and folds the output into an FNV-1a 64-bit hash. The
//! host test pins the hashes in [`EXPECTED`]; the firmware recomputes them on the silicon, so a
//! match proves the device executes bit-identically to the host (32-bit `usize`, RV32IMAC
//! code generation, no FPU) and a mismatch is reported as a failure.
//!
//! The optional [`Clock`] times every block call; the host passes [`NoClock`].

use rtconv_simd::auto::{AutoConvolver, AutoEngine};
use rtconv_simd::{
    ConvError, FixedQ15NonUniformConvolver, FixedQ31ApproxDirectConfig,
    FixedQ31ApproxDirectConvolver, FixedQ31DirectConfig, FixedQ31DirectConvolver,
    FixedQ31NonUniformConvolver, preset_esp32_c6_q15,
};

/// Samples per processing block (`1.333 ms` at 48 kHz).
pub const BLOCK: usize = 64;
/// Blocks per scenario (covers every time-distributed FFT/CMAC/IFFT slot of the 2,048-tap
/// plans several times).
pub const BLOCKS: usize = 96;
/// Taps of the long rePhase-style IR.
pub const LONG_TAPS: usize = 2048;
/// Taps of the medium IR (stereo and case B).
pub const MEDIUM_TAPS: usize = 1024;
/// Taps of the linear-phase crossover (case A).
pub const XOVER_TAPS: usize = 255;
/// Bytes of a mono 32-bit PCM WAV artifact of `taps` taps.
pub const fn wav_bytes(taps: usize) -> usize {
    44 + 4 * taps
}

/// Microsecond (or tick) source for block timing.
pub trait Clock {
    /// Monotonic time in microseconds.
    fn now_us(&self) -> u64;
}

/// Clock of the host test: no timing (unused by the firmware).
#[allow(dead_code)]
pub struct NoClock;
impl Clock for NoClock {
    fn now_us(&self) -> u64 {
        0
    }
}

/// Outcome of one scenario.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Outcome {
    /// FNV-1a 64 of every output sample (little-endian bytes, in order).
    pub hash: u64,
    /// Worst block time in microseconds.
    pub max_us: u64,
    /// Total time of all blocks in microseconds.
    pub total_us: u64,
    /// Output samples that saturated or engine-reported saturations.
    pub saturations: u64,
}

/// FNV-1a 64-bit.
#[derive(Clone, Copy)]
pub struct Fnv(u64);
impl Fnv {
    pub const fn new() -> Self {
        Self(0xcbf2_9ce4_8422_2325)
    }
    pub fn bytes(&mut self, b: &[u8]) {
        for &x in b {
            self.0 ^= x as u64;
            self.0 = self.0.wrapping_mul(0x0000_0100_0000_01b3);
        }
    }
    pub fn i32s(&mut self, v: &[i32]) {
        for x in v {
            self.bytes(&x.to_le_bytes());
        }
    }
    pub fn i16s(&mut self, v: &[i16]) {
        for x in v {
            self.bytes(&x.to_le_bytes());
        }
    }
    pub const fn finish(self) -> u64 {
        self.0
    }
}

impl Default for Fnv {
    fn default() -> Self {
        Self::new()
    }
}

/// xorshift32 noise in Q1.31, about −6 dBFS peak.
pub struct Noise(u32);
impl Noise {
    pub const fn new(seed: u32) -> Self {
        Self(seed)
    }
    pub fn next_q31(&mut self) -> i32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 17;
        self.0 ^= self.0 << 5;
        (self.0 as i32) >> 1
    }
}

/// Triangular linear-phase low-pass, 255 taps, `h[k] = h[254 − k] = (k + 1)·2^17` for
/// `k <= 127`: Type I symmetric, `Σ h = 2^31` (`‖h‖₁ = 1`).
pub fn type1_tap(k: usize) -> i32 {
    let j = if k <= 127 { k } else { 254 - k };
    ((j as i32) + 1) << 17
}

/// Centred peak (0.5) plus decaying pseudo-random tails, `‖h‖₁ < 0.9` (integer only).
pub fn rephase_tap(len: usize, k: usize) -> i32 {
    let mid = len / 2;
    if k == mid {
        return 1 << 30;
    }
    let d = k.abs_diff(mid) as u32;
    let mut s = (k as u32).wrapping_mul(0x9E37_79B9) ^ 0x5bd1_e995;
    s ^= s >> 15;
    let r = (s as i32) >> 8; // ±2^23 ≈ ±0.0039
    r >> (d * 12 / mid as u32).min(30)
}

/// Writes a mono 48 kHz 32-bit PCM WAV artifact holding `rephase_tap(taps, k)` into `out`
/// (`out.len() == wav_bytes(taps)`), as a rePhase export would arrive in flash.
pub fn write_rephase_wav(taps: usize, out: &mut [u8]) {
    write_wav(taps, out, |k| rephase_tap(taps, k));
}

/// Same artifact format holding the 255 taps of [`type1_tap`] (the Type I crossover).
#[allow(dead_code)]
pub fn write_type1_wav(out: &mut [u8]) {
    write_wav(XOVER_TAPS, out, type1_tap);
}

fn write_wav(taps: usize, out: &mut [u8], tap: impl Fn(usize) -> i32) {
    let data = 4 * taps as u32;
    let mut h = [0u8; 44];
    h[0..4].copy_from_slice(b"RIFF");
    h[4..8].copy_from_slice(&(36 + data).to_le_bytes());
    h[8..12].copy_from_slice(b"WAVE");
    h[12..16].copy_from_slice(b"fmt ");
    h[16..20].copy_from_slice(&16u32.to_le_bytes());
    h[20..22].copy_from_slice(&1u16.to_le_bytes()); // WAVE_FORMAT_PCM
    h[22..24].copy_from_slice(&1u16.to_le_bytes()); // mono
    h[24..28].copy_from_slice(&48_000u32.to_le_bytes());
    h[28..32].copy_from_slice(&(48_000u32 * 4).to_le_bytes());
    h[32..34].copy_from_slice(&4u16.to_le_bytes());
    h[34..36].copy_from_slice(&32u16.to_le_bytes());
    h[36..40].copy_from_slice(b"data");
    h[40..44].copy_from_slice(&data.to_le_bytes());
    out[..44].copy_from_slice(&h);
    for (k, sample) in out[44..].as_chunks_mut::<4>().0.iter_mut().enumerate() {
        *sample = tap(k).to_le_bytes();
    }
}

/// Runs `BLOCKS` blocks of noise through `f` (Q1.31 in, Q1.31 out), hashing and timing.
pub fn drive_q31<C: Clock>(
    clock: &C,
    seed: u32,
    mut f: impl FnMut(&[i32], &mut [i32]) -> Result<(), ConvError>,
) -> Result<Outcome, ConvError> {
    let mut noise = Noise::new(seed);
    let mut x = [0i32; BLOCK];
    let mut y = [0i32; BLOCK];
    let mut fnv = Fnv::new();
    let mut out = Outcome::default();
    for _ in 0..BLOCKS {
        for v in x.iter_mut() {
            *v = noise.next_q31();
        }
        let t0 = clock.now_us();
        f(&x, &mut y)?;
        let dt = clock.now_us().wrapping_sub(t0);
        out.max_us = out.max_us.max(dt);
        out.total_us += dt;
        out.saturations += y
            .iter()
            .filter(|v| v.unsigned_abs() >= i32::MAX as u32)
            .count() as u64;
        fnv.i32s(&y);
    }
    out.hash = fnv.finish();
    Ok(out)
}

/// Runs `BLOCKS` blocks of noise (Q1.31 noise rounded down to Q1.15) through `f`.
pub fn drive_q15<C: Clock>(
    clock: &C,
    seed: u32,
    mut f: impl FnMut(&[i16], &mut [i16]) -> Result<(), ConvError>,
) -> Result<Outcome, ConvError> {
    let mut noise = Noise::new(seed);
    let mut x = [0i16; BLOCK];
    let mut y = [0i16; BLOCK];
    let mut fnv = Fnv::new();
    let mut out = Outcome::default();
    for _ in 0..BLOCKS {
        for v in x.iter_mut() {
            *v = (noise.next_q31() >> 16) as i16;
        }
        let t0 = clock.now_us();
        f(&x, &mut y)?;
        let dt = clock.now_us().wrapping_sub(t0);
        out.max_us = out.max_us.max(dt);
        out.total_us += dt;
        out.saturations += y
            .iter()
            .filter(|v| v.unsigned_abs() >= i16::MAX as u16)
            .count() as u64;
        fnv.i16s(&y);
    }
    out.hash = fnv.finish();
    Ok(out)
}

/// Scenario identifiers, in execution order.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Scenario {
    /// `AutoConvolver` from a 2,048-tap PCM32 WAV, `i32` workspace (FPU-less default domain),
    /// `process_i32`.
    AutoQ31Long,
    /// Same artifact, `i16` workspace (compact Q1.15 profile), `process_i16`.
    AutoQ15Long,
    /// Case A: 255-tap Type I in `FixedQ31DirectConvolver`, folded.
    XoverQ31Folded,
    /// Case A: same filter, unfolded (must hash identically to the folded run).
    XoverQ31Unfolded,
    /// Case B: 1,024 taps, `FixedQ31NonUniformConvolver`, `preset_esp32_c6_q15(1024, 64)`.
    NupcQ31Medium,
    /// Case B: 1,024 taps, `FixedQ15NonUniformConvolver`, same plan.
    NupcQ15Medium,
    /// Case B: 2,048 taps, Q1.31.
    NupcQ31Long,
    /// Case B: 2,048 taps, Q1.15.
    NupcQ15Long,
}

/// All scenarios in execution order.
pub const SCENARIOS: [Scenario; 8] = [
    Scenario::AutoQ31Long,
    Scenario::AutoQ15Long,
    Scenario::XoverQ31Folded,
    Scenario::XoverQ31Unfolded,
    Scenario::NupcQ31Medium,
    Scenario::NupcQ15Medium,
    Scenario::NupcQ31Long,
    Scenario::NupcQ15Long,
];

impl Scenario {
    /// Short label for reports.
    pub const fn label(self) -> &'static str {
        match self {
            Self::AutoQ31Long => "auto_q31_2048_i32",
            Self::AutoQ15Long => "auto_q15_2048_i16",
            Self::XoverQ31Folded => "xover_q31_255_folded",
            Self::XoverQ31Unfolded => "xover_q31_255_unfolded",
            Self::NupcQ31Medium => "nupc_q31_1024",
            Self::NupcQ15Medium => "nupc_q15_1024",
            Self::NupcQ31Long => "nupc_q31_2048",
            Self::NupcQ15Long => "nupc_q15_2048",
        }
    }

    const fn seed(self) -> u32 {
        0x1234_5678 ^ (self as u32).wrapping_mul(0x9E37_79B9)
    }
}

/// Words of the shared `i32` workspace: the largest Q1.31 need of any scenario.
pub const WS_I32_WORDS: usize = max(
    rtconv_simd::auto::workspace_len_q31(LONG_TAPS),
    2 * rtconv_simd::auto::workspace_len_q31(MEDIUM_TAPS),
);
/// Words of the shared `i16` workspace: the largest Q1.15 need of any scenario.
pub const WS_I16_WORDS: usize = rtconv_simd::auto::workspace_len_q15(LONG_TAPS);

const fn max(a: usize, b: usize) -> usize {
    if a > b { a } else { b }
}

/// Runs `scenario` with the shared workspaces; `wav` must hold `wav_bytes(LONG_TAPS)` bytes.
pub fn run<C: Clock>(
    scenario: Scenario,
    clock: &C,
    wav: &mut [u8],
    ws32: &mut [i32],
    ws16: &mut [i16],
) -> Result<Outcome, ConvError> {
    let seed = scenario.seed();
    match scenario {
        Scenario::AutoQ31Long => {
            write_rephase_wav(LONG_TAPS, wav);
            let mut c = AutoConvolver::from_bytes(wav, 0, ws32)?;
            // 2,048 taps at 64-sample blocks: the cost model of the C6 (measured) picks the
            // hybrid with `B = 64` (346k cycles per block against the NUPC's 462k).
            if c.info().engine != (AutoEngine::FixedQ31Hybrid { block_size: 64 }) {
                return Err(ConvError::InvalidStateTransition);
            }
            let mut out = drive_q31(clock, seed, |x, y| c.process_i32(x, y))?;
            out.saturations += c.saturation_count();
            Ok(out)
        }
        Scenario::AutoQ15Long => {
            write_rephase_wav(LONG_TAPS, wav);
            let mut c = AutoConvolver::from_bytes(wav, 0, ws16)?;
            if c.info().engine != AutoEngine::FixedNonUniform {
                return Err(ConvError::InvalidStateTransition);
            }
            let mut out = drive_q15(clock, seed, |x, y| c.process_i16(x, y))?;
            out.saturations += c.saturation_count();
            Ok(out)
        }
        Scenario::XoverQ31Folded | Scenario::XoverQ31Unfolded => {
            let cfg = FixedQ31DirectConfig {
                max_ir_len: XOVER_TAPS,
            };
            // Same seed for both runs: folded and unfolded must produce identical output.
            let seed = Scenario::XoverQ31Folded.seed();
            let (ir, ws) = ws32.split_at_mut(XOVER_TAPS);
            for (k, h) in ir.iter_mut().enumerate() {
                *h = type1_tap(k);
            }
            let mut c = if scenario == Scenario::XoverQ31Folded {
                FixedQ31DirectConvolver::prepare_folded(ir, cfg, ws)?
            } else {
                FixedQ31DirectConvolver::prepare_unfolded(ir, cfg, ws)?
            };
            let mut out = drive_q31(clock, seed, |x, y| c.process_block(x, y))?;
            out.saturations += c.saturation_count();
            Ok(out)
        }
        Scenario::NupcQ31Medium | Scenario::NupcQ31Long => {
            let len = if scenario == Scenario::NupcQ31Medium {
                MEDIUM_TAPS
            } else {
                LONG_TAPS
            };
            let plan = preset_esp32_c6_q15(len, BLOCK)?;
            let mut c = FixedQ31NonUniformConvolver::prepare_with(
                len,
                |k| rephase_tap(len, k),
                plan,
                None,
                ws32,
            )?;
            let mut out = drive_q31(clock, seed, |x, y| c.process_block(x, y))?;
            out.saturations += c.saturation_count();
            Ok(out)
        }
        Scenario::NupcQ15Medium | Scenario::NupcQ15Long => {
            let len = if scenario == Scenario::NupcQ15Medium {
                MEDIUM_TAPS
            } else {
                LONG_TAPS
            };
            let plan = preset_esp32_c6_q15(len, BLOCK)?;
            let mut c = FixedQ15NonUniformConvolver::prepare_q31_with(
                len,
                |k| rephase_tap(len, k),
                plan,
                None,
                ws16,
            )?;
            let mut out = drive_q15(clock, seed, |x, y| c.process_block(x, y))?;
            out.saturations += c.saturation_count();
            Ok(out)
        }
    }
}

/// Runs the opt-in approximate engine on the 255-tap Type I crossover, with the same filter and
/// noise as [`Scenario::XoverQ31Folded`]. Its output is **not** expected to equal the exact
/// engine's; its own hash is pinned in [`EXPECTED_APPROX`] and must be reproduced bit for bit
/// on the device (the engine is deterministic integer code).
pub fn run_approx<C: Clock>(clock: &C, ws32: &mut [i32]) -> Result<Outcome, ConvError> {
    let (ir, ws) = ws32.split_at_mut(XOVER_TAPS);
    for (k, h) in ir.iter_mut().enumerate() {
        *h = type1_tap(k);
    }
    let cfg = FixedQ31ApproxDirectConfig {
        max_ir_len: XOVER_TAPS,
    };
    let mut c = FixedQ31ApproxDirectConvolver::prepare(ir, cfg, ws)?;
    let mut out = drive_q31(clock, Scenario::XoverQ31Folded.seed(), |x, y| {
        c.process_block(x, y)
    })?;
    out.saturations += c.saturation_count();
    Ok(out)
}

/// The same crossover through `AutoConvolver::from_bytes` with the `approx-q31-direct` feature:
/// a 255-tap Type I WAV artifact must make the automatic layer pick the approximate engine
/// (the production dispatch path), with the same filter and noise as [`run_approx`]. The artifact loader applies no gain shift to it, so the output hash must equal
/// [`EXPECTED_APPROX`].
#[cfg(feature = "approx-q31-direct")]
#[allow(dead_code)]
pub fn run_auto_approx<C: Clock>(
    clock: &C,
    wav: &mut [u8],
    ws32: &mut [i32],
) -> Result<Outcome, ConvError> {
    let bytes = &mut wav[..wav_bytes(XOVER_TAPS)];
    write_type1_wav(bytes);
    let mut c = AutoConvolver::from_bytes(bytes, 0, ws32)?;
    if c.info().engine != AutoEngine::FixedQ31ApproxDirect {
        return Err(ConvError::InvalidStateTransition);
    }
    let mut out = drive_q31(clock, Scenario::XoverQ31Folded.seed(), |x, y| {
        c.process_i32(x, y)
    })?;
    out.saturations += c.saturation_count();
    Ok(out)
}

/// Pinned hash of [`run_approx`] (computed on the host).
pub const EXPECTED_APPROX: u64 = 0xef9a_5399_0c2b_e59b;

/// Output hashes computed on the host (`tests/esp32c6_device_scenarios.rs` asserts them), in
/// the order of [`SCENARIOS`]. The device must reproduce every one.
pub const EXPECTED: [u64; 8] = [
    0xd5a049248c1516a2, // auto_q31_2048_i32 (FixedQ31Hybrid B = 64, selected by the C6 cost model)
    0x66954853c73d3a85, // auto_q15_2048_i16
    0xdb93a6d007741614, // xover_q31_255_folded
    0xdb93a6d007741614, // xover_q31_255_unfolded (identical by construction)
    0x7ede4d4e3bc3f867, // nupc_q31_1024
    0xdc3424b3af20b20e, // nupc_q15_1024
    0xa632d2bb678a3620, // nupc_q31_2048
    0x27e4a69f6956b421, // nupc_q15_2048
];
