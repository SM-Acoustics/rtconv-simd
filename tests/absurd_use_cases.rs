// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! Absurd, hostile and degenerate uses of the public API (the adversarial "what if" list).
//!
//! Each test pins what the crate does with an input no sane caller sends: lengths near
//! `usize::MAX`, empty and all-zero filters, non-finite filters and *input*, subnormal storms,
//! hostile file bytes, calls after an error. The contract it verifies is the one in
//! `docs/REALTIME_CONTRACT.md`: typed errors instead of panics, no wrapped sizes, no silent
//! corruption, and the documented, bounded behavior where the engine trusts its input (a
//! non-finite sample poisons the output for a bounded number of blocks and then heals).
//! They run in debug builds too (the MSRV job), where integer overflow panics.

#![cfg(feature = "auto")]

use rtconv_simd::auto::{
    AUTO_MAX_TAPS, Convolver, Hints, NativeElem, engine_len_f32, engine_len_f32_with,
    engine_len_q31, select_f32, select_f32_with, select_q31, stereo_workspace_len, workspace_len,
    workspace_len_f32, workspace_len_q31,
};
use rtconv_simd::fft::{Backend, RtFft};
use rtconv_simd::{
    ConvError, DirectConfig, DirectConvolver, Fir, FirError, HybridConfig, HybridConvolver,
    UniformConfig, UniformConvolver,
};

struct Rng(u64);
impl Rng {
    fn next_u32(&mut self) -> u32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 32) as u32
    }
    fn next_f32(&mut self) -> f32 {
        (self.next_u32() >> 8) as f32 / (1u32 << 24) as f32 - 0.5
    }
}

fn backend() -> Backend {
    Backend::detect_or_baseline()
}

/// A `DirectConvolver` for `ir` in the workspace `ws` (sized here).
fn direct<'a>(ir: &[f32], ws: &'a mut Vec<f32>) -> Result<DirectConvolver<'a>, ConvError> {
    let cfg = DirectConfig {
        max_ir_len: ir.len().max(1),
    };
    ws.resize(DirectConvolver::memory_requirements(cfg)?.total_f32, 0.0);
    DirectConvolver::prepare(ir, cfg, ws.as_mut_slice(), backend())
}

// ---------------------------------------------------------------------------------------------
// Sizes and configurations
// ---------------------------------------------------------------------------------------------

/// Every `const fn` sizing and selection function accepts any `usize` without panicking (in
/// debug builds integer overflow panics) and without wrapping: above `AUTO_MAX_TAPS` the sizes
/// are `usize::MAX`, so a `static` array fails to compile and `vec![0; n]` fails instead of
/// allocating a wrapped, tiny buffer.
#[test]
fn sizing_and_selection_never_overflow_on_absurd_lengths() {
    let hints = [
        Hints::DEFAULT,
        Hints::DEFAULT.with_callback_len(1),
        Hints::DEFAULT.with_callback_len(8192),
    ];
    let lengths = [
        0usize,
        1,
        2,
        127,
        AUTO_MAX_TAPS,
        AUTO_MAX_TAPS + 1,
        1 << 32,
        1 << 40,
        usize::MAX / 2,
        usize::MAX,
    ];
    let mut previous = 0usize;
    for &taps in &lengths {
        let _ = (select_f32(taps), select_q31(taps));
        for h in &hints {
            let _ = select_f32_with(taps, h);
            let a = engine_len_f32_with(taps, h);
            if taps > AUTO_MAX_TAPS {
                assert_eq!(a, usize::MAX, "engine_len_f32_with({taps})");
            }
        }
        let sizes = [
            engine_len_f32(taps),
            engine_len_q31(taps),
            workspace_len_f32(taps),
            workspace_len_q31(taps),
            workspace_len(taps),
            stereo_workspace_len(taps),
        ];
        if taps > AUTO_MAX_TAPS {
            assert!(sizes.iter().all(|&s| s == usize::MAX), "{taps}: {sizes:?}");
        } else {
            assert!(sizes.iter().all(|&s| s < usize::MAX), "{taps}: {sizes:?}");
            // Non-decreasing in the length (a larger filter never needs less workspace).
            assert!(workspace_len(taps) >= previous, "workspace_len({taps})");
            previous = workspace_len(taps);
        }
    }
}

/// Configurations no one should send are typed errors, never a panic or a huge allocation.
#[test]
fn absurd_configurations_are_typed_errors() {
    let fft = RtFft::with_backend(backend().into());
    for block_size in [
        0usize,
        1,
        3,
        31,
        33,
        100,
        8193,
        1 << 20,
        usize::MAX / 2,
        usize::MAX,
    ] {
        let cfg = UniformConfig {
            block_size,
            max_ir_len: 64,
        };
        assert!(
            UniformConvolver::memory_requirements(cfg, &fft).is_err(),
            "block_size {block_size}"
        );
    }
    for max_ir_len in [0usize, usize::MAX] {
        let cfg = UniformConfig {
            block_size: 64,
            max_ir_len,
        };
        assert!(
            UniformConvolver::memory_requirements(cfg, &fft).is_err(),
            "max_ir_len {max_ir_len}"
        );
        assert!(
            DirectConvolver::memory_requirements(DirectConfig { max_ir_len }).is_err(),
            "direct max_ir_len {max_ir_len}"
        );
    }
    let hybrid = HybridConfig {
        head_len: 64,
        tail_block_size: 128,
        max_ir_len: 1024,
        tail_mode: rtconv_simd::TailMode::Burst,
    };
    assert_eq!(
        HybridConvolver::memory_requirements(hybrid, &fft).err(),
        Some(ConvError::InvalidHybridConfig {
            head_len: 64,
            tail_block_size: 128
        })
    );
    let hybrid = HybridConfig {
        head_len: 64,
        tail_block_size: 64,
        max_ir_len: usize::MAX,
        tail_mode: rtconv_simd::TailMode::Burst,
    };
    assert!(HybridConvolver::memory_requirements(hybrid, &fft).is_err());
}

/// A workspace one element too short is `WorkspaceTooSmall`, for the manual engines and for
/// the automatic layer.
#[test]
fn one_element_short_workspace_is_a_typed_error() {
    let ir: Vec<f32> = (0..1000).map(|k| 0.5f32.powi(k / 50)).collect();
    let need = engine_len_f32(ir.len());
    #[cfg(not(rtconv_no_fpu))]
    {
        let mut ws = vec![0.0f32; need - 1];
        match Convolver::prepare_f32(&ir, &mut ws) {
            Err(ConvError::WorkspaceTooSmall { .. }) => {}
            other => panic!("expected WorkspaceTooSmall, got {:?}", other.map(|_| ())),
        }
    }
    let _ = need;
    let fft = RtFft::with_backend(backend().into());
    let cfg = UniformConfig {
        block_size: 64,
        max_ir_len: ir.len(),
    };
    let req = UniformConvolver::memory_requirements(cfg, &fft).unwrap();
    let mut short = vec![0.0f32; req.total_f32 - 1];
    assert!(matches!(
        UniformConvolver::prepare(&ir, cfg, &mut short, backend(), fft),
        Err(ConvError::WorkspaceTooSmall { .. })
    ));
}

// ---------------------------------------------------------------------------------------------
// Degenerate filters
// ---------------------------------------------------------------------------------------------

#[test]
fn empty_and_non_finite_filters_are_refused_by_every_engine() {
    let fft = RtFft::with_backend(backend().into());
    let mut ws = vec![0.0f32; 1 << 16];
    let ucfg = UniformConfig {
        block_size: 64,
        max_ir_len: 256,
    };
    let hcfg = HybridConfig {
        head_len: 64,
        tail_block_size: 64,
        max_ir_len: 256,
        tail_mode: rtconv_simd::TailMode::Burst,
    };
    let dcfg = DirectConfig { max_ir_len: 256 };
    assert_eq!(
        DirectConvolver::prepare(&[], dcfg, &mut ws, backend()).err(),
        Some(ConvError::EmptyIr)
    );
    assert_eq!(
        UniformConvolver::prepare(&[], ucfg, &mut ws, backend(), fft).err(),
        Some(ConvError::EmptyIr)
    );
    assert_eq!(
        HybridConvolver::prepare(&[], hcfg, &mut ws, backend(), fft).err(),
        Some(ConvError::EmptyIr)
    );
    for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let mut ir = vec![0.25f32; 200];
        ir[137] = bad;
        let want = Some(ConvError::NonFiniteCoefficient { index: 137 });
        assert_eq!(
            DirectConvolver::prepare(&ir, dcfg, &mut ws, backend()).err(),
            want
        );
        assert_eq!(
            UniformConvolver::prepare(&ir, ucfg, &mut ws, backend(), fft).err(),
            want
        );
        assert_eq!(
            HybridConvolver::prepare(&ir, hcfg, &mut ws, backend(), fft).err(),
            want
        );
    }
    // Too long for the configuration.
    let ir = vec![0.1f32; 257];
    assert!(matches!(
        UniformConvolver::prepare(&ir, ucfg, &mut ws, backend(), fft),
        Err(ConvError::IrTooLong { .. })
    ));
}

/// An all-zero filter and a one-tap filter, through every engine: exact zeros, and a gain.
#[test]
fn all_zero_and_one_tap_filters_behave_exactly() {
    let fft = RtFft::with_backend(backend().into());
    let mut rng = Rng(0x1234_5678_9ABC_DEF1);
    let x: Vec<f32> = (0..256).map(|_| rng.next_f32() * 2.0).collect();
    for (label, ir, gain) in [
        ("zero(1)", vec![0.0f32], 0.0f32),
        ("zero(700)", vec![0.0f32; 700], 0.0),
        ("one tap", vec![0.5f32], 0.5),
    ] {
        let mut y = vec![0.0f32; x.len()];
        let mut ws = Vec::new();
        let mut d = direct(&ir, &mut ws).unwrap();
        d.process_block(&x, &mut y).unwrap();
        check_gain(&format!("direct {label}"), &x, &y, gain);

        let ucfg = UniformConfig {
            block_size: 64,
            max_ir_len: ir.len(),
        };
        let req = UniformConvolver::memory_requirements(ucfg, &fft).unwrap();
        let mut wsu = vec![0.0f32; req.total_f32];
        let mut u = UniformConvolver::prepare(&ir, ucfg, &mut wsu, backend(), fft).unwrap();
        for (xi, yo) in x.chunks(64).zip(y.chunks_mut(64)) {
            u.process_block(xi, yo).unwrap();
        }
        check_gain(&format!("uniform {label}"), &x, &y, gain);

        let hcfg = HybridConfig {
            head_len: 64,
            tail_block_size: 64,
            max_ir_len: ir.len().max(64),
            tail_mode: rtconv_simd::TailMode::Burst,
        };
        let req = HybridConvolver::memory_requirements(hcfg, &fft).unwrap();
        let mut wsh = vec![0.0f32; req.total_f32];
        let mut h = HybridConvolver::prepare(&ir, hcfg, &mut wsh, backend(), fft).unwrap();
        for (xi, yo) in x.chunks(64).zip(y.chunks_mut(64)) {
            h.process_block(xi, yo).unwrap();
        }
        check_gain(&format!("hybrid {label}"), &x, &y, gain);
    }
}

fn check_gain(label: &str, x: &[f32], y: &[f32], gain: f32) {
    for (n, (a, b)) in x.iter().zip(y).enumerate() {
        if gain == 0.0 {
            assert_eq!(*b, 0.0, "{label}: sample {n}");
        } else {
            assert!(
                (b - gain * a).abs() < 1e-5,
                "{label}: sample {n}: {b} vs {}",
                gain * a
            );
        }
    }
}

/// Coefficients at the largest finite magnitude: the arithmetic may overflow to infinity, and
/// that is what it does; nothing panics and no engine reports success with garbage in range.
#[test]
fn largest_finite_coefficients_overflow_to_infinity_without_panicking() {
    let ir = vec![f32::MAX; 64];
    let x = vec![f32::MAX; 64];
    let mut y = vec![0.0f32; 64];
    let mut ws = Vec::new();
    let mut d = direct(&ir, &mut ws).unwrap();
    d.process_block(&x, &mut y).unwrap();
    assert!(
        y.iter().all(|v| v.is_infinite() || v.is_nan()),
        "direct: {:?}",
        &y[..4]
    );

    let fft = RtFft::with_backend(backend().into());
    let cfg = UniformConfig {
        block_size: 64,
        max_ir_len: 64,
    };
    let req = UniformConvolver::memory_requirements(cfg, &fft).unwrap();
    let mut wsu = vec![0.0f32; req.total_f32];
    let mut u = UniformConvolver::prepare(&ir, cfg, &mut wsu, backend(), fft).unwrap();
    u.process_block(&x, &mut y).unwrap();
    assert!(y.iter().all(|v| !v.is_finite()), "uniform: {:?}", &y[..4]);
}

// ---------------------------------------------------------------------------------------------
// Non-finite and subnormal input
// ---------------------------------------------------------------------------------------------

/// The engines trust their input (Class A: no validation in the callback). A non-finite sample
/// poisons the output for a bounded time and then the engine heals by itself: `P + 1` blocks for
/// the uniform engine (the spectrum stays in the delay line for `P` blocks and the overlap-save
/// frame carries it into the next one), `L` samples for the direct engine. `reset()` heals at
/// once. A caller that cannot trust its input must sanitize it before the engine.
#[test]
fn a_non_finite_sample_poisons_a_bounded_window_and_then_heals() {
    let fft = RtFft::with_backend(backend().into());
    let b = 64usize;
    let ir: Vec<f32> = (0..4 * b).map(|k| 0.9f32.powi(k as i32 / 8)).collect(); // P = 4
    for poison in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let cfg = UniformConfig {
            block_size: b,
            max_ir_len: ir.len(),
        };
        let req = UniformConvolver::memory_requirements(cfg, &fft).unwrap();
        let mut ws = vec![0.0f32; req.total_f32];
        let mut u = UniformConvolver::prepare(&ir, cfg, &mut ws, backend(), fft).unwrap();
        let mut x = vec![0.0f32; b];
        x[3] = poison;
        let zeros = vec![0.0f32; b];
        let mut y = vec![0.0f32; b];
        let mut poisoned = Vec::new();
        u.process_block(&x, &mut y).unwrap();
        poisoned.push(y.iter().any(|v| !v.is_finite()));
        for _ in 0..12 {
            u.process_block(&zeros, &mut y).unwrap();
            poisoned.push(y.iter().any(|v| !v.is_finite()));
        }
        let p = ir.len() / b;
        let want: Vec<bool> = (0..13).map(|i| i <= p).collect();
        assert_eq!(poisoned, want, "uniform, poison {poison}");

        // reset() clears it immediately.
        let mut u2 = UniformConvolver::prepare(&ir, cfg, &mut ws, backend(), fft).unwrap();
        u2.process_block(&x, &mut y).unwrap();
        u2.reset();
        u2.process_block(&zeros, &mut y).unwrap();
        assert!(
            y.iter().all(|v| v.is_finite()),
            "uniform after reset, poison {poison}"
        );
    }

    let ir: Vec<f32> = vec![0.5; 100];
    let mut ws = Vec::new();
    let mut d = direct(&ir, &mut ws).unwrap();
    let mut x = vec![0.0f32; 400];
    x[10] = f32::NAN;
    let mut y = vec![0.0f32; 400];
    d.process_block(&x, &mut y).unwrap();
    for (n, v) in y.iter().enumerate() {
        let inside = (10..10 + ir.len()).contains(&n);
        assert_eq!(!v.is_finite(), inside, "direct sample {n}");
    }
}

/// Subnormal input and subnormal coefficients are flushed at the boundary (the IEEE 754-1985
/// arithmetic is untouched: this is a value substitution outside it) and a decaying tail drains
/// to exact zeros; no engine ever outputs a subnormal.
#[test]
fn subnormal_storms_are_flushed_and_never_reach_the_output() {
    let fft = RtFft::with_backend(backend().into());
    let tiny = [1e-40f32, 5e-45, 1e-30, 1e-19];
    for &t in &tiny {
        assert!(t.abs() < rtconv_simd::dsp::simd_kernels::DENORMAL_GUARD);
        // Subnormal / tiny input through a normal filter.
        let ir: Vec<f32> = (0..300).map(|k| 0.5f32.powi(k / 20)).collect();
        let x = vec![t; 512];
        let mut y = vec![1.0f32; 512];
        let mut ws = Vec::new();
        let mut d = direct(&ir, &mut ws).unwrap();
        d.process_block(&x, &mut y).unwrap();
        assert!(y.iter().all(|&v| v == 0.0), "direct, input {t:e}");
        // Subnormal / tiny coefficients with a normal input.
        let ir_tiny = vec![t; 300];
        let xn = vec![0.5f32; 512];
        let cfg = UniformConfig {
            block_size: 64,
            max_ir_len: 300,
        };
        let req = UniformConvolver::memory_requirements(cfg, &fft).unwrap();
        let mut wsu = vec![0.0f32; req.total_f32];
        let mut u = UniformConvolver::prepare(&ir_tiny, cfg, &mut wsu, backend(), fft).unwrap();
        for (xi, yo) in xn.chunks(64).zip(y.chunks_mut(64)) {
            u.process_block(xi, yo).unwrap();
        }
        assert!(y.iter().all(|&v| v == 0.0), "uniform, coefficients {t:e}");
    }
    // A decaying tail drains: after the impulse response has passed, the output is exact zero and
    // at no point is a non-zero output subnormal.
    let ir: Vec<f32> = (0..1024).map(|k| (-(k as f32) / 40.0).exp()).collect();
    let cfg = HybridConfig {
        head_len: 64,
        tail_block_size: 64,
        max_ir_len: ir.len(),
        tail_mode: rtconv_simd::TailMode::Burst,
    };
    let req = HybridConvolver::memory_requirements(cfg, &fft).unwrap();
    let mut ws = vec![0.0f32; req.total_f32];
    let mut h = HybridConvolver::prepare(&ir, cfg, &mut ws, backend(), fft).unwrap();
    let mut x = vec![0.0f32; 64];
    x[0] = 1e-3;
    let mut y = vec![0.0f32; 64];
    for blk in 0..64 {
        h.process_block(&x, &mut y).unwrap();
        x[0] = 0.0;
        assert!(
            y.iter().all(|&v| v == 0.0 || v.abs() >= f32::MIN_POSITIVE),
            "block {blk}: subnormal output"
        );
    }
    assert!(
        y.iter().all(|&v| v == 0.0),
        "the tail did not drain to exact zeros"
    );
}

// ---------------------------------------------------------------------------------------------
// Calls after errors and degenerate host blocks
// ---------------------------------------------------------------------------------------------

/// A refused call (wrong buffer length) changes nothing: the next valid call continues the
/// stream exactly where it was. Zero-length slices are refused, not silently accepted.
#[test]
fn a_refused_call_leaves_the_stream_intact() {
    let fft = RtFft::with_backend(backend().into());
    let mut rng = Rng(0xFEED_FACE_CAFE_BEEF);
    let ir: Vec<f32> = (0..300).map(|_| rng.next_f32() * 0.2).collect();
    let cfg = UniformConfig {
        block_size: 64,
        max_ir_len: ir.len(),
    };
    let req = UniformConvolver::memory_requirements(cfg, &fft).unwrap();
    let (mut wa, mut wb) = (vec![0.0f32; req.total_f32], vec![0.0f32; req.total_f32]);
    let mut a = UniformConvolver::prepare(&ir, cfg, &mut wa, backend(), fft).unwrap();
    let mut b = UniformConvolver::prepare(&ir, cfg, &mut wb, backend(), fft).unwrap();
    let (mut ya, mut yb) = (vec![0.0f32; 64], vec![0.0f32; 64]);
    for blk in 0..20 {
        let x: Vec<f32> = (0..64).map(|_| rng.next_f32()).collect();
        if blk % 3 == 0 {
            assert!(a.process_block(&x[..63], &mut ya).is_err());
            assert!(a.process_block(&x, &mut ya[..1]).is_err());
            assert!(a.process_block(&[], &mut []).is_err());
        }
        a.process_block(&x, &mut ya).unwrap();
        b.process_block(&x, &mut yb).unwrap();
        assert_eq!(ya, yb, "block {blk}");
    }
}

/// A host that fragments its callbacks into 1-sample pieces (the worst case for the direct and
/// hybrid engines) gets the same output as one big call.
#[test]
fn one_sample_callbacks_equal_one_big_call() {
    let fft = RtFft::with_backend(backend().into());
    let mut rng = Rng(0x0DDB_A11C_0FFE_E123);
    let ir: Vec<f32> = (0..500).map(|_| rng.next_f32() * 0.1).collect();
    let x: Vec<f32> = (0..1024).map(|_| rng.next_f32()).collect();
    let cfg = HybridConfig {
        head_len: 64,
        tail_block_size: 64,
        max_ir_len: ir.len(),
        tail_mode: rtconv_simd::TailMode::Burst,
    };
    let req = HybridConvolver::memory_requirements(cfg, &fft).unwrap();
    let (mut w1, mut w2) = (vec![0.0f32; req.total_f32], vec![0.0f32; req.total_f32]);
    let mut one = HybridConvolver::prepare(&ir, cfg, &mut w1, backend(), fft).unwrap();
    let mut big = HybridConvolver::prepare(&ir, cfg, &mut w2, backend(), fft).unwrap();
    let mut y_big = vec![0.0f32; x.len()];
    big.process_block(&x, &mut y_big).unwrap();
    let mut y_one = vec![0.0f32; x.len()];
    for n in 0..x.len() {
        one.process_block(&x[n..=n], &mut y_one[n..=n]).unwrap();
    }
    for n in 0..x.len() {
        assert!((y_one[n] - y_big[n]).abs() <= 1e-5, "sample {n}");
    }
}

// ---------------------------------------------------------------------------------------------
// Hostile file bytes
// ---------------------------------------------------------------------------------------------

fn wav(
    channels: u16,
    bits: u16,
    tag: u16,
    rate: u32,
    data: &[u8],
    claimed_data_len: u32,
) -> Vec<u8> {
    let block = channels.wrapping_mul(bits / 8);
    let mut v = Vec::new();
    v.extend_from_slice(b"RIFF");
    v.extend_from_slice(&(36u32.wrapping_add(data.len() as u32)).to_le_bytes());
    v.extend_from_slice(b"WAVEfmt ");
    v.extend_from_slice(&16u32.to_le_bytes());
    v.extend_from_slice(&tag.to_le_bytes());
    v.extend_from_slice(&channels.to_le_bytes());
    v.extend_from_slice(&rate.to_le_bytes());
    v.extend_from_slice(&rate.wrapping_mul(block as u32).to_le_bytes());
    v.extend_from_slice(&block.to_le_bytes());
    v.extend_from_slice(&bits.to_le_bytes());
    v.extend_from_slice(b"data");
    v.extend_from_slice(&claimed_data_len.to_le_bytes());
    v.extend_from_slice(data);
    v
}

/// Everything the parser and the decoder can be fed, hostile or not, ends in `Ok` with finite
/// samples or in a typed error. Never a panic, never a huge allocation.
#[test]
fn hostile_artifacts_are_typed_errors_never_panics() {
    let good = 0.25f32.to_le_bytes();
    let mut cases: Vec<(String, Vec<u8>)> = vec![
        ("empty".into(), vec![]),
        ("one byte".into(), vec![0x52]),
        ("RIFF only".into(), b"RIFF".to_vec()),
        (
            "RIFF....WAVE only".into(),
            b"RIFF\x00\x00\x00\x00WAVE".to_vec(),
        ),
        ("no data".into(), wav(1, 32, 3, 48_000, &[], 0)),
        ("zero channels".into(), wav(0, 32, 3, 48_000, &good, 4)),
        (
            "65535 channels".into(),
            wav(65_535, 32, 3, 48_000, &good, 4),
        ),
        ("zero bits".into(), wav(1, 0, 1, 48_000, &good, 4)),
        ("odd bits".into(), wav(1, 7, 1, 48_000, &good, 4)),
        ("unknown tag".into(), wav(1, 32, 0xBEEF, 48_000, &good, 4)),
        ("rate 0".into(), wav(1, 32, 3, 0, &good, 4)),
        ("rate u32::MAX".into(), wav(1, 32, 3, u32::MAX, &good, 4)),
        (
            "data length lies (u32::MAX)".into(),
            wav(1, 32, 3, 48_000, &good, u32::MAX),
        ),
        (
            "data length lies (short)".into(),
            wav(1, 32, 3, 48_000, &good, 3),
        ),
        (
            "NaN sample".into(),
            wav(1, 32, 3, 48_000, &f32::NAN.to_le_bytes(), 4),
        ),
        (
            "Inf sample".into(),
            wav(1, 32, 3, 48_000, &f32::INFINITY.to_le_bytes(), 4),
        ),
        ("raw 7 bytes".into(), vec![1, 2, 3, 4, 5, 6, 7]),
        ("all 0xFF".into(), vec![0xFF; 64]),
        ("all zero".into(), vec![0; 4096]),
    ];
    for text in [
        "",
        "\n\n\n",
        "#",
        ",",
        "nan",
        "inf",
        "-inf",
        "1e999",
        "1e-999",
        "1,2\n3",
        "0.5;0.25",
        "\u{feff}0.5",
        "0.5\r\n0.25\r\n",
        "١٢٣",
        "0x10",
        "--1",
        "1e",
        ".",
        "+",
    ] {
        cases.push((format!("text {text:?}"), text.as_bytes().to_vec()));
    }
    cases.push((
        "text: one 200 kB line".into(),
        "9".repeat(200_000).into_bytes(),
    ));
    cases.push((
        "text: 60,000 lines".into(),
        "0.001\n".repeat(60_000).into_bytes(),
    ));
    // Deterministic random corruption of a valid file.
    let valid = wav(2, 16, 1, 48_000, &[0u8; 64], 64);
    let mut rng = Rng(0xBAD_F11E_5EED_0001);
    for i in 0..400 {
        let mut b = valid.clone();
        for _ in 0..=(i % 6) {
            let at = rng.next_u32() as usize % b.len();
            b[at] = rng.next_u32() as u8;
        }
        if i % 5 == 0 {
            b.truncate(rng.next_u32() as usize % b.len());
        }
        cases.push((format!("corrupted #{i}"), b));
    }

    let (mut ok, mut err) = (0usize, 0usize);
    for (label, bytes) in &cases {
        match Fir::parse(bytes) {
            Ok(a) => {
                ok += 1;
                let frames = a.frames();
                assert!(
                    frames < 1 << 24,
                    "{label}: {frames} frames from {} bytes",
                    bytes.len()
                );
                for ch in [0, a.channels().saturating_sub(1), a.channels(), usize::MAX] {
                    let mut out = vec![0.0f32; frames];
                    if let Ok(n) = a.decode_f32(ch, &mut out) {
                        assert!(
                            out[..n].iter().all(|v| v.is_finite()),
                            "{label}: non-finite decoded sample"
                        );
                    }
                    let _ = a.decode_f32(ch, &mut []);
                }
                // Through the automatic layer with a deliberately small workspace.
                let mut ws = vec![NativeElem::default(); 4096];
                let _ = Convolver::from_fir::<NativeElem>(&a, 0, &mut ws);
            }
            Err(e) => {
                err += 1;
                let _: FirError = e;
            }
        }
    }
    println!(
        "hostile artifacts: {} cases, {ok} parsed, {err} refused",
        cases.len()
    );
    assert!(err > 0 && ok > 0);
}
