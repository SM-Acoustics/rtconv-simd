// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! Q1.31 hybrid (`FixedQ31HybridConvolver`): accuracy against an exact `f64` oracle, output
//! independent of the host block size (bit for bit), exact composition of its two parts, zero
//! latency, saturation and typed refusals.
#![cfg(rtconv_q31)]

use rtconv_simd::{
    ConvError, FixedQ31DirectConfig, FixedQ31DirectConvolver, FixedQ31HybridConfig,
    FixedQ31HybridConvolver, FixedQ31UniformConfig, FixedQ31UniformConvolver,
};

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn unit(&mut self) -> f64 {
        (self.next() >> 11) as f64 / (1u64 << 53) as f64 * 2.0 - 1.0
    }
    fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }
}

const Q31: f64 = 2_147_483_648.0;

fn to_q31(v: f64) -> i32 {
    (v * Q31).round().clamp(-(i32::MAX as f64), i32::MAX as f64) as i32
}

/// Decaying, sign-alternating IR scaled to `‖h‖₁ = l1`.
fn ir_q31(rng: &mut Rng, len: usize, l1: f64) -> Vec<i32> {
    let raw: Vec<f64> = (0..len)
        .map(|k| (-(k as f64) * 6.0 / len as f64).exp() * rng.unit())
        .collect();
    let s: f64 = raw.iter().map(|v| v.abs()).sum();
    raw.iter().map(|&v| to_q31(v * l1 / s)).collect()
}

fn noise_q31(rng: &mut Rng, len: usize, level_db: f64) -> Vec<i32> {
    let g = 10f64.powf(level_db / 20.0);
    (0..len).map(|_| to_q31(rng.unit() * g)).collect()
}

fn oracle(h: &[i32], x: &[i32]) -> Vec<f64> {
    (0..x.len())
        .map(|n| {
            (0..h.len().min(n + 1))
                .map(|k| h[k] as f64 / Q31 * (x[n - k] as f64 / Q31))
                .sum()
        })
        .collect()
}

fn snr(reference: &[f64], y: &[i32]) -> f64 {
    let (mut s, mut e) = (0.0, 0.0);
    for (&r, &v) in reference.iter().zip(y) {
        s += r * r;
        e += (r - v as f64 / Q31).powi(2);
    }
    10.0 * (s / e.max(1e-300)).log10()
}

/// Random host fragmentation `1..=max_block`.
fn fragments(rng: &mut Rng, total: usize, max_block: usize) -> Vec<usize> {
    let mut out = Vec::new();
    let mut left = total;
    while left > 0 {
        let b = (1 + rng.below(max_block)).min(left);
        out.push(b);
        left -= b;
    }
    out
}

fn cfg(len: usize, block: usize) -> FixedQ31HybridConfig {
    FixedQ31HybridConfig {
        head_len: block,
        tail_block_size: block,
        max_ir_len: len,
    }
}

fn workspace(config: FixedQ31HybridConfig) -> Vec<i32> {
    vec![
        0;
        FixedQ31HybridConvolver::memory_requirements(config)
            .unwrap()
            .total_i32
    ]
}

/// Runs `x` through a fresh hybrid with the given host fragmentation.
fn run(h: &[i32], block: usize, x: &[i32], frags: &[usize]) -> Vec<i32> {
    let config = cfg(h.len(), block);
    let mut ws = workspace(config);
    let mut c = FixedQ31HybridConvolver::prepare(h, config, &mut ws).unwrap();
    let mut y = vec![0i32; x.len()];
    let mut at = 0;
    for &n in frags {
        c.process_block(&x[at..at + n], &mut y[at..at + n]).unwrap();
        at += n;
    }
    y
}

#[test]
fn matches_the_f64_oracle_for_every_block_size_and_length() {
    let mut rng = Rng(0x5EED_0031);
    for block in [32usize, 64, 128, 256, 512, 1024] {
        let mut lens = vec![block - 1, block, block + 1, 2 * block + 3];
        if block <= 128 {
            lens.push(2048);
        }
        for len in lens {
            let h = ir_q31(&mut rng, len, 0.85);
            for level in [0.0, -40.0] {
                let x = noise_q31(&mut rng, 3000 + 2 * len, level);
                let frags = fragments(&mut rng, x.len(), 2 * block + 7);
                let y = run(&h, block, &x, &frags);
                let s = snr(&oracle(&h, &x), &y);
                let floor = if level >= 0.0 { 120.0 } else { 95.0 };
                std::println!(
                    "Q31 hybrid B={block:<4} L={len:<5} level={level:>5.1} dBFS SNR={s:7.2} dB"
                );
                assert!(
                    s >= floor,
                    "B={block} L={len} level={level}: SNR {s:.2} < {floor}"
                );
            }
        }
    }
}

#[test]
fn output_is_identical_for_any_host_fragmentation() {
    let mut rng = Rng(0xF2A6);
    for (block, len) in [(32usize, 200usize), (64, 500), (128, 700), (256, 1000)] {
        let h = ir_q31(&mut rng, len, 0.85);
        let x = noise_q31(&mut rng, 4000, -3.0);
        let aligned = vec![block; x.len() / block];
        let tail = x.len() % block;
        let aligned: Vec<usize> = aligned
            .into_iter()
            .chain((tail > 0).then_some(tail))
            .collect();
        let want = run(&h, block, &x, &aligned);
        for host in [
            1usize,
            3,
            7,
            31,
            33,
            block - 1,
            block,
            block + 1,
            2 * block + 5,
            1000,
        ] {
            let mut frags = vec![host; x.len() / host];
            if !x.len().is_multiple_of(host) {
                frags.push(x.len() % host);
            }
            assert_eq!(
                run(&h, block, &x, &frags),
                want,
                "B={block} L={len} host={host}"
            );
        }
        let random = fragments(&mut rng, x.len(), 3 * block);
        assert_eq!(
            run(&h, block, &x, &random),
            want,
            "B={block} L={len} random fragments"
        );
    }
}

#[test]
fn equals_the_exact_composition_of_its_head_and_tail() {
    // Host blocks of exactly B: the hybrid must be the saturating sum of the direct head and of
    // the uniform tail computed one block earlier, with nothing added or lost.
    let mut rng = Rng(0xC0DE);
    let (block, len) = (64usize, 400usize);
    let h = ir_q31(&mut rng, len, 0.85);
    let x = noise_q31(&mut rng, 40 * block, -6.0);

    let mut hws = vec![0i32; 3 * block];
    let mut head = FixedQ31DirectConvolver::prepare(
        &h[..block],
        FixedQ31DirectConfig { max_ir_len: block },
        &mut hws,
    )
    .unwrap();
    let ucfg = FixedQ31UniformConfig {
        block_size: block,
        max_ir_len: len - block,
    };
    let mut uws = vec![
        0i32;
        FixedQ31UniformConvolver::memory_requirements(ucfg)
            .unwrap()
            .total_i32
    ];
    let mut tail = FixedQ31UniformConvolver::prepare(&h[block..], ucfg, &mut uws).unwrap();

    let mut want = Vec::new();
    let mut tail_prev = vec![0i32; block];
    for blk in x.chunks(block) {
        let mut y_head = vec![0i32; block];
        head.process_block(blk, &mut y_head).unwrap();
        want.extend(y_head.iter().zip(&tail_prev).map(|(&a, &b)| {
            (i64::from(a) + i64::from(b)).clamp(-i64::from(i32::MAX), i64::from(i32::MAX)) as i32
        }));
        tail.process_block(blk, &mut tail_prev).unwrap();
    }
    let got = run(&h, block, &x, &vec![block; x.len() / block]);
    assert_eq!(got, want);
}

#[test]
fn has_zero_latency_and_reproduces_the_impulse_response() {
    let mut rng = Rng(0x1A7E);
    let (block, len) = (128usize, 700usize);
    let h = ir_q31(&mut rng, len, 0.85);
    let config = cfg(len, block);
    let mut ws = workspace(config);
    let mut c = FixedQ31HybridConvolver::prepare(&h, config, &mut ws).unwrap();
    assert_eq!(c.latency_samples(), 0);
    assert_eq!(c.capabilities().latency_samples, 0);
    // Half-scale impulse in, half the taps out, from the very first sample.
    let mut x = vec![0i32; len + 300];
    x[0] = 1 << 30;
    let mut y = vec![0i32; x.len()];
    for (xi, yi) in x.chunks(37).zip(y.chunks_mut(37)) {
        c.process_block(xi, yi).unwrap();
    }
    let worst = (0..len)
        .map(|k| (i64::from(y[k]) - i64::from(h[k]) / 2).abs())
        .max()
        .unwrap();
    assert!(worst <= 16, "impulse response deviates by {worst} LSB");
    assert!(
        y[len..].iter().all(|&v| v.abs() <= 16),
        "tail after the filter"
    );
}

#[test]
fn a_filter_that_fits_the_head_is_the_exact_direct_engine() {
    let mut rng = Rng(0xD1EC7);
    let block = 64;
    let h = ir_q31(&mut rng, block - 5, 0.85);
    let x = noise_q31(&mut rng, 3000, -2.0);
    let frags = fragments(&mut rng, x.len(), 200);
    let config = cfg(h.len(), block);
    let mut ws = workspace(config);
    let hybrid = FixedQ31HybridConvolver::prepare(&h, config, &mut ws).unwrap();
    assert_eq!(hybrid.capabilities().tail_partitions, 0);
    assert_eq!(hybrid.capabilities().active_ir_len, block - 5);
    let got = run(&h, block, &x, &frags);
    let mut dws = vec![0i32; 3 * h.len()];
    let mut d = FixedQ31DirectConvolver::prepare(
        &h,
        FixedQ31DirectConfig {
            max_ir_len: h.len(),
        },
        &mut dws,
    )
    .unwrap();
    let mut want = vec![0i32; x.len()];
    d.process_block(&x, &mut want).unwrap();
    assert_eq!(got, want);
}

#[test]
fn saturates_the_sum_symmetrically_and_counts_it() {
    // Two blocks of taps worth 0.6 each: neither part clips, their sum (1.2) must.
    let block = 64;
    let h = vec![to_q31(0.6 / block as f64); 2 * block];
    for (dc, want) in [
        (i32::MAX, i32::MAX),
        (-i32::MAX, -i32::MAX),
        (i32::MIN, -i32::MAX),
    ] {
        let config = cfg(h.len(), block);
        let mut ws = workspace(config);
        let mut c = FixedQ31HybridConvolver::prepare(&h, config, &mut ws).unwrap();
        let x = vec![dc; 6 * block];
        let mut y = vec![0i32; x.len()];
        c.process_block(&x, &mut y).unwrap();
        assert!(
            y[3 * block..].iter().all(|&v| v == want),
            "dc {dc} must clip, not wrap"
        );
        assert!(c.saturation_count() > 0);
        c.reset();
        assert_eq!(c.saturation_count(), 0);
    }
}

#[test]
fn reset_restores_the_initial_behaviour() {
    let mut rng = Rng(0x2E5E7);
    let (block, len) = (64usize, 300usize);
    let h = ir_q31(&mut rng, len, 0.85);
    let x = noise_q31(&mut rng, 1000, -3.0);
    let config = cfg(len, block);
    let mut ws = workspace(config);
    let mut c = FixedQ31HybridConvolver::prepare(&h, config, &mut ws).unwrap();
    let mut first = vec![0i32; x.len()];
    c.process_block(&x[..333], &mut first[..333]).unwrap();
    c.process_block(&x[333..], &mut first[333..]).unwrap();
    c.reset();
    let mut again = vec![0i32; x.len()];
    c.process_block(&x[..333], &mut again[..333]).unwrap();
    c.process_block(&x[333..], &mut again[333..]).unwrap();
    assert_eq!(first, again);
}

#[test]
fn prepare_with_matches_prepare_and_memory_requirements_are_exact() {
    let mut rng = Rng(0x9A7E);
    let (block, len) = (32usize, 150usize);
    let h = ir_q31(&mut rng, len, 0.85);
    let config = cfg(len, block);
    let req = FixedQ31HybridConvolver::memory_requirements(config).unwrap();
    assert_eq!(
        req.total_i32,
        req.direct_i32 + req.uniform_i32 + req.staging_i32
    );
    assert_eq!(req.staging_i32, 3 * block);
    assert_eq!(req.total_bytes, 4 * req.total_i32);
    // Exactly `total_i32` words are enough, one fewer is a typed error.
    let mut exact = vec![0i32; req.total_i32];
    assert!(FixedQ31HybridConvolver::prepare(&h, config, &mut exact).is_ok());
    let mut short = vec![0i32; req.total_i32 - 1];
    assert_eq!(
        FixedQ31HybridConvolver::prepare(&h, config, &mut short).err(),
        Some(ConvError::WorkspaceTooSmall {
            required: req.total_i32,
            provided: req.total_i32 - 1
        })
    );
    let x = noise_q31(&mut rng, 800, -3.0);
    let by_slice = run(&h, block, &x, &vec![block; x.len() / block]);
    let mut ws = workspace(config);
    let mut c = FixedQ31HybridConvolver::prepare_with(len, |i| h[i], config, &mut ws).unwrap();
    let mut by_closure = vec![0i32; x.len()];
    c.process_block(&x, &mut by_closure).unwrap();
    assert_eq!(by_slice[..], by_closure[..by_slice.len()]);
}

#[test]
fn refuses_invalid_configurations_with_typed_errors() {
    let h = vec![1 << 20; 100];
    let mut ws = vec![0i32; 1 << 16];
    let prep = |c: FixedQ31HybridConfig, ir: &[i32], ws: &mut [i32]| {
        FixedQ31HybridConvolver::prepare(ir, c, ws).err()
    };
    // The head and the tail block must be the same size (that is what makes it zero latency).
    assert_eq!(
        prep(
            FixedQ31HybridConfig {
                head_len: 32,
                tail_block_size: 64,
                max_ir_len: 100
            },
            &h,
            &mut ws
        ),
        Some(ConvError::InvalidHybridConfig {
            head_len: 32,
            tail_block_size: 64
        })
    );
    // Not a power of two, and above the largest block of the Q1.31 transform core (1,024).
    assert!(matches!(
        prep(cfg(100, 48), &h, &mut ws),
        Some(ConvError::InvalidBlockSize { .. })
    ));
    assert!(matches!(
        prep(cfg(100, 2048), &h, &mut ws),
        Some(ConvError::UnsupportedFftSize { .. })
    ));
    assert_eq!(prep(cfg(0, 32), &h, &mut ws), Some(ConvError::EmptyIr));
    assert_eq!(prep(cfg(100, 32), &[], &mut ws), Some(ConvError::EmptyIr));
    assert_eq!(
        prep(cfg(64, 32), &h, &mut ws),
        Some(ConvError::IrTooLong {
            ir_len: 100,
            max_ir_len: 64
        })
    );
    let config = cfg(100, 32);
    let mut c = FixedQ31HybridConvolver::prepare(&h, config, &mut ws).unwrap();
    assert!(matches!(
        c.process_block(&[0; 8], &mut [0; 7]),
        Err(ConvError::MismatchedBufferLength { .. })
    ));
}

/// Counterexample of the adversarial review (finding F01): a head whose partial sum leaves the
/// Q1.31 range and a tail that brings the total back inside it. The true output is 0.75; saturating
/// the head and the tail separately before adding them gives 1.0 - 0.75 = 0.25. The exact direct
/// engine accumulates in 64 bits and rounds and saturates once, so it is the reference here.
#[test]
fn a_saturating_head_and_a_cancelling_tail_still_give_the_exact_total() {
    let block = 32usize;
    let mut h = vec![0i32; 34];
    for tap in &mut h[..4] {
        *tap = to_q31(0.5); // head: 4 x 0.5 x 0.75 = 1.5 in steady state (out of range)
    }
    h[32] = to_q31(-0.5); // tail: 2 x (-0.5) x 0.75 = -0.75
    h[33] = to_q31(-0.5);
    let x = vec![to_q31(0.75); 200];

    let mut dws = vec![0i32; 3 * h.len()];
    let mut direct = FixedQ31DirectConvolver::prepare(
        &h,
        FixedQ31DirectConfig {
            max_ir_len: h.len(),
        },
        &mut dws,
    )
    .unwrap();
    let mut want = vec![0i32; x.len()];
    direct.process_block(&x, &mut want).unwrap();
    assert!(
        (want[150] as f64 / Q31 - 0.75).abs() < 1e-6,
        "the reference itself"
    );

    let frags: Vec<usize> = vec![x.len()];
    let got = run(&h, block, &x, &frags);
    let worst = got[40..]
        .iter()
        .zip(&want[40..])
        .map(|(&g, &w)| (g as i64 - w as i64).abs())
        .max()
        .unwrap();
    println!(
        "hybrid vs exact direct on the cancelling-tail counterexample: worst |diff| = {worst} LSB"
    );
    assert!(
        worst < 4096,
        "worst difference {worst} LSB (0.25 of full scale would be 5.4e8)"
    );
}

/// Filters with `||h||_1` above 1 and near-full-scale input: wherever the true output is inside the
/// Q1.31 range the engine must give it (a partial sum leaving the range must not matter), and
/// where it is outside the engine must saturate. The oracle is the exact sum in `f64`.
#[test]
fn partial_sums_leaving_the_range_do_not_change_an_in_range_total() {
    let mut rng = Rng(0x5A7_0FF5E7);
    let lim = (i32::MAX as f64) / Q31;
    let mut in_range_samples = 0usize;
    let mut head_would_clip = 0usize;
    // (block, len, head DC gain, tail DC gain): the head overshoots full scale on a loud
    // input, the tail (opposite sign) brings the total back, and sometimes the total leaves the
    // range too.
    for &(block, len, head_gain, tail_gain) in &[
        (32usize, 70usize, 1.6f64, -1.3f64),
        (32, 200, 1.9, -1.5),
        (64, 300, 1.7, -1.2),
        (128, 600, 1.8, -1.4),
        (32, 140, 1.5, -0.2),
    ] {
        let part = |rng: &mut Rng, n: usize, gain: f64| -> Vec<i32> {
            let raw: Vec<f64> = (0..n)
                .map(|k| (-(k as f64) * 3.0 / n as f64).exp() * (0.5 + 0.5 * rng.unit().abs()))
                .collect();
            let sum: f64 = raw.iter().sum();
            raw.iter().map(|&v| to_q31(v * gain / sum)).collect()
        };
        let mut h = part(&mut rng, block, head_gain);
        h.extend(part(&mut rng, len - block, tail_gain));
        // A loud, slowly varying input: 0.6 .. 0.9 with a little noise.
        let x: Vec<i32> = (0..30 * block)
            .map(|n| {
                let slow = 0.75 + 0.15 * (n as f64 * 0.01).sin();
                to_q31((slow + 0.02 * rng.unit()).clamp(-0.99, 0.99))
            })
            .collect();
        let reference = oracle(&h, &x);
        // The head alone (first `block` taps): does its partial sum leave the range?
        let head_only = oracle(&h[..block], &x);
        let frags = vec![x.len()];
        let y = run(&h, block, &x, &frags);
        for n in 0..x.len() {
            let want = reference[n].clamp(-lim, lim);
            let got = y[n] as f64 / Q31;
            if reference[n].abs() < lim && head_only[n].abs() >= lim {
                head_would_clip += 1;
            }
            if reference[n].abs() < lim {
                in_range_samples += 1;
            }
            assert!(
                (got - want).abs() < 2e-5,
                "block {block} len {len} sample {n}: got {got:.6}, exact {want:.6}"
            );
        }
    }
    println!(
        "{in_range_samples} in-range samples checked, {head_would_clip} of them where the head alone leaves the range"
    );
    assert!(
        head_would_clip > 100,
        "the test must exercise the head clipping case ({head_would_clip} samples)"
    );
}

/// Independent exact integer Q1.31 oracle in `i128`: accumulates `sum h[k] * x[n - k]` exactly
/// without intermediate scaling, rounds once to nearest even (`>> 31`), and saturates once
/// symmetrically to `±(2^31 - 1)`.
fn oracle_i128(h: &[i32], x: &[i32]) -> Vec<i32> {
    let lim = i32::MAX as i128;
    let half = 1i128 << 30;
    let mask = (1i128 << 31) - 1;
    (0..x.len())
        .map(|n| {
            let mut acc = 0i128;
            for k in 0..h.len().min(n + 1) {
                acc += i128::from(h[k]) * i128::from(x[n - k]);
            }
            let q = acc >> 31;
            let rem = acc & mask;
            let r = if rem > half || (rem == half && (q & 1) != 0) {
                q + 1
            } else {
                q
            };
            r.clamp(-lim, lim) as i32
        })
        .collect()
}

/// Counterexample of adversarial review R2 (finding F09): with `B = 1024`, head taps `+0.75`,
/// tail taps `-0.75` and constant input `+0.75`, the steady-state partial sums are
/// `|y_H| = |y_T| = 576 > 512` (`2^40 / 2^31`). Clamping `process_block_wide` at `±2^40` clipped
/// the tail to `-512`, leaving `+576 - 512 = +64 -> +1.0` (`i32::MAX`) instead of `0.0`.
/// Verified against an independent exact `i128` oracle across intense cancellation above 512,
/// real saturation, every supported block size `32..=1024`, and arbitrary callback fragmentation.
#[test]
fn wide_tail_must_not_clip_before_cancellation() {
    // 1. Exact F09 witness: B = 1024, head +0.75, tail -0.75, input +0.75 -> |y_H| = |y_T| = 576.
    let block = 1024usize;
    let mut h = vec![to_q31(0.75); block];
    h.extend(std::iter::repeat_n(to_q31(-0.75), block));
    let x = vec![to_q31(0.75); 4 * block];
    let want = oracle_i128(&h, &x);
    assert!(
        want[2 * block..].iter().all(|&v| v == 0),
        "i128 oracle steady state must cancel to exact zero"
    );
    assert!(
        want[16..block].iter().all(|&v| v == i32::MAX),
        "i128 oracle transient must genuinely saturate"
    );

    let got = run(&h, block, &x, &[x.len()]);
    let steady_worst = got[2 * block..]
        .iter()
        .zip(&want[2 * block..])
        .map(|(&g, &w)| (i64::from(g) - i64::from(w)).abs())
        .max()
        .unwrap();
    // Transient saturates identically, steady state cancels back to ~0 (within BFP FFT rounding).
    assert_eq!(
        &got[16..block],
        &want[16..block],
        "transient real saturation must match i128 oracle"
    );
    assert!(
        steady_worst < 1_000_000,
        "F09: steady-state cancellation deviated by {steady_worst} LSB (clipping at ±2^40 yields ~2^31)"
    );

    // Arbitrary callback fragmentation must produce bit-identical output on the same F09 witness.
    let mut rng = Rng(0xF09_CAFE);
    let frags = fragments(&mut rng, x.len(), 3 * block + 17);
    assert_eq!(
        run(&h, block, &x, &frags),
        got,
        "fragmented callbacks must be bit-identical on F09 witness"
    );

    // 2. Deeper cancellation above 512 with multiple tail partitions (|y_H| = |y_T| = 924.16).
    let mut h_deep = vec![to_q31(0.95); block];
    h_deep.extend(std::iter::repeat_n(to_q31(-0.475), 2 * block));
    let x_deep = vec![to_q31(0.95); 5 * block];
    let want_deep = oracle_i128(&h_deep, &x_deep);
    let got_deep = run(
        &h_deep,
        block,
        &x_deep,
        &[137, 511, 1025, x_deep.len() - 1673],
    );
    let deep_worst = got_deep[3 * block..]
        .iter()
        .zip(&want_deep[3 * block..])
        .map(|(&g, &w)| (i64::from(g) - i64::from(w)).abs())
        .max()
        .unwrap();
    assert!(
        deep_worst < 2_000_000,
        "multi-partition deep cancellation deviated by {deep_worst} LSB"
    );

    // 3. Every supported block size (32..=1024): intense head/tail cancellation and real
    //    saturation against the exact i128 oracle under fragmented callbacks.
    for b in [32usize, 64, 128, 256, 512, 1024] {
        let mut h_cancel = vec![to_q31(0.8); b];
        h_cancel.extend(std::iter::repeat_n(to_q31(-0.4), 2 * b));
        let x_dc = vec![to_q31(0.8); 4 * b];
        let want_c = oracle_i128(&h_cancel, &x_dc);
        let frags_c = fragments(&mut rng, x_dc.len(), b + 19);
        let got_c = run(&h_cancel, b, &x_dc, &frags_c);
        let worst_c = got_c[3 * b..]
            .iter()
            .zip(&want_c[3 * b..])
            .map(|(&g, &w)| (i64::from(g) - i64::from(w)).abs())
            .max()
            .unwrap();
        assert!(
            worst_c < 2_000_000,
            "B={b} cancellation vs i128 oracle deviated by {worst_c} LSB"
        );

        // Real saturation (head + tail same sign -> must saturate symmetrically and match oracle).
        let h_sat = vec![to_q31(0.8); 2 * b];
        let want_s = oracle_i128(&h_sat, &x_dc);
        let config = cfg(h_sat.len(), b);
        let mut ws = workspace(config);
        let mut conv = FixedQ31HybridConvolver::prepare(&h_sat, config, &mut ws).unwrap();
        let mut got_s = vec![0i32; x_dc.len()];
        let mut at = 0;
        for &n in &frags_c {
            conv.process_block(&x_dc[at..at + n], &mut got_s[at..at + n])
                .unwrap();
            at += n;
        }
        assert_eq!(
            &got_s[2 * b..],
            &want_s[2 * b..],
            "B={b} real saturation must match i128 oracle"
        );
        assert!(conv.saturation_count() > 0, "B={b} must count saturations");
    }
}
