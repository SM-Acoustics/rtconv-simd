// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics) and contributors
// SPDX-License-Identifier: MPL-2.0

//! `approx-q31-direct`: `AutoConvolver` runs the approximate Q1.31 direct engine for the filters it
//! accepts (and reports it in `info().engine`), keeps the exact engines for everything else, and
//! sizes its workspace for both.
#![cfg(all(rtconv_q31, feature = "approx-q31-direct"))]

use rtconv_simd::auto::{
    AutoConvolver, AutoEngine, NumericDomain, engine_len_q31, workspace_len_q31,
};
use rtconv_simd::{FixedQ31DirectConfig, FixedQ31DirectConvolver};

struct Rng(u32);
impl Rng {
    fn next(&mut self) -> u32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 17;
        self.0 ^= self.0 << 5;
        self.0
    }
    fn q31(&mut self, amp: f64) -> i32 {
        ((self.next() as i32) as f64 * amp) as i32
    }
}

/// Even-symmetric taps with `‖h‖₁ ≤ l1`.
fn type1(rng: &mut Rng, len: usize, l1: f64) -> Vec<i32> {
    let mut h = vec![0i32; len];
    for k in 0..=len / 2 {
        h[k] = rng.q31(l1 / len as f64);
        h[len - 1 - k] = h[k];
    }
    h
}

fn signal(rng: &mut Rng, n: usize) -> Vec<i32> {
    (0..n).map(|_| rng.q31(0.99)).collect()
}

/// Output of the exact direct engine, the reference for both cases.
fn exact(h: &[i32], x: &[i32]) -> Vec<i32> {
    let mut ws = vec![0i32; 3 * h.len()];
    let cfg = FixedQ31DirectConfig {
        max_ir_len: h.len(),
    };
    let mut c = FixedQ31DirectConvolver::prepare_unfolded(h, cfg, &mut ws).unwrap();
    let mut y = vec![0i32; x.len()];
    c.process_block(x, &mut y).unwrap();
    y
}

fn auto_i32(h: &[i32], x: &[i32]) -> (AutoEngine, Vec<i32>) {
    let mut ws = vec![0i32; engine_len_q31(h.len())];
    let mut c = AutoConvolver::prepare_q31_domain(h.len(), |i| h[i], 0, &mut ws).unwrap();
    assert_eq!(c.info().domain, NumericDomain::FixedQ31);
    assert_eq!((c.info().gain_shift, c.info().latency_samples), (0, 0));
    let mut y = vec![0i32; x.len()];
    c.process_i32(x, &mut y).unwrap();
    (c.info().engine, y)
}

#[test]
fn type1_filters_select_the_approximate_engine_within_the_bound() {
    let mut rng = Rng(0xA070);
    for len in [1usize, 3, 33, 129, 255] {
        let h = type1(&mut rng, len, 0.9);
        let x = signal(&mut rng, 3000);
        let (engine, y) = auto_i32(&h, &x);
        assert_eq!(engine, AutoEngine::FixedQ31ApproxDirect, "len {len}");
        // 4·(L/2 + 1) + ceil(‖h‖₁ = 0.9) + 1.
        let bound = 4 * (len as i64 / 2 + 1) + 2;
        let worst = y
            .iter()
            .zip(exact(&h, &x))
            .map(|(&a, b)| (a as i64 - b as i64).abs())
            .max()
            .unwrap();
        assert!(worst <= bound, "len {len}: {worst} LSB > {bound}");
        assert!(
            worst > 0 || len == 1,
            "len {len}: identical to exact, not the approximate path?"
        );
    }
}

#[test]
fn filters_it_does_not_accept_keep_the_exact_engine_bit_for_bit() {
    let mut rng = Rng(0xE8AC7);
    let mut cases: Vec<(&str, Vec<i32>)> = Vec::new();
    // Not symmetric.
    cases.push(("asymmetric 255", (0..255).map(|_| rng.q31(0.003)).collect()));
    // Symmetric but even length.
    let even = type1(&mut rng, 65, 0.9);
    let mut even_taps = even[..32].to_vec();
    even_taps.extend(even[..32].iter().rev());
    cases.push(("even length 64", even_taps));
    // Odd and symmetric but `‖h‖₁ = 5.4`: above what the 32-bit accumulator can hold.
    cases.push(("L1 = 5.4", vec![(0.6 * 2147483648.0) as i32; 9]));
    for (name, h) in cases {
        let x = signal(&mut rng, 2000);
        let (engine, y) = auto_i32(&h, &x);
        assert_eq!(engine, AutoEngine::FixedQ31Direct, "{name}");
        let mut ws = vec![0i32; 3 * h.len()];
        let cfg = FixedQ31DirectConfig {
            max_ir_len: h.len(),
        };
        let mut e = FixedQ31DirectConvolver::prepare(&h, cfg, &mut ws).unwrap();
        let mut want = vec![0i32; x.len()];
        e.process_block(&x, &mut want).unwrap();
        assert_eq!(y, want, "{name}: must be the exact engine's output");
    }
}

/// Past 256 taps the approximate engine does not apply: the cost model's engines (the hybrid,
/// then the non-uniform engine) take over, whatever the symmetry of the filter.
#[test]
fn long_filters_leave_the_direct_family() {
    let mut rng = Rng(0x10_46);
    let h = type1(&mut rng, 301, 0.9);
    let mut ws = vec![0i32; workspace_len_q31(301)];
    let c = AutoConvolver::prepare_q31_domain(301, |i| h[i], 0, &mut ws).unwrap();
    assert!(matches!(c.info().engine, AutoEngine::FixedQ31Hybrid { .. }));
    let long = type1(&mut rng, 8191, 0.9);
    let hints = rtconv_simd::auto::AutoHints::DEFAULT.with_callback_len(32);
    let mut ws = vec![0i32; rtconv_simd::auto::workspace_len_q31_with(8191, &hints)];
    let c = AutoConvolver::prepare_q31_domain_with(8191, |i| long[i], 0, &mut ws, &hints).unwrap();
    assert_eq!(c.info().engine, AutoEngine::FixedQ31NonUniform);
}

#[test]
fn workspace_sizing_covers_the_approximate_engine_for_every_short_length() {
    let mut rng = Rng(0x51_2E);
    for len in (1..=256).step_by(2) {
        let h = type1(&mut rng, len, 0.9);
        // Exactly `engine_len_q31` words must be enough, and so must `workspace_len_q31`.
        let mut ws = vec![0i32; engine_len_q31(len)];
        let c = AutoConvolver::prepare_q31_domain(len, |i| h[i], 0, &mut ws).unwrap();
        assert_eq!(
            c.info().engine,
            AutoEngine::FixedQ31ApproxDirect,
            "len {len}"
        );
        assert!(
            engine_len_q31(len) + len <= workspace_len_q31(len),
            "len {len}"
        );
    }
}

/// Mono 48 kHz 32-bit PCM WAV artifact of `taps` (Q1.31 values as written by a filter designer).
fn wav_pcm32(taps: &[i32]) -> Vec<u8> {
    let data = 4 * taps.len() as u32;
    let mut b = Vec::new();
    b.extend_from_slice(b"RIFF");
    b.extend_from_slice(&(36 + data).to_le_bytes());
    b.extend_from_slice(b"WAVEfmt ");
    b.extend_from_slice(&16u32.to_le_bytes());
    b.extend_from_slice(&1u16.to_le_bytes()); // PCM
    b.extend_from_slice(&1u16.to_le_bytes()); // mono
    b.extend_from_slice(&48_000u32.to_le_bytes());
    b.extend_from_slice(&(48_000u32 * 4).to_le_bytes());
    b.extend_from_slice(&4u16.to_le_bytes());
    b.extend_from_slice(&32u16.to_le_bytes());
    b.extend_from_slice(b"data");
    b.extend_from_slice(&data.to_le_bytes());
    for t in taps {
        b.extend_from_slice(&t.to_le_bytes());
    }
    b
}

#[test]
fn artifact_path_selects_it_and_reproduces_the_impulse_response() {
    let mut rng = Rng(0xFA57);
    let h = type1(&mut rng, 255, 0.9);
    let bytes = wav_pcm32(&h);
    let mut ws = vec![0i32; workspace_len_q31(255)];
    let mut c = AutoConvolver::from_bytes(&bytes, 0, &mut ws).unwrap();
    assert_eq!(c.info().engine, AutoEngine::FixedQ31ApproxDirect);
    assert_eq!(c.info().domain, NumericDomain::FixedQ31);
    // Half-scale impulse in (1.0 itself would saturate the f32 -> Q1.31 input conversion and
    // be counted), half the taps out, to within the bound (1e-5 of full scale is generous).
    let mut x = vec![0.0f32; 300];
    x[0] = 0.5;
    let mut y = vec![0.0f32; 300];
    c.process_f32(&x, &mut y).unwrap();
    for (k, (&got, &t)) in y.iter().zip(&h).enumerate() {
        let want = 0.5 * t as f64 / 2147483648.0;
        assert!((got as f64 - want).abs() < 1e-5, "tap {k}: {got} vs {want}");
    }
    assert!(
        y[255..].iter().all(|&v| v.abs() < 1e-5),
        "tail after the filter"
    );
    assert_eq!(c.saturation_count(), 0);
}

#[test]
fn saturation_is_counted_through_the_auto_layer_and_reset_clears_state() {
    let h = [(0.24 * 2147483648.0) as i32; 5]; // sum 1.2
    let mut ws = vec![0i32; engine_len_q31(5)];
    let mut c = AutoConvolver::prepare_q31_domain(5, |i| h[i], 0, &mut ws).unwrap();
    assert_eq!(c.info().engine, AutoEngine::FixedQ31ApproxDirect);
    let mut y = vec![0i32; 64];
    c.process_i32(&[i32::MAX; 64], &mut y).unwrap();
    assert!(y[8..].iter().all(|&v| v == i32::MAX), "must clip, not wrap");
    assert!(c.saturation_count() >= 56);
    c.reset();
    assert_eq!(c.saturation_count(), 0);
    c.process_i32(&[0; 64], &mut y).unwrap();
    assert!(y.iter().all(|&v| v == 0), "history survived reset");
}
