// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics) and contributors
// SPDX-License-Identifier: MPL-2.0

//! Bit-exactness of the Q1.31 direct engine against an exact integer oracle (adversarial review,
//! protocol item P1: "high-precision oracle independent of `f64`").
//!
//! The other Q1.31 suites compare with an `f64` convolution, which cannot resolve the last bits
//! of a 62-bit product sum. Here the oracle is `i128`: `acc = sum h[k] x[n-k]` exactly, one
//! round-to-nearest-even shift by 31 and a symmetric saturation to `±(2^31 - 1)`. For a filter
//! with `||h||_1 < 2` the engine's accumulator is exact, so its output must equal the oracle
//! bit for bit, folded or not, for every input including the extremes (`i32::MIN`, `±(2^31-1)`),
//! and its saturation counter must equal the oracle's.
#![cfg(rtconv_q31)]

use rtconv_simd::{FixedQ31DirectConfig, FixedQ31DirectConvolver};

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }
}

/// `RNE(acc / 2^31)` saturated to `±(2^31 - 1)`, and whether it saturated.
fn round_sat(acc: i128) -> (i32, bool) {
    let q = acc >> 31;
    let rem = acc & ((1i128 << 31) - 1);
    let half = 1i128 << 30;
    let r = if rem > half || (rem == half && (q & 1) != 0) {
        q + 1
    } else {
        q
    };
    let max = i32::MAX as i128;
    if r > max {
        (i32::MAX, true)
    } else if r < -max {
        (-i32::MAX, true)
    } else {
        (r as i32, false)
    }
}

fn oracle(h: &[i32], x: &[i32]) -> (Vec<i32>, u64) {
    let mut sats = 0;
    let y = (0..x.len())
        .map(|n| {
            let acc: i128 = (0..h.len().min(n + 1))
                .map(|k| h[k] as i128 * x[n - k] as i128)
                .sum();
            let (v, s) = round_sat(acc);
            sats += s as u64;
            v
        })
        .collect();
    (y, sats)
}

/// Taps with `sum |h| <= l1_max` real units (`< 2` keeps the accumulator exact), random sign and
/// size, with some taps at the extremes of their range.
fn taps(rng: &mut Rng, len: usize, l1_max: f64, symmetric: bool) -> Vec<i32> {
    let mut raw: Vec<f64> = (0..len)
        .map(|_| match rng.below(6) {
            0 => 0.0,
            1 => 1.0,
            2 => -1.0,
            _ => (rng.next() >> 11) as f64 / (1u64 << 53) as f64 * 2.0 - 1.0,
        })
        .collect();
    if symmetric {
        for k in 0..len / 2 {
            raw[len - 1 - k] = raw[k];
        }
    }
    let l1: f64 = raw.iter().map(|v| v.abs()).sum();
    let scale = if l1 > 0.0 { l1_max / l1 } else { 1.0 };
    raw.iter()
        .map(|&v| {
            (v * scale * 2147483648.0)
                .round()
                .clamp(-2147483647.0, 2147483647.0) as i32
        })
        .collect()
}

fn inputs(rng: &mut Rng, len: usize) -> Vec<i32> {
    (0..len)
        .map(|_| match rng.below(8) {
            0 => i32::MAX,
            1 => i32::MIN,
            2 => -i32::MAX,
            3 => 0,
            4 => (rng.below(2001) as i32) - 1000,
            _ => rng.next() as i32,
        })
        .collect()
}

fn run(prepare: &str, h: &[i32], x: &[i32]) -> (Vec<i32>, u64) {
    let mut ws = vec![0i32; 3 * h.len() + 8];
    let cfg = FixedQ31DirectConfig {
        max_ir_len: h.len(),
    };
    let mut c = match prepare {
        "default" => FixedQ31DirectConvolver::prepare(h, cfg, &mut ws),
        "folded" => FixedQ31DirectConvolver::prepare_folded(h, cfg, &mut ws),
        _ => FixedQ31DirectConvolver::prepare_unfolded(h, cfg, &mut ws),
    }
    .unwrap();
    let mut y = vec![0i32; x.len()];
    // Uneven host blocks.
    let mut at = 0;
    let mut k = 1;
    while at < x.len() {
        let n = k.min(x.len() - at);
        c.process_block(&x[at..at + n], &mut y[at..at + n]).unwrap();
        at += n;
        k = k % 37 + 1;
    }
    (y, c.saturation_count())
}

#[test]
fn direct_engine_is_bit_exact_against_an_i128_oracle_when_the_accumulator_is_exact() {
    let mut rng = Rng(0xE1AC7_0AC1E);
    let mut cases = 0;
    let mut saturating_cases = 0;
    for &len in &[1usize, 2, 3, 4, 5, 8, 9, 16, 31, 32, 33, 64, 100] {
        for symmetric in [false, true] {
            for &l1_max in &[0.3f64, 1.0, 1.99, 1.999] {
                let h = taps(&mut rng, len, l1_max, symmetric);
                let x = inputs(&mut rng, 300);
                let (want, want_sats) = oracle(&h, &x);
                for mode in ["default", "folded", "unfolded"] {
                    let (got, sats) = run(mode, &h, &x);
                    assert_eq!(
                        got, want,
                        "len {len} symmetric {symmetric} l1 {l1_max} {mode}: output differs from the exact oracle"
                    );
                    assert_eq!(sats, want_sats, "len {len} {mode}: saturation count");
                }
                cases += 1;
                saturating_cases += (want_sats > 0) as usize;
            }
        }
    }
    println!("{cases} filters, {saturating_cases} of them with saturating outputs");
    assert!(
        saturating_cases > 5,
        "the extremes must reach the saturation path"
    );
}
