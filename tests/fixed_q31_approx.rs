// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics) and contributors
// SPDX-License-Identifier: MPL-2.0

//! Opt-in approximate Q1.31 direct engine (`FixedQ31ApproxDirectConvolver`): bounded error
//! against an independent `i128` oracle, block-partition invariance, saturation instead of
//! wrap-around, accumulator headroom at the `‖h‖₁` limit, and typed refusals.
#![cfg(rtconv_q31)]

use rtconv_simd::{
    ConvError, FixedQ31ApproxDirectConfig, FixedQ31ApproxDirectConvolver, FixedQ31DirectConfig,
    FixedQ31DirectConvolver,
};

struct Rng(u32);
impl Rng {
    fn next(&mut self) -> u32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 17;
        self.0 ^= self.0 << 5;
        self.0
    }
    /// Uniform in `[-1, 1)` scaled to `amp` of full scale, as Q1.31.
    fn q31(&mut self, amp: f64) -> i32 {
        ((self.next() as i32) as f64 * amp) as i32
    }
}

/// Even-symmetric (Type I) taps with `‖h‖₁ ≤ l1` (real value).
fn type1_taps(rng: &mut Rng, len: usize, l1: f64) -> Vec<i32> {
    let amp = l1 / len as f64;
    let mut h = vec![0i32; len];
    for k in 0..=len / 2 {
        h[k] = rng.q31(amp);
        h[len - 1 - k] = h[k];
    }
    h
}

/// Independent reference: `RNE(Σ h[k]·x[n−k] / 2^31)` in `i128`, no saturation.
fn oracle(h: &[i32], x: &[i32]) -> Vec<i64> {
    (0..x.len())
        .map(|n| {
            let acc: i128 = h
                .iter()
                .enumerate()
                .filter(|&(k, _)| k <= n)
                .map(|(k, &c)| c as i128 * x[n - k] as i128)
                .sum();
            let q = acc >> 31;
            let rem = acc & ((1 << 31) - 1);
            let half = 1i128 << 30;
            (if rem > half || (rem == half && q & 1 == 1) {
                q + 1
            } else {
                q
            }) as i64
        })
        .collect()
}

fn approx<'a>(h: &[i32], ws: &'a mut [i32]) -> FixedQ31ApproxDirectConvolver<'a> {
    let cfg = FixedQ31ApproxDirectConfig {
        max_ir_len: h.len(),
    };
    FixedQ31ApproxDirectConvolver::prepare(h, cfg, ws).unwrap()
}

fn ws(len: usize) -> Vec<i32> {
    vec![0; FixedQ31ApproxDirectConvolver::workspace_len(len)]
}

#[test]
fn error_stays_within_the_reported_bound_against_the_oracle() {
    let mut rng = Rng(0xA11CE);
    for len in [1usize, 3, 5, 7, 9, 33, 127, 255] {
        let h = type1_taps(&mut rng, len, 0.9);
        let x: Vec<i32> = (0..2000).map(|_| rng.q31(0.99)).collect();
        let want = oracle(&h, &x);
        let mut w = ws(len);
        let mut c = approx(&h, &mut w);
        let bound = c.capabilities().error_bound_lsb as i64;
        let mut y = vec![0i32; x.len()];
        c.process_block(&x, &mut y).unwrap();
        assert_eq!(c.saturation_count(), 0, "len {len} saturated");
        let worst = y
            .iter()
            .zip(&want)
            .map(|(&a, &b)| (a as i64 - b).abs())
            .max()
            .unwrap();
        assert!(
            worst <= bound,
            "len {len}: error {worst} LSB > bound {bound}"
        );
    }
}

#[test]
fn error_is_a_small_downward_bias_for_the_255_tap_crossover() {
    // Triangular Type I low-pass of the device scenario: sum 1.0.
    let h: Vec<i32> = (0..255)
        .map(|k: i32| ((if k <= 127 { k } else { 254 - k }) + 1) << 17)
        .collect();
    let mut rng = Rng(0xBEEF);
    let x: Vec<i32> = (0..4000).map(|_| rng.q31(0.5)).collect();
    let want = oracle(&h, &x);
    let mut w = ws(255);
    let mut c = approx(&h, &mut w);
    let mut y = vec![0i32; x.len()];
    c.process_block(&x, &mut y).unwrap();
    let errs: Vec<i64> = y.iter().zip(&want).map(|(&a, &b)| a as i64 - b).collect();
    let mean = errs.iter().sum::<i64>() as f64 / errs.len() as f64;
    let m = 127.0;
    // Documented bias: about -2·(L/2 + 1) LSB (floor of each of the 128 products).
    assert!(
        (-1.3 * 2.0 * (m + 1.0)..=-0.7 * 2.0 * (m + 1.0)).contains(&mean),
        "mean error {mean} LSB"
    );
    assert!(
        errs.iter()
            .all(|e| e.unsigned_abs() <= c.capabilities().error_bound_lsb)
    );
}

#[test]
fn silence_stays_exactly_zero() {
    let mut rng = Rng(7);
    let h = type1_taps(&mut rng, 255, 0.9);
    let mut w = ws(255);
    let mut c = approx(&h, &mut w);
    let mut y = vec![1i32; 640];
    c.process_block(&vec![0i32; 640], &mut y).unwrap();
    assert!(y.iter().all(|&v| v == 0));
}

#[test]
fn output_does_not_depend_on_how_the_stream_is_split_into_blocks() {
    let mut rng = Rng(0x5EED);
    for len in [1usize, 3, 4 + 1, 8 + 1, 127, 255] {
        let h = type1_taps(&mut rng, len, 0.9);
        let x: Vec<i32> = (0..1000).map(|_| rng.q31(0.99)).collect();
        let mut w0 = ws(len);
        let mut whole = approx(&h, &mut w0);
        let mut want = vec![0i32; x.len()];
        whole.process_block(&x, &mut want).unwrap();
        for block in [1usize, 2, 3, 4, 7, 63, 64, 65, 100, 256] {
            let mut w1 = ws(len);
            let mut c = approx(&h, &mut w1);
            let mut y = vec![0i32; x.len()];
            for (xi, yi) in x.chunks(block).zip(y.chunks_mut(block)) {
                c.process_block(xi, yi).unwrap();
            }
            assert_eq!(y, want, "len {len}, block {block}");
        }
    }
}

#[test]
fn saturates_symmetrically_instead_of_wrapping() {
    // Five taps of 0.24 (sum 1.2): a full-scale DC input must clip, not flip sign.
    let h = vec![(0.24 * 2147483648.0) as i32; 5];
    for (dc, want) in [
        (i32::MAX, i32::MAX),
        (-i32::MAX, -i32::MAX),
        (i32::MIN, -i32::MAX),
    ] {
        let mut w = ws(5);
        let mut c = approx(&h, &mut w);
        let x = vec![dc; 64];
        let mut y = vec![0i32; 64];
        c.process_block(&x, &mut y).unwrap();
        assert!(
            y[8..].iter().all(|&v| v == want),
            "dc {dc}: {:?}",
            &y[8..12]
        );
        assert!(c.saturation_count() >= 56);
        // The exact engine clips to the same symmetric limit.
        let mut we = vec![0i32; 3 * 5];
        let mut e =
            FixedQ31DirectConvolver::prepare(&h, FixedQ31DirectConfig { max_ir_len: 5 }, &mut we)
                .unwrap();
        let mut ye = vec![0i32; 64];
        e.process_block(&x, &mut ye).unwrap();
        assert_eq!(y[8..], ye[8..]);
    }
}

#[test]
fn accumulator_has_headroom_at_the_l1_limit() {
    // ‖h‖₁ just under 4.0 with a constant full-scale input of either sign: the 32-bit
    // accumulator must not overflow (debug builds panic on overflow) and the output clips.
    for len in [3usize, 255] {
        let tap = (3.99 * 2147483648.0 / len as f64) as i32;
        let h = vec![tap; len];
        for dc in [i32::MAX, i32::MIN] {
            let mut w = ws(len);
            let mut c = approx(&h, &mut w);
            let x = vec![dc; 700];
            let mut y = vec![0i32; 700];
            c.process_block(&x, &mut y).unwrap();
            let want = if dc > 0 { i32::MAX } else { -i32::MAX };
            assert!(y[len..].iter().all(|&v| v == want), "len {len}, dc {dc}");
        }
    }
}

#[test]
fn refuses_what_it_cannot_do_accurately() {
    let cfg = |n| FixedQ31ApproxDirectConfig { max_ir_len: n };
    let mut w = ws(256);
    let unsupported = |r: Result<FixedQ31ApproxDirectConvolver<'_>, ConvError>| {
        matches!(r, Err(ConvError::UnsupportedFilter { .. }))
    };
    // Even length.
    assert!(unsupported(FixedQ31ApproxDirectConvolver::prepare(
        &[1 << 20; 8],
        cfg(8),
        &mut w
    )));
    // Odd length, not symmetric.
    assert!(unsupported(FixedQ31ApproxDirectConvolver::prepare(
        &[1, 2, 3, 4, 5],
        cfg(5),
        &mut w
    )));
    // ‖h‖₁ = 9 · 0.9 = 8.1 would overflow the accumulator.
    assert!(unsupported(FixedQ31ApproxDirectConvolver::prepare(
        &[(0.9 * 2147483648.0) as i32; 9],
        cfg(9),
        &mut w
    )));
    // Usual contract errors.
    assert_eq!(
        FixedQ31ApproxDirectConvolver::prepare(&[], cfg(5), &mut w).err(),
        Some(ConvError::EmptyIr)
    );
    assert_eq!(
        FixedQ31ApproxDirectConvolver::prepare(&[1; 7], cfg(5), &mut w).err(),
        Some(ConvError::IrTooLong {
            ir_len: 7,
            max_ir_len: 5
        })
    );
    let mut small = vec![0i32; 10];
    assert!(matches!(
        FixedQ31ApproxDirectConvolver::prepare(&[1; 5], cfg(5), &mut small),
        Err(ConvError::WorkspaceTooSmall { .. })
    ));
    let mut c = FixedQ31ApproxDirectConvolver::prepare(&[1; 5], cfg(5), &mut w).unwrap();
    assert!(matches!(
        c.process_block(&[0; 4], &mut [0; 3]),
        Err(ConvError::MismatchedBufferLength { .. })
    ));
}

#[test]
fn reset_clears_history_and_counter() {
    let h = vec![(0.24 * 2147483648.0) as i32; 5];
    let mut w = ws(5);
    let mut c = approx(&h, &mut w);
    let mut y = vec![0i32; 32];
    c.process_block(&[i32::MAX; 32], &mut y).unwrap();
    assert!(c.saturation_count() > 0);
    c.reset();
    assert_eq!(c.saturation_count(), 0);
    c.process_block(&[0; 32], &mut y).unwrap();
    assert!(y.iter().all(|&v| v == 0), "history survived reset");
    assert_eq!(c.capabilities().products_per_sample, 3);
}
