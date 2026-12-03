// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! Without the `approx-q31-direct` feature nothing changes: a Type I filter that the cost model
//! sends to the direct engine (up to about 230 taps on the ESP32-C6 profile) still runs the exact
//! engine, bit for bit; past that length the hybrid takes over (`tests/auto_convolver.rs`).
#![cfg(all(feature = "auto", rtconv_q31, not(feature = "approx-q31-direct")))]

use rtconv_simd::auto::{AutoConvolver, AutoEngine, engine_len_q31};
use rtconv_simd::{FixedQ31DirectConfig, FixedQ31DirectConvolver};

#[test]
fn type1_filter_stays_on_the_exact_engine_by_default() {
    // Triangular Type I low-pass of 199 taps (odd length, even-symmetric), sum below 1.0.
    const TAPS: usize = 199;
    let h: Vec<i32> = (0..TAPS as i32)
        .map(|k| (k.min(TAPS as i32 - 1 - k) + 1) << 17)
        .collect();
    let mut s = 0x1234_5678u32;
    let x: Vec<i32> = (0..3000)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 17;
            s ^= s << 5;
            (s as i32) >> 1
        })
        .collect();
    let mut ws = vec![0i32; engine_len_q31(TAPS)];
    let mut c = AutoConvolver::prepare_q31_domain(TAPS, |i| h[i], 0, &mut ws).unwrap();
    assert_eq!(c.info().engine, AutoEngine::FixedQ31Direct);
    let mut y = vec![0i32; x.len()];
    c.process_i32(&x, &mut y).unwrap();
    let mut we = vec![0i32; 3 * TAPS];
    let cfg = FixedQ31DirectConfig { max_ir_len: TAPS };
    let mut e = FixedQ31DirectConvolver::prepare_unfolded(&h, cfg, &mut we).unwrap();
    let mut want = vec![0i32; x.len()];
    e.process_block(&x, &mut want).unwrap();
    assert_eq!(y, want, "default build must stay bit-exact");
}
