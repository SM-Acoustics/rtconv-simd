//! Without the `approx-q31-direct` feature nothing changes: a Type I filter handled by
//! `AutoConvolver` in the Q1.31 domain still runs the exact direct engine, bit for bit.
#![cfg(all(rtconv_q31, not(feature = "approx-q31-direct")))]

use rtconv_simd::auto::{AutoConvolver, AutoEngine, engine_len_q31};
use rtconv_simd::{FixedQ31DirectConfig, FixedQ31DirectConvolver};

#[test]
fn type1_filter_stays_on_the_exact_engine_by_default() {
    // Triangular Type I low-pass, sum 1.0.
    let h: Vec<i32> = (0..255)
        .map(|k: i32| ((if k <= 127 { k } else { 254 - k }) + 1) << 17)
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
    let mut ws = vec![0i32; engine_len_q31(255)];
    let mut c = AutoConvolver::prepare_q31_domain(255, |i| h[i], 0, &mut ws).unwrap();
    assert_eq!(c.info().engine, AutoEngine::FixedQ31Direct);
    let mut y = vec![0i32; x.len()];
    c.process_i32(&x, &mut y).unwrap();
    let mut we = vec![0i32; 3 * 255];
    let cfg = FixedQ31DirectConfig { max_ir_len: 255 };
    let mut e = FixedQ31DirectConvolver::prepare_unfolded(&h, cfg, &mut we).unwrap();
    let mut want = vec![0i32; x.len()];
    e.process_block(&x, &mut want).unwrap();
    assert_eq!(y, want, "default build must stay bit-exact");
}
