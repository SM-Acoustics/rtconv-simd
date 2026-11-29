// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics) and contributors
// SPDX-License-Identifier: MPL-2.0

//! Zero-configuration `AutoConvolver`: const workspace sizing matches the engines exactly,
//! engine selection follows the cost model, and artifacts decode + convolve correctly in both
//! the `f32` and the Q1.15 domain, mono and stereo, with `f32` and `i16` I/O.
#![cfg(feature = "auto")]

#[cfg(not(rtconv_no_fpu))]
use rtconv_simd::auto::engine_len_f32_with;
use rtconv_simd::auto::{
    AutoConvolver, AutoEngine, AutoHints, AutoObjective, AutoStereoConvolver, NumericDomain,
    engine_len_f32, engine_len_q15, select_f32, select_f32_with, select_q15, workspace_len_f32,
    workspace_len_q15,
};
use rtconv_simd::fixed::{FixedQ15DirectConfig, FixedQ15DirectConvolver};
use rtconv_simd::{
    ClearancePolicy, CostModel, DirectConfig, DirectConvolver, FirArtifact,
    FixedQ15NonUniformConvolver, HybridConfig, HybridConvolver, NonUniformConvolver,
    NonUniformPlan, OptimizerScratchCell, SimdBackend, SimdFixedFftBackend, optimizer_scratch_len,
};

fn auto_max_block_test(taps: usize, ceiling: usize) -> usize {
    let cap = ceiling.min(32usize.max(taps / 4));
    let mut best = 0;
    for b in rtconv_simd::OPTIMIZER_BLOCK_SIZES {
        if b <= cap && ClearancePolicy::Strategy2.min_offset_samples(b, 64) < taps {
            best = b;
        }
    }
    best
}

fn actual_engine_len_f32(taps: usize) -> usize {
    match select_f32(taps) {
        AutoEngine::Hybrid { block_size } => {
            let fft = SimdFixedFftBackend::new(SimdBackend::scalar());
            HybridConvolver::memory_requirements(
                HybridConfig {
                    head_len: block_size,
                    tail_block_size: block_size,
                    max_ir_len: taps,
                },
                &fft,
            )
            .unwrap()
            .total_f32
        }
        AutoEngine::NonUniform => {
            let fft = SimdFixedFftBackend::new(SimdBackend::scalar());
            let max_b = auto_max_block_test(taps, 8192);
            let mut sc = vec![OptimizerScratchCell::ZERO; optimizer_scratch_len(taps, max_b)];
            let (plan, _) = NonUniformPlan::optimize_with_max_block_size(
                taps,
                64,
                max_b,
                &CostModel::for_target_f32(),
                ClearancePolicy::Strategy2,
                &mut sc,
            )
            .unwrap();
            NonUniformConvolver::memory_requirements(&plan, &fft)
                .unwrap()
                .total_f32
        }
        _ => {
            DirectConvolver::memory_requirements(DirectConfig { max_ir_len: taps })
                .unwrap()
                .total_f32
        }
    }
}

fn actual_engine_len_q15(taps: usize) -> usize {
    match select_q15(taps) {
        AutoEngine::FixedDirect => {
            FixedQ15DirectConvolver::memory_requirements(FixedQ15DirectConfig { max_ir_len: taps })
                .unwrap()
                .total_i16
        }
        _ => {
            let max_b = auto_max_block_test(taps, 1024);
            let mut sc = vec![OptimizerScratchCell::ZERO; optimizer_scratch_len(taps, max_b)];
            let (plan, _) = NonUniformPlan::optimize_with_max_block_size(
                taps,
                64,
                max_b,
                &CostModel::esp32_c6_q15_estimate(),
                ClearancePolicy::Strategy2,
                &mut sc,
            )
            .unwrap();
            FixedQ15NonUniformConvolver::memory_requirements(&plan)
                .unwrap()
                .total_i16
        }
    }
}

#[test]
fn const_sizing_matches_engine_requirements_exactly() {
    // Exact equality for Direct / Hybrid / FixedDirect, and mathematically proven upper bound
    // (`>= actual` with tight documented upper-margin ceiling) for cost-optimized NUPC engines.
    // With PR-C shared real input ring + power-of-two `2 * B_s` output rings, the static
    // `const fn` upper bound stays within ~1.4x–2.0x of the exact post-DP workspace requirement.
    for taps in (1..=600).chain([
        700, 1024, 1500, 2048, 3000, 4096, 5120, 5121, 8191, 8192, 9503, 9504, 16383, 16384, 35391,
        35392, 65536, 131072,
    ]) {
        let f32_len = engine_len_f32(taps);
        let f32_actual = actual_engine_len_f32(taps);
        match select_f32(taps) {
            AutoEngine::NonUniform => {
                assert!(
                    f32_len >= f32_actual,
                    "f32 NUPC bound underflow taps={taps}: bound={f32_len} < actual={f32_actual}"
                );
                assert!(
                    f32_len <= f32_actual * 2 + 8192,
                    "f32 NUPC bound unexpectedly loose taps={taps}: bound={f32_len} actual={f32_actual}"
                );
            }
            _ => assert_eq!(f32_len, f32_actual, "f32 taps={taps}"),
        }

        let q15_len = engine_len_q15(taps);
        let q15_actual = actual_engine_len_q15(taps);
        match select_q15(taps) {
            AutoEngine::FixedDirect => assert_eq!(q15_len, q15_actual, "q15 taps={taps}"),
            _ => {
                assert!(
                    q15_len >= q15_actual,
                    "q15 NUPC bound underflow taps={taps}: bound={q15_len} < actual={q15_actual}"
                );
                assert!(
                    q15_len <= q15_actual * 3 + 2048,
                    "q15 NUPC bound unexpectedly loose taps={taps}: bound={q15_len} actual={q15_actual}"
                );
            }
        }
    }

    // Also verify `AutoConvolver::prepare_f32` and `prepare_q15` succeed in exact `engine_len_*`
    // slices across engine transitions including `AutoEngine::NonUniform` and `FixedNonUniform`.
    for taps in [1usize, 64, 128, 129, 300, 700, 2048, 5121, 8192, 16384] {
        let ir_f = vec![0.001f32; taps];
        // Hardware FPU: f32 engines in an f32 workspace.
        #[cfg(not(rtconv_no_fpu))]
        {
            let mut ws_f = vec![0.0f32; engine_len_f32(taps)];
            let conv_f = AutoConvolver::prepare_f32(&ir_f, &mut ws_f).unwrap();
            assert_eq!(conv_f.info().engine, select_f32(taps));
        }
        // Compact Q1.15 profile (`native-q15`): f32 taps are quantized from their bits into the
        // Q1.15 engines, which need exactly `engine_len_q15` i16 words.
        #[cfg(all(rtconv_no_fpu, not(rtconv_native_q31)))]
        {
            let mut ws_f = vec![0i16; engine_len_q15(taps)];
            let conv_f = AutoConvolver::prepare_f32(&ir_f, &mut ws_f).unwrap();
            assert_eq!(conv_f.info().engine, select_q15(taps));
            assert_eq!(conv_f.info().domain, NumericDomain::FixedQ15);
        }
        // FPU-less default and `native-q31`: the Q1.31 engines in exactly `engine_len_q31` i32
        // words.
        #[cfg(rtconv_native_q31)]
        {
            use rtconv_simd::auto::{engine_len_q31, select_q31};
            let mut ws_f = vec![0i32; engine_len_q31(taps)];
            let conv_f = AutoConvolver::prepare_f32(&ir_f, &mut ws_f).unwrap();
            let want = select_q31(taps);
            // A constant IR is even-symmetric: with the opt-in `approx-q31-direct` feature the odd
            // lengths up to the direct limit run the approximate engine (`select_q31` answers by
            // length only); without it the engine is exactly `select_q31(taps)`.
            #[cfg(feature = "approx-q31-direct")]
            let want = if want == AutoEngine::FixedQ31Direct && taps % 2 == 1 {
                AutoEngine::FixedQ31ApproxDirect
            } else {
                want
            };
            assert_eq!(conv_f.info().engine, want, "taps={taps}");
            assert_eq!(conv_f.info().domain, NumericDomain::FixedQ31);
        }

        let ir_q = vec![16i16; taps];
        let mut ws_q = vec![0i16; engine_len_q15(taps)];
        let conv_q = AutoConvolver::prepare_q15(&ir_q, 0, &mut ws_q).unwrap();
        assert_eq!(conv_q.info().engine, select_q15(taps));
    }
}

#[test]
fn workspace_len_covers_every_shorter_ir() {
    for max in [
        1usize, 50, 128, 129, 173, 174, 500, 900, 2000, 3000, 5120, 5121, 10_000, 40_000,
    ] {
        let wf = workspace_len_f32(max);
        let wq = workspace_len_q15(max);
        for taps in 1..=max {
            assert!(
                engine_len_f32(taps) + taps <= wf,
                "f32 max={max} taps={taps}"
            );
            assert!(
                engine_len_q15(taps) + 2 * taps <= wq,
                "q15 max={max} taps={taps}"
            );
        }
    }
}

#[test]
fn const_generic_workspace_len_evaluates_at_131072_taps() {
    use rtconv_simd::auto::{AutoWorkspace, workspace_len};

    // Compile-time evaluation of `workspace_len(131_072)` inside a const generic parameter.
    struct CheckConst<const N: usize>;
    let _check = CheckConst::<{ workspace_len(131_072) }>;
    let _check_f32 = CheckConst::<{ workspace_len_f32(131_072) }>;
    let _check_q15 = CheckConst::<{ workspace_len_q15(131_072) }>;
    let _ = core::mem::size_of::<AutoWorkspace<{ workspace_len(131_072) }>>();

    // Exhaustively verify that the O(1) `worst_engine_len_f32` bounds the brute-force maximum up
    // to 131_072 taps. It is not tight there: the default objective picks the hybrid
    // (528,894 words) but another callback length picks the non-uniform engine, whose bound is
    // larger, and the workspace has to hold either. Below the non-uniform gate (49,152 taps) the
    // bound is exactly the selected engine's need.
    let brute_max = (1..=131_072usize).map(engine_len_f32).max().unwrap();
    let bound = workspace_len_f32(131_072) - 131_072;
    assert!(
        bound >= brute_max,
        "bound {bound} < brute-force maximum {brute_max}"
    );
    assert!(
        bound * 5 <= brute_max * 8,
        "bound {bound} is more than 8/5 of the brute-force maximum {brute_max}"
    );
}

#[test]
fn selection_follows_cost_model() {
    assert_eq!(select_f32(1), AutoEngine::Direct);
    assert_eq!(select_f32(32), AutoEngine::Direct);
    assert!(matches!(select_f32(512), AutoEngine::Hybrid { .. }));
    assert!(matches!(select_f32(1024), AutoEngine::Hybrid { .. }));
    // Medium and long IRs stay on the hybrid, whose worst callback is far below the non-uniform
    // engine's up to tens of thousands of taps (measured, #30); the block grows with the length.
    // The non-uniform engine takes over only for very long filters.
    #[cfg(any(
        all(
            any(target_arch = "x86", target_arch = "x86_64"),
            not(target_feature = "avx2")
        ),
        not(any(target_arch = "x86", target_arch = "x86_64"))
    ))]
    {
        assert_eq!(select_f32(16384), AutoEngine::Hybrid { block_size: 256 });
        assert_eq!(select_f32(262_144), AutoEngine::NonUniform);
    }
    assert!(matches!(select_f32(8192), AutoEngine::Hybrid { .. }));
    assert!(matches!(select_f32(16384), AutoEngine::Hybrid { .. }));
    // With the mean-load objective the non-uniform engine wins from about 64k taps.
    let mean = AutoHints::DEFAULT.with_objective(AutoObjective::MeanLoad);
    assert!(matches!(
        select_f32_with(16384, &mean),
        AutoEngine::Hybrid { .. }
    ));
    assert_eq!(select_f32_with(262_144, &mean), AutoEngine::NonUniform);
    assert_eq!(select_q15(128), AutoEngine::FixedDirect);
    assert_eq!(select_q15(129), AutoEngine::FixedNonUniform);
}

fn oracle(ir: &[f64], x: &[f64]) -> Vec<f64> {
    (0..x.len())
        .map(|n| (0..ir.len().min(n + 1)).map(|k| ir[k] * x[n - k]).sum())
        .collect()
}

fn snr(reference: &[f64], actual: impl Iterator<Item = f64>) -> f64 {
    let (mut e2, mut s2) = (0.0, 0.0);
    for (r, a) in reference.iter().zip(actual) {
        e2 += (r - a) * (r - a);
        s2 += r * r;
    }
    10.0 * (s2 / e2.max(1e-300)).log10()
}

fn signal(len: usize, seed: u64, gain: f64) -> Vec<f64> {
    let mut x = seed;
    (0..len)
        .map(|_| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            ((x >> 11) as f64 / (1u64 << 53) as f64 * 2.0 - 1.0) * gain
        })
        .collect()
}

/// Stereo IEEE-float WAV writer (rePhase "32 bits IEEE stereo" layout).
fn wav_f32_stereo(l: &[f64], r: &[f64]) -> Vec<u8> {
    let mut data = Vec::new();
    for (a, b) in l.iter().zip(r) {
        data.extend_from_slice(&(*a as f32).to_le_bytes());
        data.extend_from_slice(&(*b as f32).to_le_bytes());
    }
    let mut v = Vec::new();
    v.extend_from_slice(b"RIFF");
    v.extend_from_slice(&(36 + data.len() as u32).to_le_bytes());
    v.extend_from_slice(b"WAVEfmt ");
    v.extend_from_slice(&16u32.to_le_bytes());
    v.extend_from_slice(&3u16.to_le_bytes());
    v.extend_from_slice(&2u16.to_le_bytes());
    v.extend_from_slice(&48_000u32.to_le_bytes());
    v.extend_from_slice(&(48_000u32 * 8).to_le_bytes());
    v.extend_from_slice(&8u16.to_le_bytes());
    v.extend_from_slice(&32u16.to_le_bytes());
    v.extend_from_slice(b"data");
    v.extend_from_slice(&(data.len() as u32).to_le_bytes());
    v.extend_from_slice(&data);
    v
}

fn fir(len: usize, seed: u64, peak: f64) -> Vec<f64> {
    // Linear-phase-like FIR with a centered peak, like a rePhase correction filter.
    let noise = signal(len, seed, 1.0);
    let mid = len / 2;
    (0..len)
        .map(|k| {
            let d = (k as f64 - mid as f64).abs();
            let env = (-d * 8.0 / len as f64).exp();
            if k == mid {
                peak
            } else {
                0.2 * peak * env * noise[k]
            }
        })
        .map(|v| (v as f32) as f64)
        .collect()
}

/// `f32` auto engines exist only with a hardware FPU (not under `native-q15`).
#[cfg(not(rtconv_no_fpu))]
#[test]
fn f32_domain_stereo_wav_end_to_end_with_fragmented_blocks() {
    for taps in [48usize, 700, 3000] {
        let (l, r) = (fir(taps, 1, 0.8), fir(taps, 2, 0.5));
        let bytes = wav_f32_stereo(&l, &r);
        let mut ws = vec![0.0f32; 2 * workspace_len_f32(taps)];
        let mut st = AutoStereoConvolver::from_bytes(&bytes, &mut ws).unwrap();
        let info = st.left().info();
        assert_eq!(info.domain, NumericDomain::Float32);
        assert_eq!(info.engine, select_f32(taps));
        assert_eq!(
            (info.taps, info.latency_samples, info.sample_rate),
            (taps, 0, Some(48_000))
        );

        let x = signal(5000, 7, 0.5);
        let xf: Vec<f32> = x.iter().map(|&v| v as f32).collect();
        let (mut yl, mut yr) = (vec![0.0f32; x.len()], vec![0.0f32; x.len()]);
        let mut pos = 0;
        for (i, n) in [1usize, 31, 64, 100, 7, 256].iter().cycle().enumerate() {
            if pos >= x.len() || i > 10_000 {
                break;
            }
            let n = (*n).min(x.len() - pos);
            let (a, b) = (pos, pos + n);
            st.process_f32(&xf[a..b], &xf[a..b], &mut yl[a..b], &mut yr[a..b])
                .unwrap();
            pos = b;
        }
        let xq: Vec<f64> = xf.iter().map(|&v| v as f64).collect();
        assert!(
            snr(&oracle(&l, &xq), yl.iter().map(|&v| v as f64)) > 100.0,
            "L taps={taps}"
        );
        assert!(
            snr(&oracle(&r, &xq), yr.iter().map(|&v| v as f64)) > 100.0,
            "R taps={taps}"
        );
    }
}

#[test]
fn q15_domain_end_to_end_with_gain_above_unity() {
    // Boosting EQ: centre tap 1.6 (> 0 dBFS), loaded in the FPU-less domain.
    for taps in [100usize, 1500] {
        let h = fir(taps, 3, 1.6);
        let bytes = wav_f32_stereo(&h, &h);
        let art = FirArtifact::parse(&bytes).unwrap();
        let mut ws = vec![0i16; workspace_len_q15(taps)];
        let mut conv = AutoConvolver::from_artifact(&art, 0, &mut ws).unwrap();
        let info = conv.info();
        assert_eq!(info.domain, NumericDomain::FixedQ15);
        assert_eq!(info.engine, select_q15(taps));
        assert_eq!(info.gain_shift, 1);

        // Input level scaled by the filter's RMS gain so the boosted output stays well below
        // full scale (the oracle is unclipped).
        let l2 = h.iter().map(|v| v * v).sum::<f64>().sqrt();
        let x = signal(4000, 9, 0.15 / l2);
        let xq: Vec<i16> = x.iter().map(|&v| (v * 32768.0).round() as i16).collect();
        let mut y = vec![0i16; x.len()];
        for (xi, yo) in xq.chunks(37).zip(y.chunks_mut(37)) {
            conv.process_i16(xi, yo).unwrap();
        }
        let xr: Vec<f64> = xq.iter().map(|&v| v as f64 / 32768.0).collect();
        let reference = oracle(&h, &xr);
        let s = snr(&reference, y.iter().map(|&v| v as f64 / 32768.0));
        // Ceiling: one Q15 output rounding, minus `gain_shift` bits lost to headroom.
        let ideal: Vec<f64> = reference
            .iter()
            .map(|&r| ((r * 16384.0).round() * 2.0) / 32768.0)
            .collect();
        let ceiling = snr(&reference, ideal.into_iter());
        println!(
            "q15 auto taps={taps} engine={:?} snr={s:.2} dB ceiling={ceiling:.2} dB",
            info.engine
        );
        // Q1.15 coefficient rounding of the direct path costs a few dB below the output ceiling.
        assert!(
            s > ceiling - 6.0 && s > 65.0,
            "taps={taps} snr={s:.2} ceiling={ceiling:.2}"
        );
        assert_eq!(conv.saturation_count(), 0);

        // f32 I/O on the Q1.15 engine produces the same samples.
        conv.reset();
        let xf: Vec<f32> = xq.iter().map(|&v| v as f32 / 32768.0).collect();
        let mut yf = vec![0.0f32; x.len()];
        conv.process_f32(&xf, &mut yf).unwrap();
        for (a, b) in y.iter().zip(&yf) {
            assert_eq!(*a as f32 / 32768.0, *b);
        }
    }
}

#[cfg(not(rtconv_no_fpu))]
#[test]
fn i16_io_on_f32_engine_and_interleaved_stereo() {
    let taps = 400;
    let (l, r) = (fir(taps, 4, 0.7), fir(taps, 5, 0.3));
    let bytes = wav_f32_stereo(&l, &r);
    let mut ws = vec![0.0f32; 2 * workspace_len_f32(taps)];
    let mut st = AutoStereoConvolver::from_bytes(&bytes, &mut ws).unwrap();
    let x = signal(3000, 11, 0.4);
    let xq: Vec<i16> = x.iter().map(|&v| (v * 32768.0).round() as i16).collect();
    let mut inter: Vec<i16> = xq.iter().flat_map(|&v| [v, v]).collect();
    st.process_interleaved_i16(&mut inter).unwrap();
    let xr: Vec<f64> = xq.iter().map(|&v| v as f64 / 32768.0).collect();
    let (rl, rr) = (oracle(&l, &xr), oracle(&r, &xr));
    for (i, (a, b)) in rl.iter().zip(&rr).enumerate() {
        assert!((inter[2 * i] as f64 / 32768.0 - a).abs() <= 1.0 / 32768.0);
        assert!((inter[2 * i + 1] as f64 / 32768.0 - b).abs() <= 1.0 / 32768.0);
    }
    assert!(st.process_interleaved_i16(&mut inter[..3]).is_err());
}

#[test]
fn mono_artifact_feeds_both_stereo_channels_and_errors_are_typed() {
    // Native domain of the build: f32 with an FPU, Q1.31 without one (and under `native-q31`),
    // Q1.15 in the compact `native-q15` profile (0.5 / 0.25 and their products are exact in
    // all three).
    use rtconv_simd::auto::{NativeElem, workspace_len};
    let text = b"0.5\n0.25\n";
    let mut ws = vec![NativeElem::default(); 2 * workspace_len(2)];
    let mut st = AutoStereoConvolver::from_bytes(text, &mut ws).unwrap();
    let (mut a, mut b) = ([0.0f32; 3], [0.0f32; 3]);
    st.process_f32(&[1.0, 0.0, 0.0], &[0.0, 1.0, 0.0], &mut a, &mut b)
        .unwrap();
    assert_eq!(a, [0.5, 0.25, 0.0]);
    assert_eq!(b, [0.0, 0.5, 0.25]);

    let mut tiny = [NativeElem::default(); 3];
    assert!(matches!(
        AutoConvolver::from_bytes(text, 0, &mut tiny),
        Err(rtconv_simd::ConvError::WorkspaceTooSmall { .. })
    ));
    // Ample workspace (64 words, or the minimum for the build when it is larger: the opt-in
    // `approx-q31-direct` feature needs 69 words even for a 2-tap IR): the only error left is
    // the missing channel.
    let mut ws = vec![NativeElem::default(); 64.max(workspace_len(2))];
    assert!(matches!(
        AutoConvolver::from_bytes(text, 1, &mut ws),
        Err(rtconv_simd::ConvError::Artifact(_))
    ));
}

#[test]
fn native_elem_matches_native_domain() {
    use rtconv_simd::auto::{AutoElem, HAS_HARDWARE_FPU, NATIVE_DOMAIN, NativeElem};
    assert_eq!(<NativeElem as AutoElem>::DOMAIN, NATIVE_DOMAIN);
    assert_eq!(HAS_HARDWARE_FPU, NATIVE_DOMAIN == NumericDomain::Float32);
}

/// Host mirror of the `hardware/esp32c6` harness `compact-q15` scenario: 300-tap raw `f32`
/// `.bin` artifact loaded in the Q1.15 domain (the compact profile). The default harness
/// scenario (Q1.31) is mirrored in `q31_domain::esp32c6_default_harness_scenario_on_host`.
#[test]
fn esp32c6_harness_scenario_on_host() {
    let mut bin = Vec::new();
    for k in 0..300 {
        let v: f32 = match k {
            0 => 0.5,
            200 => -0.25,
            _ => 0.0,
        };
        bin.extend_from_slice(&v.to_le_bytes());
    }
    let mut ws = vec![0i16; workspace_len_q15(300)];
    let mut conv = AutoConvolver::from_bytes(&bin, 0, &mut ws).unwrap();
    assert_eq!(conv.info().engine, AutoEngine::FixedNonUniform);
    let mut x = [0i16; 32];
    let mut y = [0i16; 32];
    x[0] = 16384;
    for block in 0..8 {
        conv.process_i16(&x, &mut y).unwrap();
        x[0] = 0;
        if block == 0 {
            assert!((y[0] - 8192).abs() <= 1, "y0={}", y[0]);
        }
        if block == 6 {
            assert!((y[8] + 4096).abs() <= 1, "y200={}", y[8]);
        }
    }
}

#[cfg(not(rtconv_no_fpu))]
#[test]
fn f32_auto_selects_optimized_nonuniform_on_long_ir_oracle_snr() {
    // The non-uniform engine is the mean-load choice for very long filters (the default
    // objective keeps the hybrid up to about 128k taps).
    let taps = 98_304usize;
    let hints = AutoHints::DEFAULT.with_objective(AutoObjective::MeanLoad);
    let h = fir(taps, 42, 0.75);
    let hf: Vec<f32> = h.iter().map(|&v| v as f32).collect();
    let mut ws = vec![0.0f32; engine_len_f32_with(taps, &hints)];
    let mut conv = AutoConvolver::prepare_f32_with(&hf, &mut ws, &hints).unwrap();
    assert_eq!(conv.info().domain, NumericDomain::Float32);
    assert_eq!(conv.info().engine, AutoEngine::NonUniform);
    assert_eq!(conv.info().latency_samples, 0);

    let x = signal(6_000, 99, 0.4);
    let xf: Vec<f32> = x.iter().map(|&v| v as f32).collect();
    let mut y = vec![0.0f32; xf.len()];
    let mut pos = 0usize;
    for &n in [1usize, 31, 64, 100, 7, 256, 513].iter().cycle() {
        if pos >= xf.len() {
            break;
        }
        let n = n.min(xf.len() - pos);
        conv.process_f32(&xf[pos..pos + n], &mut y[pos..pos + n])
            .unwrap();
        pos += n;
    }

    let xq: Vec<f64> = xf.iter().map(|&v| v as f64).collect();
    let reference = oracle(&h, &xq);
    let s = snr(&reference, y.iter().map(|&v| v as f64));
    assert!(
        s > 100.0,
        "AutoConvolver f32 NonUniform 16k oracle SNR = {s:.2} dB (expected > 100 dB)"
    );

    // Verify reset() clears state cleanly and reproduces identical output.
    conv.reset();
    let mut y2 = vec![0.0f32; 512];
    conv.process_f32(&xf[..512], &mut y2).unwrap();
    for (i, (&a, &b)) in y[..512].iter().zip(&y2).enumerate() {
        assert!((a - b).abs() < 1e-6, "reset mismatch at {i}: {a} vs {b}");
    }
}

#[test]
fn q15_auto_optimized_nonuniform_long_ir() {
    let taps = 4_096usize;
    let h = fir(taps, 17, 0.8);
    let bytes = wav_f32_stereo(&h, &h);
    let art = FirArtifact::parse(&bytes).unwrap();
    let mut ws = vec![0i16; workspace_len_q15(taps)];
    let mut conv = AutoConvolver::from_artifact(&art, 0, &mut ws).unwrap();
    assert_eq!(conv.info().domain, NumericDomain::FixedQ15);
    assert_eq!(conv.info().engine, AutoEngine::FixedNonUniform);

    let l2 = h.iter().map(|v| v * v).sum::<f64>().sqrt();
    let x = signal(6_000, 23, 0.15 / l2);
    let xq: Vec<i16> = x.iter().map(|&v| (v * 32768.0).round() as i16).collect();
    let mut y = vec![0i16; x.len()];
    for (xi, yo) in xq.chunks(53).zip(y.chunks_mut(53)) {
        conv.process_i16(xi, yo).unwrap();
    }
    let xr: Vec<f64> = xq.iter().map(|&v| v as f64 / 32768.0).collect();
    let reference = oracle(&h, &xr);
    let s = snr(&reference, y.iter().map(|&v| v as f64 / 32768.0));
    assert_eq!(conv.saturation_count(), 0);
    assert!(
        s > 60.0,
        "AutoConvolver Q1.15 optimized NUPC 4k oracle SNR = {s:.2} dB"
    );
}

/// Raw little-endian `f32` mono artifact (rePhase `.bin`).
#[cfg(all(rtconv_no_fpu, not(rtconv_native_q31)))]
fn raw_f32(h: &[f64]) -> Vec<u8> {
    h.iter().flat_map(|&v| (v as f32).to_le_bytes()).collect()
}

/// Compact Q1.15 profile: `prepare_f32` (taps quantized from their IEEE bits, integer-only)
/// prepares exactly the same engine as loading the same taps from a raw `f32` artifact, and
/// both produce bit-identical output, including filters above 0 dBFS (headroom shift).
#[cfg(all(rtconv_no_fpu, not(rtconv_native_q31)))]
#[test]
fn no_fpu_prepare_f32_matches_from_artifact_bit_exactly() {
    for (taps, peak) in [
        (1usize, 0.5),
        (64, 0.8),
        (128, 1.6),
        (129, 0.7),
        (300, 3.3),
        (2048, 0.9),
        (4096, 0.75),
    ] {
        let h = fir(taps, 31 + taps as u64, peak);
        let hf: Vec<f32> = h.iter().map(|&v| v as f32).collect();
        let bytes = raw_f32(&h);

        let mut ws_a = vec![0i16; engine_len_q15(taps)];
        let mut a = AutoConvolver::prepare_f32(&hf, &mut ws_a).unwrap();
        let mut ws_b = vec![0i16; workspace_len_q15(taps)];
        let mut b = AutoConvolver::from_bytes(&bytes, 0, &mut ws_b).unwrap();
        let (ia, ib) = (a.info(), b.info());
        assert_eq!(
            (
                ia.domain,
                ia.engine,
                ia.taps,
                ia.gain_shift,
                ia.latency_samples
            ),
            (
                ib.domain,
                ib.engine,
                ib.taps,
                ib.gain_shift,
                ib.latency_samples
            ),
            "taps={taps}"
        );
        assert_eq!(ia.domain, NumericDomain::FixedQ15);
        let l2 = h.iter().map(|v| v * v).sum::<f64>().sqrt();
        let x = signal(3000, 5, 0.2 / l2.max(1.0));
        let xq: Vec<i16> = x.iter().map(|&v| (v * 32768.0).round() as i16).collect();
        let (mut ya, mut yb) = (vec![0i16; x.len()], vec![0i16; x.len()]);
        let mut pos = 0usize;
        for &n in [1usize, 64, 37, 200].iter().cycle() {
            if pos >= x.len() {
                break;
            }
            let end = (pos + n).min(x.len());
            a.process_i16(&xq[pos..end], &mut ya[pos..end]).unwrap();
            b.process_i16(&xq[pos..end], &mut yb[pos..end]).unwrap();
            pos = end;
        }
        assert_eq!(ya, yb, "taps={taps}");
        assert_eq!(a.saturation_count(), b.saturation_count());
    }
}

#[cfg(all(rtconv_no_fpu, not(rtconv_native_q31)))]
#[test]
fn no_fpu_prepare_f32_rejects_non_finite_and_empty() {
    let mut ws = vec![0i16; engine_len_q15(4)];
    assert!(matches!(
        AutoConvolver::prepare_f32(&[0.5, f32::NAN, 0.0, 0.0], &mut ws),
        Err(rtconv_simd::ConvError::NonFiniteCoefficient { index: 1 })
    ));
    assert!(matches!(
        AutoConvolver::prepare_f32(&[0.5, 0.1, f32::NEG_INFINITY, 0.0], &mut ws),
        Err(rtconv_simd::ConvError::NonFiniteCoefficient { index: 2 })
    ));
    assert!(matches!(
        AutoConvolver::prepare_f32(&[], &mut ws),
        Err(rtconv_simd::ConvError::EmptyIr)
    ));
}

// ------------------------------------------------------------------------------------------
// Q1.31 domain (native on FPU-less targets and with `native-q31`; `fixed-q31` elsewhere)
// ------------------------------------------------------------------------------------------

#[cfg(rtconv_q31)]
mod q31_domain {
    use super::*;
    use rtconv_simd::auto::{engine_len_q31, select_q31, select_q31_with, workspace_len_q31};
    use rtconv_simd::{FixedQ31NonUniformConvolver, NonUniformPlan};

    /// Stereo 48 kHz 32-bit PCM WAV with different pseudo-random IRs per channel.
    fn stereo_pcm32_wav(taps: usize) -> Vec<u8> {
        let mut data = Vec::new();
        for k in 0..taps as i32 {
            let l = ((k * 7919) % 2001 - 1000) << 18;
            let r = if k == 3 {
                1 << 30
            } else {
                ((k * 104_729) % 1001 - 500) << 17
            };
            data.extend_from_slice(&l.to_le_bytes());
            data.extend_from_slice(&r.to_le_bytes());
        }
        let mut wav = Vec::new();
        wav.extend_from_slice(b"RIFF");
        wav.extend_from_slice(&(36 + data.len() as u32).to_le_bytes());
        wav.extend_from_slice(b"WAVEfmt ");
        wav.extend_from_slice(&16u32.to_le_bytes());
        wav.extend_from_slice(&1u16.to_le_bytes()); // PCM
        wav.extend_from_slice(&2u16.to_le_bytes()); // stereo
        wav.extend_from_slice(&48_000u32.to_le_bytes());
        wav.extend_from_slice(&(48_000u32 * 8).to_le_bytes());
        wav.extend_from_slice(&8u16.to_le_bytes());
        wav.extend_from_slice(&32u16.to_le_bytes());
        wav.extend_from_slice(b"data");
        wav.extend_from_slice(&(data.len() as u32).to_le_bytes());
        wav.extend_from_slice(&data);
        wav
    }

    /// `process_interleaved_i32` (in place, one channel at a time through short buffers) is
    /// bit-identical to planar `process_i32` for direct and non-uniform engines, block lengths
    /// that are not multiples of its internal chunk, and distinct per-channel IRs; odd frame
    /// buffers are rejected.
    #[test]
    fn stereo_interleaved_i32_matches_planar() {
        for taps in [100usize, 600] {
            let wav = stereo_pcm32_wav(taps);
            let mut ws_a = vec![0i32; 2 * workspace_len_q31(taps)];
            let mut ws_b = vec![0i32; 2 * workspace_len_q31(taps)];
            let mut inter = AutoStereoConvolver::from_bytes(&wav, &mut ws_a).unwrap();
            let mut planar = AutoStereoConvolver::from_bytes(&wav, &mut ws_b).unwrap();
            assert_eq!(inter.left().info().domain, NumericDomain::FixedQ31);
            let mut seed = 0x2545_f491u32;
            for frames in [37usize, 1, 64, 9, 200] {
                let mut l = vec![0i32; frames];
                let mut r = vec![0i32; frames];
                for v in l.iter_mut().chain(r.iter_mut()) {
                    seed ^= seed << 13;
                    seed ^= seed >> 17;
                    seed ^= seed << 5;
                    *v = (seed as i32) >> 2;
                }
                let mut buf: Vec<i32> = l.iter().zip(&r).flat_map(|(&a, &b)| [a, b]).collect();
                inter.process_interleaved_i32(&mut buf).unwrap();
                let (mut ol, mut or) = (vec![0i32; frames], vec![0i32; frames]);
                planar.process_i32(&l, &r, &mut ol, &mut or).unwrap();
                let want: Vec<i32> = ol.iter().zip(&or).flat_map(|(&a, &b)| [a, b]).collect();
                assert_eq!(buf, want, "taps={taps} frames={frames}");
            }
            assert!(matches!(
                inter.process_interleaved_i32(&mut [0i32; 3]),
                Err(rtconv_simd::ConvError::MismatchedBufferLength { .. })
            ));
        }
    }

    /// Host mirror of the default `hardware/esp32c6` harness scenario (Q1.31 auto path, the
    /// FPU-less default): 300-tap raw `f32` `.bin` artifact, `process_i32` in 32-sample blocks,
    /// `+0.25` at `n = 0` and `-0.125` at `n = 200` within 1 LSB, silence elsewhere.
    #[test]
    fn esp32c6_default_harness_scenario_on_host() {
        let mut bin = Vec::new();
        for k in 0..300 {
            let v: f32 = match k {
                0 => 0.5,
                200 => -0.25,
                _ => 0.0,
            };
            bin.extend_from_slice(&v.to_le_bytes());
        }
        let mut ws = vec![0i32; workspace_len_q31(300)];
        let mut conv = AutoConvolver::from_bytes(&bin, 0, &mut ws).unwrap();
        // 300 taps at 64-sample callbacks: past the direct engine (about 230 taps on the C6),
        // well inside the hybrid's range.
        assert!(matches!(
            conv.info().engine,
            AutoEngine::FixedQ31Hybrid { .. }
        ));
        let mut x = [0i32; 32];
        let mut y = [0i32; 32];
        x[0] = 1 << 30;
        for block in 0..8 {
            conv.process_i32(&x, &mut y).unwrap();
            x[0] = 0;
            for (i, &v) in y.iter().enumerate() {
                let expected = match block * 32 + i {
                    0 => 1 << 29,
                    200 => -(1 << 28),
                    _ => 0,
                };
                assert!(v.abs_diff(expected) <= 1, "n={} y={v}", block * 32 + i);
            }
        }
    }

    const Q31: f64 = 2_147_483_648.0;

    #[test]
    fn q31_const_sizing_covers_engines_and_shorter_irs() {
        for taps in (1..=700).chain([1024, 2048, 4096, 9000, 16384]) {
            let len = engine_len_q31(taps);
            match select_q31(taps) {
                AutoEngine::FixedQ31Direct => {
                    #[cfg(not(feature = "approx-q31-direct"))]
                    assert_eq!(len, 3 * taps, "taps={taps}");
                    // The opt-in approximate engine keeps its own history: exactly the larger of
                    // the two needs, never less than the exact engine's `3 * taps`.
                    #[cfg(feature = "approx-q31-direct")]
                    assert_eq!(
                        len,
                        (3 * taps).max(rtconv_simd::FixedQ31ApproxDirectConvolver::workspace_len(
                            taps
                        )),
                        "taps={taps}"
                    );
                }
                AutoEngine::FixedQ31Hybrid { block_size } => {
                    let exact = rtconv_simd::FixedQ31HybridConvolver::memory_requirements(
                        rtconv_simd::FixedQ31HybridConfig {
                            head_len: block_size,
                            tail_block_size: block_size,
                            max_ir_len: taps,
                        },
                    )
                    .unwrap()
                    .total_i32;
                    assert_eq!(len, exact, "hybrid taps={taps} B={block_size}");
                }
                _ => {
                    let max_b = auto_max_block_test(taps, 1024);
                    let mut sc =
                        vec![OptimizerScratchCell::ZERO; optimizer_scratch_len(taps, max_b)];
                    let (plan, _) = NonUniformPlan::optimize_with_max_block_size(
                        taps,
                        64,
                        max_b,
                        &CostModel::esp32_c6_q15_estimate(),
                        ClearancePolicy::Strategy2,
                        &mut sc,
                    )
                    .unwrap();
                    let actual = FixedQ31NonUniformConvolver::memory_requirements(&plan)
                        .unwrap()
                        .total_i32;
                    assert!(len >= actual, "taps={taps}: bound {len} < actual {actual}");
                }
            }
        }
        for max in [1usize, 255, 256, 257, 900, 5000] {
            let w = workspace_len_q31(max);
            for taps in 1..=max {
                assert!(engine_len_q31(taps) + taps <= w, "max={max} taps={taps}");
            }
        }
        // Direct up to about 230 taps (the ESP32-C6 measurement), then the hybrid; with the
        // opt-in approximate engine the direct family keeps its 256 taps.
        assert_eq!(select_q31(224), AutoEngine::FixedQ31Direct);
        #[cfg(not(feature = "approx-q31-direct"))]
        assert!(matches!(select_q31(256), AutoEngine::FixedQ31Hybrid { .. }));
        #[cfg(feature = "approx-q31-direct")]
        {
            assert_eq!(select_q31(256), AutoEngine::FixedQ31Direct);
            assert!(matches!(select_q31(257), AutoEngine::FixedQ31Hybrid { .. }));
        }
        assert!(matches!(
            select_q31(1024),
            AutoEngine::FixedQ31Hybrid { .. }
        ));
        assert_eq!(
            select_q31_with(8192, &AutoHints::DEFAULT),
            AutoEngine::FixedQ31NonUniform
        );
    }

    /// 24-bit-class end-to-end: f32 stereo WAV (gain above unity) loaded into an `i32`
    /// workspace, `process_i32` with fragmented host blocks, against the exact oracle.
    #[test]
    fn q31_domain_artifact_end_to_end_with_gain_above_unity() {
        for taps in [255usize, 2000] {
            let h = fir(taps, 77 + taps as u64, 1.6);
            let bytes = wav_f32_stereo(&h, &h);
            let mut ws = vec![0i32; workspace_len_q31(taps)];
            let mut conv = AutoConvolver::from_bytes(&bytes, 1, &mut ws).unwrap();
            let info = conv.info();
            assert_eq!(info.domain, NumericDomain::FixedQ31);
            assert_eq!(info.engine, select_q31(taps));
            assert_eq!((info.gain_shift, info.latency_samples), (1, 0));
            let l1: f64 = h.iter().map(|v| v.abs()).sum();
            let x = signal(5000, 3, 0.9 / l1);
            let xq: Vec<i32> = x.iter().map(|&v| (v * Q31).round() as i32).collect();
            let mut y = vec![0i32; x.len()];
            let mut pos = 0;
            for &n in [1usize, 31, 64, 100, 7, 256].iter().cycle() {
                if pos >= x.len() {
                    break;
                }
                let end = (pos + n).min(x.len());
                conv.process_i32(&xq[pos..end], &mut y[pos..end]).unwrap();
                pos = end;
            }
            let xr: Vec<f64> = xq.iter().map(|&v| v as f64 / Q31).collect();
            let reference = oracle(&h, &xr);
            let s = snr(&reference, y.iter().map(|&v| v as f64 / Q31));
            println!(
                "q31 auto taps={taps} engine={:?} snr={s:.2} dB",
                info.engine
            );
            assert!(s > 120.0, "taps={taps} snr={s:.2}");
            assert_eq!(conv.saturation_count(), 0);

            // i16 and f32 I/O on the Q1.31 engine.
            conv.reset();
            let x16: Vec<i16> = xq.iter().map(|&v| (v >> 16) as i16).collect();
            let mut y16 = vec![0i16; x16.len()];
            conv.process_i16(&x16, &mut y16).unwrap();
            conv.reset();
            let xf: Vec<f32> = x16.iter().map(|&v| v as f32 / 32768.0).collect();
            let mut yf = vec![0.0f32; xf.len()];
            conv.process_f32(&xf, &mut yf).unwrap();
            for (a, b) in y16.iter().zip(&yf) {
                assert!((*a as f32 / 32768.0 - b).abs() <= 1.0 / 32768.0);
            }
        }
    }

    /// FPU-less default (`native-q31` on the host): `prepare_f32` (taps from their IEEE bits,
    /// integer-only) prepares the same Q1.31 engine as a raw `f32` artifact and both are
    /// bit-identical.
    #[cfg(rtconv_native_q31)]
    #[test]
    fn native_q31_prepare_f32_matches_from_artifact_bit_exactly() {
        use rtconv_simd::auto::{NATIVE_DOMAIN, workspace_len};
        assert_eq!(NATIVE_DOMAIN, NumericDomain::FixedQ31);
        for (taps, peak) in [(3usize, 0.5), (255, 0.9), (256, 2.2), (1500, 0.8)] {
            let h = fir(taps, 9 + taps as u64, peak);
            let hf: Vec<f32> = h.iter().map(|&v| v as f32).collect();
            let bytes: Vec<u8> = hf.iter().flat_map(|v| v.to_le_bytes()).collect();
            let mut wa = vec![0i32; engine_len_q31(taps)];
            let mut a = AutoConvolver::prepare_f32(&hf, &mut wa).unwrap();
            let mut wb = vec![0i32; workspace_len(taps)];
            let mut b = AutoConvolver::from_bytes(&bytes, 0, &mut wb).unwrap();
            assert_eq!(a.info().engine, b.info().engine);
            assert_eq!(a.info().gain_shift, b.info().gain_shift);
            let x = signal(2000, 4, 0.3);
            let xq: Vec<i32> = x.iter().map(|&v| (v * Q31) as i32).collect();
            let (mut ya, mut yb) = (vec![0i32; x.len()], vec![0i32; x.len()]);
            for (xi, (p, q)) in xq.chunks(37).zip(ya.chunks_mut(37).zip(yb.chunks_mut(37))) {
                a.process_i32(xi, p).unwrap();
                b.process_i32(xi, q).unwrap();
            }
            assert_eq!(ya, yb, "taps={taps}");
        }
    }
}
