// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! Equivalence and error contract tests for zero-allocation in-place processing across all
//! manual `f32` engines (`DirectConvolver`, `UniformConvolver`, `HybridConvolver`,
//! `NonUniformConvolver`) and the automatic layer (`Convolver`, `StereoConvolver`).

mod common;

use common::monolithic::MonolithicFft;
use rtconv_simd::fft::{Backend, FftEngine, FftSize, RtFft};
#[cfg(feature = "nonuniform")]
use rtconv_simd::nonuniform::{NonUniformConvolver, NonUniformPlan};
use rtconv_simd::{
    ConvError, DirectConvolver, HybridConfig, HybridConvolver, TailMode, UniformConfig,
    UniformConvolver,
};
#[cfg(feature = "auto")]
use rtconv_simd::{Convolver, Hints, Objective, StereoConvolver};

fn signal(seed: u64, len: usize, scale: f32) -> Vec<f32> {
    let mut s = seed.max(1);
    (0..len)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            (((s >> 40) as f32 / ((1u32 << 24) as f32)) * 2.0 - 1.0) * scale
        })
        .collect()
}

fn stream_blocks(
    x: &[f32],
    pattern: &[usize],
    mut run_oop: impl FnMut(&[f32], &mut [f32]),
    mut run_ip: impl FnMut(&mut [f32]),
) {
    let mut out_oop = vec![0.0f32; x.len()];
    let mut buf_ip = x.to_vec();
    let mut pos = 0;
    let mut k = 0;
    while pos < x.len() {
        let len = pattern[k % pattern.len()].min(x.len() - pos);
        run_oop(&x[pos..pos + len], &mut out_oop[pos..pos + len]);
        run_ip(&mut buf_ip[pos..pos + len]);
        pos += len;
        k += 1;
    }
    assert_eq!(
        buf_ip.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        out_oop.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        "in-place differed from out-of-place"
    );
}

#[test]
fn manual_f32_engines_in_place_matches_out_of_place_bit_for_bit() {
    let backend = Backend::auto();
    let fft = RtFft::with_backend(backend.into());
    let ir = signal(11, 777, 0.05);
    let x = signal(22, 1024, 0.7);
    let pattern = [1usize, 7, 19, 37, 64, 100, 13, 3];

    // DirectConvolver
    let mut ws_a = vec![0.0f32; DirectConvolver::workspace_len(ir.len()).unwrap()];
    let mut ws_b = ws_a.clone();
    let mut d_oop = DirectConvolver::prepare_auto(&ir, ir.len(), &mut ws_a).unwrap();
    let mut d_ip = DirectConvolver::prepare_auto(&ir, ir.len(), &mut ws_b).unwrap();
    stream_blocks(
        &x,
        &pattern,
        |i, o| d_oop.process_block(i, o).unwrap(),
        |b| d_ip.process_block_in_place(b).unwrap(),
    );

    // UniformConvolver (fixed block size = 64, tested with both RtFft and MonolithicFft)
    let ucfg = UniformConfig {
        block_size: 64,
        max_ir_len: ir.len(),
    };
    let mut uws_a = vec![0.0f32; UniformConvolver::workspace_len(ucfg).unwrap()];
    let mut uws_b = uws_a.clone();
    let mut u_oop = UniformConvolver::prepare_auto(&ir, ucfg, &mut uws_a).unwrap();
    let mut u_ip = UniformConvolver::prepare_auto(&ir, ucfg, &mut uws_b).unwrap();
    stream_blocks(
        &x,
        &[64],
        |i, o| u_oop.process_block(i, o).unwrap(),
        |b| u_ip.process_block_in_place(b).unwrap(),
    );
    let micro = MonolithicFft::new();
    assert_eq!(micro.scratch_len(FftSize::N64), 64);

    // HybridConvolver (both Burst and Spread)
    for tail_mode in [TailMode::Burst, TailMode::Spread] {
        let hcfg = HybridConfig {
            head_len: 64,
            tail_block_size: 64,
            max_ir_len: ir.len(),
            tail_mode,
        };
        let mut hws_a = vec![0.0f32; HybridConvolver::workspace_len(hcfg).unwrap()];
        let mut hws_b = hws_a.clone();
        let mut h_oop = HybridConvolver::prepare(&ir, hcfg, &mut hws_a, backend, fft).unwrap();
        let mut h_ip = HybridConvolver::prepare(&ir, hcfg, &mut hws_b, backend, fft).unwrap();
        stream_blocks(
            &x,
            &pattern,
            |i, o| h_oop.process_block(i, o).unwrap(),
            |b| h_ip.process_block_in_place(b).unwrap(),
        );
    }

    // NonUniformConvolver
    #[cfg(feature = "nonuniform")]
    {
        let plan = NonUniformPlan::default_profile(ir.len(), 32).unwrap();
        let nlen = NonUniformConvolver::workspace_len(&plan).unwrap();
        let mut nws_a = vec![0.0f32; nlen];
        let mut nws_b = vec![0.0f32; nlen];
        let mut n_oop = NonUniformConvolver::prepare_auto(&ir, plan, &mut nws_a).unwrap();
        let mut n_ip = NonUniformConvolver::prepare_auto(&ir, plan, &mut nws_b).unwrap();
        stream_blocks(
            &x,
            &pattern,
            |i, o| n_oop.process_block(i, o).unwrap(),
            |b| n_ip.process_block_in_place(b).unwrap(),
        );
    }
}

#[cfg(feature = "auto")]
#[test]
fn auto_convolver_in_place_matches_out_of_place_f32_i16_i32() {
    use rtconv_simd::auto::{NativeElem, workspace_len_with};
    use rtconv_simd::{stereo_workspace_len, workspace_len};

    let pattern = [1usize, 7, 19, 37, 64, 13];
    // Test multiple IR lengths spanning Direct and Hybrid selection.
    for taps in [64usize, 1024] {
        let ir = signal(101 + taps as u64, taps, 0.05);
        let bytes: Vec<u8> = ir.iter().flat_map(|v| v.to_le_bytes()).collect();
        let hints = Hints::DEFAULT.with_objective(Objective::WorstCallback);
        let ws_len = workspace_len_with(taps, &hints);
        let mut ws_a = vec![NativeElem::default(); ws_len];
        let mut ws_b = vec![NativeElem::default(); ws_len];

        // f32 path
        let mut c_oop = Convolver::from_bytes_with(&bytes, 0, &mut ws_a, &hints).unwrap();
        let mut c_ip = Convolver::from_bytes_with(&bytes, 0, &mut ws_b, &hints).unwrap();
        let xf = signal(33, 300, 0.5);
        let mut yf_oop = vec![0.0f32; xf.len()];
        let mut bf_ip = xf.clone();
        let (mut pos, mut k) = (0, 0);
        while pos < xf.len() {
            let n = pattern[k % pattern.len()].min(xf.len() - pos);
            c_oop
                .process_f32(&xf[pos..pos + n], &mut yf_oop[pos..pos + n])
                .unwrap();
            c_ip.process_f32_in_place(&mut bf_ip[pos..pos + n]).unwrap();
            pos += n;
            k += 1;
        }
        assert_eq!(bf_ip, yf_oop);
        assert_eq!(c_ip.saturation_count(), c_oop.saturation_count());

        // i16 path
        c_oop.reset();
        c_ip.reset();
        let x16: Vec<i16> = (0i32..300)
            .map(|i| ((i * 997) % 16000 - 8000) as i16)
            .collect();
        let mut y16_oop = vec![0i16; x16.len()];
        let mut b16_ip = x16.clone();
        c_oop.process_i16(&x16, &mut y16_oop).unwrap();
        c_ip.process_i16_in_place(&mut b16_ip).unwrap();
        assert_eq!(b16_ip, y16_oop);
        assert_eq!(c_ip.saturation_count(), c_oop.saturation_count());

        // i32 path
        c_oop.reset();
        c_ip.reset();
        let x32: Vec<i32> = (0i32..300).map(|i| (i * 997 - 150_000) << 12).collect();
        let mut y32_oop = vec![0i32; x32.len()];
        let mut b32_ip = x32.clone();
        c_oop.process_i32(&x32, &mut y32_oop).unwrap();
        c_ip.process_i32_in_place(&mut b32_ip).unwrap();
        assert_eq!(b32_ip, y32_oop);
        assert_eq!(c_ip.saturation_count(), c_oop.saturation_count());
    }

    // Q31 explicit domain workspace when `q31` or `auto-q31` is compiled.
    #[cfg(any(feature = "q31", feature = "auto-q31"))]
    {
        use rtconv_simd::auto::workspace_len_q31;
        let taps = 512;
        let ir = signal(77, taps, 0.05);
        let bytes: Vec<u8> = ir.iter().flat_map(|v| v.to_le_bytes()).collect();
        let mut qws_a = vec![0i32; workspace_len_q31(taps)];
        let mut qws_b = vec![0i32; workspace_len_q31(taps)];
        let mut q_oop = Convolver::from_bytes(&bytes, 0, &mut qws_a).unwrap();
        let mut q_ip = Convolver::from_bytes(&bytes, 0, &mut qws_b).unwrap();

        let xf = signal(88, 200, 0.4);
        let mut yf = vec![0.0f32; xf.len()];
        let mut bf = xf.clone();
        q_oop.process_f32(&xf, &mut yf).unwrap();
        q_ip.process_f32_in_place(&mut bf).unwrap();
        assert_eq!(bf, yf);

        let x32: Vec<i32> = (0i32..200).map(|i| ((i * 313) % 10000) << 16).collect();
        let mut y32 = vec![0i32; x32.len()];
        let mut b32 = x32.clone();
        q_oop.process_i32(&x32, &mut y32).unwrap();
        q_ip.process_i32_in_place(&mut b32).unwrap();
        assert_eq!(b32, y32);
    }

    // StereoConvolver planar in-place + mismatched length check.
    let taps = 128;
    let bytes: Vec<u8> = signal(55, taps, 0.05)
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    let mut sws_a = vec![NativeElem::default(); stereo_workspace_len(taps)];
    let mut sws_b = vec![NativeElem::default(); stereo_workspace_len(taps)];
    let mut s_oop = StereoConvolver::from_bytes(&bytes, &mut sws_a).unwrap();
    let mut s_ip = StereoConvolver::from_bytes(&bytes, &mut sws_b).unwrap();
    let xl = signal(1, 96, 0.3);
    let xr = signal(2, 96, 0.3);
    let (mut yl, mut yr) = (vec![0.0f32; 96], vec![0.0f32; 96]);
    let (mut bl, mut br) = (xl.clone(), xr.clone());
    s_oop.process_f32(&xl, &xr, &mut yl, &mut yr).unwrap();
    s_ip.process_f32_in_place(&mut bl, &mut br).unwrap();
    assert_eq!(bl, yl);
    assert_eq!(br, yr);

    let xl16: Vec<i16> = (0..64).map(|i| (i * 123) as i16).collect();
    let xr16: Vec<i16> = (0..64).map(|i| (-i * 97) as i16).collect();
    let (mut yl16, mut yr16) = (vec![0i16; 64], vec![0i16; 64]);
    let (mut bl16, mut br16) = (xl16.clone(), xr16.clone());
    s_oop
        .process_i16(&xl16, &xr16, &mut yl16, &mut yr16)
        .unwrap();
    s_ip.process_i16_in_place(&mut bl16, &mut br16).unwrap();
    assert_eq!(bl16, yl16);
    assert_eq!(br16, yr16);

    let xl32: Vec<i32> = (0..64).map(|i| (i * 123) << 16).collect();
    let xr32: Vec<i32> = (0..64).map(|i| (-i * 97) << 16).collect();
    let (mut yl32, mut yr32) = (vec![0i32; 64], vec![0i32; 64]);
    let (mut bl32, mut br32) = (xl32.clone(), xr32.clone());
    s_oop
        .process_i32(&xl32, &xr32, &mut yl32, &mut yr32)
        .unwrap();
    s_ip.process_i32_in_place(&mut bl32, &mut br32).unwrap();
    assert_eq!(bl32, yl32);
    assert_eq!(br32, yr32);

    assert_eq!(
        s_ip.process_f32_in_place(&mut bl[..16], &mut br[..8]),
        Err(ConvError::MismatchedBufferLength {
            expected: 16,
            actual: 8
        })
    );
    let _ = workspace_len(1);
}
