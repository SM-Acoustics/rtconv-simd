// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! Complete FPU-less 24/32-bit Q1.31 pipeline (`--features q31`):
//! - `Q31DirectConvolver` (time-domain exact `i64` accumulator)
//! - `Q31HybridConvolver` (zero-latency direct head + BFP-32 uniform tail)
//! - `Q31NonUniformConvolver` (zero-latency NUPC with `preset_esp32_c6_q31`)
//! - Public `dsp::fixed::fft_q31` BFP-32 real FFT in both burst and staged modes
//!
//! Run with: `cargo run --release --example q31_no_fpu_pipeline --features q31`

#[cfg(feature = "q31")]
fn main() {
    use rtconv_simd::fft::FftSize;
    use rtconv_simd::nonuniform::preset_esp32_c6_q31;
    use rtconv_simd::q31::fft::{
        Q31StagedFftState, f32_to_q31, fft_q31_rom_bytes, fft_q31_staged_steps,
        irfft_q31_bfp_step_with_scratch, irfft_q31_bfp_with_scratch, irfft_q31_scratch_len_i32,
        q31_to_f32, rfft_q31_bfp_step_with_scratch, rfft_q31_bfp_with_scratch,
        rfft_q31_scratch_len_i32,
    };
    use rtconv_simd::q31::{
        Q31DirectConfig, Q31DirectConvolver, Q31HybridConfig, Q31HybridConvolver,
        Q31NonUniformConvolver,
    };

    // 1. Q31DirectConvolver on a short FIR.
    let short_ir = [
        f32_to_q31(0.5),
        f32_to_q31(-0.25),
        f32_to_q31(0.125),
        f32_to_q31(0.0625),
    ];
    let dcfg = Q31DirectConfig { max_ir_len: 32 };
    let dreq = Q31DirectConvolver::memory_requirements(dcfg).expect("direct req");
    let mut dws = vec![0i32; dreq.total_i32];
    let mut direct = Q31DirectConvolver::prepare(&short_ir, dcfg, &mut dws).expect("direct");
    let mut impulse = [0i32; 64];
    impulse[0] = f32_to_q31(0.5);
    let mut y_direct = [0i32; 64];
    direct
        .process_block(&impulse, &mut y_direct)
        .expect("direct block");
    println!(
        "Q31Direct: ws={} B, y[0..2]=[{:.4}, {:.4}]",
        dreq.total_bytes,
        q31_to_f32(y_direct[0]),
        q31_to_f32(y_direct[1])
    );

    // 2. Q31HybridConvolver and Q31NonUniformConvolver on a 1,024-tap decaying IR.
    let long_ir: Vec<i32> = (0..1024)
        .map(|k| {
            let v = if k == 0 {
                0.4
            } else {
                0.05 * (-0.004 * k as f32).exp() * (0.17 * k as f32).sin()
            };
            f32_to_q31(v)
        })
        .collect();

    let hcfg = Q31HybridConfig {
        head_len: 64,
        tail_block_size: 64,
        max_ir_len: long_ir.len(),
    };
    let hreq = Q31HybridConvolver::memory_requirements(hcfg).expect("hybrid req");
    let mut hws = vec![0i32; hreq.total_i32];
    let mut hybrid = Q31HybridConvolver::prepare(&long_ir, hcfg, &mut hws).expect("hybrid");
    let mut y_hybrid = [0i32; 64];
    hybrid
        .process_block(&impulse, &mut y_hybrid)
        .expect("hybrid block");

    let plan = preset_esp32_c6_q31(long_ir.len(), 64).expect("c6 preset");
    let nreq = Q31NonUniformConvolver::memory_requirements(&plan).expect("nupc req");
    let mut nws = vec![0i32; nreq.total_i32];
    let mut nupc = Q31NonUniformConvolver::prepare(&long_ir, plan, &mut nws).expect("nupc");
    let mut y_nupc = [0i32; 64];
    nupc.process_block(&impulse, &mut y_nupc)
        .expect("nupc block");

    let max_diff = y_hybrid
        .iter()
        .zip(&y_nupc)
        .map(|(&a, &b)| (a as i64 - b as i64).abs())
        .max()
        .unwrap_or(0);
    println!(
        "Q31Hybrid (ws={} B) vs Q31NonUniform (ws={} B): y[0]={:.4}, max_diff={} LSB",
        hreq.total_bytes,
        nreq.total_bytes,
        q31_to_f32(y_hybrid[0]),
        max_diff
    );

    // 3. Public `dsp::fixed::fft_q31` BFP-32 real FFT: burst vs staged bit-exact equivalence.
    let size = FftSize::N256;
    let n = size.len();
    let bins = n / 2 + 1;
    let time_in: Vec<i32> = (0..n)
        .map(|k| f32_to_q31(0.35 * (0.23 * k as f32).sin()))
        .collect();

    let mut re_burst = vec![0i32; bins];
    let mut im_burst = vec![0i32; bins];
    let mut r_scratch = vec![0i32; rfft_q31_scratch_len_i32(size)];
    let mut i_scratch = vec![0i32; irfft_q31_scratch_len_i32(size)];
    let mut out_burst = vec![0i32; n];

    let exp_burst =
        rfft_q31_bfp_with_scratch(size, &time_in, &mut re_burst, &mut im_burst, &mut r_scratch)
            .expect("burst rfft");
    let sat_burst = irfft_q31_bfp_with_scratch(
        size,
        &re_burst,
        &im_burst,
        exp_burst,
        &mut out_burst,
        &mut i_scratch,
    )
    .expect("burst irfft");

    let steps = fft_q31_staged_steps(size);
    let mut re_staged = vec![0i32; bins];
    let mut im_staged = vec![0i32; bins];
    let mut out_staged = vec![0i32; n];
    let mut r_state = Q31StagedFftState::new();
    let mut exp_staged = None;
    for step in 0..steps {
        exp_staged = rfft_q31_bfp_step_with_scratch(
            size,
            step,
            &time_in,
            &mut re_staged,
            &mut im_staged,
            &mut r_scratch,
            &mut r_state,
        )
        .expect("staged rfft");
    }
    let exp_staged = exp_staged.expect("final step returns exponent");
    let mut i_state = Q31StagedFftState::new();
    for step in 0..steps {
        irfft_q31_bfp_step_with_scratch(
            size,
            step,
            &re_staged,
            &im_staged,
            exp_staged,
            &mut out_staged,
            &mut i_scratch,
            &mut i_state,
        )
        .expect("staged irfft");
    }

    assert_eq!(exp_burst, exp_staged);
    assert_eq!(out_burst, out_staged);
    let max_rt_err = time_in
        .iter()
        .zip(&out_burst)
        .map(|(&a, &b)| (a as i64 - b as i64).abs())
        .max()
        .unwrap_or(0);
    println!(
        "fft_q31 N={n} (ROM={} B, steps={steps}): burst==staged bit-exact, exp={exp_burst}, sat={sat_burst}, max_rt_err={max_rt_err} LSB",
        fft_q31_rom_bytes()
    );
}

#[cfg(not(feature = "q31"))]
fn main() {
    println!("Run with `--features q31` to execute the FPU-less Q1.31 pipeline example.");
}
