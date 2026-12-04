// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! Zero-latency non-uniform partitioned convolution (NUPC) using the zero-allocation Viterbi
//! partition optimizer (`NonUniformPlan::optimize` in `OptimizerScratchCell`), admission
//! checking (`NonUniformBudget`), and `NonUniformConvolver` with `SimdFft`.
//!
//! Run with: `cargo run --release --example nonuniform_convolution --features nonuniform`

#[cfg(feature = "nonuniform")]
fn main() {
    use rtconv_simd::plan::{
        ClearancePolicy, CostModel, NonUniformBudget, NonUniformPlan, OptimizerScratchCell,
        optimizer_scratch_len,
    };
    use rtconv_simd::{NonUniformConvolver, SimdBackend, SimdFft};

    const IR_LEN: usize = 16_384;
    const HOST_BLOCK: usize = 64;

    let ir: Vec<f32> = (0..IR_LEN)
        .map(|i| {
            if i == 0 {
                0.75
            } else {
                0.2 * (-0.0005 * i as f32).exp() * ((i as f32) * 0.13).sin()
            }
        })
        .collect();

    // 1. Optimize partition schedule with zero heap allocation inside caller-owned scratch.
    let backend = SimdBackend::detect_or_baseline();
    let model = CostModel::for_backend_f32(backend);
    let mut scratch = vec![OptimizerScratchCell::ZERO; optimizer_scratch_len(IR_LEN, 8192)];
    let (plan, report) = NonUniformPlan::optimize(
        IR_LEN,
        HOST_BLOCK,
        &model,
        ClearancePolicy::Strategy1,
        &mut scratch,
    )
    .expect("optimize");

    // 2. Size workspace and verify real-time operation/RAM budget.
    let fft = SimdFft::new(backend);
    let req = NonUniformConvolver::memory_requirements(&plan, &fft).expect("requirements");
    let budget = NonUniformBudget {
        sample_rate_hz: 48_000,
        max_frames_per_callback: HOST_BLOCK,
        deadline_us: 1333,
        max_memory_bytes: req.total_bytes * 2,
        max_ops_per_callback: 0,
        safety_margin_percent: 20,
    };

    let mut ws = vec![0.0f32; req.total_f32];
    let mut conv =
        NonUniformConvolver::prepare_with_budget(&ir, plan, Some(budget), &mut ws, backend, fft)
            .expect("prepare");

    let mut input = [0.0f32; HOST_BLOCK];
    input[0] = 1.0;
    let mut output = [0.0f32; HOST_BLOCK];
    conv.process_block(&input, &mut output).expect("process");
    assert!((output[0] - 0.75).abs() < 1e-5);

    let caps = conv.capabilities();
    println!(
        "NUPC optimized ({IR_LEN} taps, B_host={HOST_BLOCK}): {} stages (head={}, fdl={}), pred={:.2} ns/smp, ws={} B, verdict={:?}, y[0]={:.4}",
        caps.stage_count,
        report.direct_head_len,
        report.fdl_stage_count,
        report.predicted_cost_per_sample,
        req.total_bytes,
        caps.budget_verdict,
        output[0]
    );
}

#[cfg(not(feature = "nonuniform"))]
fn main() {
    println!("Run with `--features nonuniform` to execute the NUPC example.");
}
