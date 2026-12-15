// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! Standalone (`harness = false`) zero-allocation real-time contract verifier.
//!
//! # Why `harness = false`?
//! Running under Rust's default `libtest` harness spawns a worker thread while the main
//! harness thread remains active (capturing output and managing channels). On macOS,
//! background harness/runtime allocations on another thread intermittently raced with a
//! process-wide `GUARD_ACTIVE` flag. Using `harness = false` gives a single-threaded
//! process with zero `libtest` runner threads, and `GlobalAlloc` uses only lock-free
//! atomics (avoiding TLS recursion observed on Rust 1.89.0).
//!
//! # Limitations
//! This binary verifies that `rtconv_simd` performs zero Rust `GlobalAlloc` allocations
//! or deallocations on the host process during `prepare`, `process_sample`,
//! `process_block`, `reset`, and metadata queries. It does not intercept direct OS
//! syscalls bypassing `GlobalAlloc` (none exist in `#![no_std]` `#![forbid(unsafe_code)]`
//! core code).

mod common;

use common::monolithic::MonolithicFft;
use rtconv_simd::fft::{Backend, RtFft};
use rtconv_simd::{
    DirectConfig, DirectConvolver, FilterBank, HybridConfig, HybridConvolver, TailMode,
    UniformConfig, UniformConvolver,
};
use std::alloc::{GlobalAlloc, Layout, System};
use std::hint::black_box;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

struct CountingAllocator;

static GUARD_ACTIVE: AtomicBool = AtomicBool::new(false);
static ALLOC_COUNT: AtomicUsize = AtomicUsize::new(0);
static DEALLOC_COUNT: AtomicUsize = AtomicUsize::new(0);

// SAFETY: Delegates directly to `System` after updating lock-free atomic counters.
// No TLS, no formatting, no locks, and no recursive allocations inside `alloc`/`dealloc`.
unsafe impl GlobalAlloc for CountingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if GUARD_ACTIVE.load(Ordering::SeqCst) {
            ALLOC_COUNT.fetch_add(1, Ordering::SeqCst);
        }
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        if GUARD_ACTIVE.load(Ordering::SeqCst) {
            DEALLOC_COUNT.fetch_add(1, Ordering::SeqCst);
        }
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static ALLOCATOR: CountingAllocator = CountingAllocator;

fn measure_allocs<F: FnOnce()>(f: F) -> (usize, usize) {
    ALLOC_COUNT.store(0, Ordering::SeqCst);
    DEALLOC_COUNT.store(0, Ordering::SeqCst);
    GUARD_ACTIVE.store(true, Ordering::SeqCst);
    f();
    GUARD_ACTIVE.store(false, Ordering::SeqCst);
    (
        ALLOC_COUNT.load(Ordering::SeqCst),
        DEALLOC_COUNT.load(Ordering::SeqCst),
    )
}

fn assert_zero_alloc<F: FnOnce()>(phase: &str, f: F) {
    let (allocs, deallocs) = measure_allocs(f);
    assert_eq!(
        allocs, 0,
        "phase `{phase}`: detected {allocs} heap allocations"
    );
    assert_eq!(
        deallocs, 0,
        "phase `{phase}`: detected {deallocs} heap deallocations"
    );
}

fn verify_positive_control() {
    let (allocs, deallocs) = measure_allocs(|| {
        let boxed = black_box(Box::new([0xA5u64; 16]));
        drop(boxed);
    });
    assert!(
        allocs >= 1 && deallocs >= 1,
        "positive control failed: instrumentation did not detect deliberate Box allocation (allocs={allocs}, deallocs={deallocs})"
    );
}

fn verify_monolithic_engines(backend: Backend) {
    let ir = [0.25f32; 512];
    let input = [0.5f32; 128];
    let mut output = [0.0f32; 128];
    let fft = MonolithicFft::new();

    let d_cfg = DirectConfig { max_ir_len: 512 };
    let mut d_ws = vec![
        0.0f32;
        DirectConvolver::memory_requirements(d_cfg)
            .unwrap()
            .total_f32
    ];
    let p_cfg = UniformConfig {
        block_size: 64,
        max_ir_len: 512,
    };
    let mut p_ws = vec![
        0.0f32;
        UniformConvolver::memory_requirements(p_cfg, &fft)
            .unwrap()
            .total_f32
    ];
    let h_cfg = HybridConfig {
        head_len: 128,
        tail_block_size: 128,
        max_ir_len: 512,
        tail_mode: TailMode::Burst,
    };
    let mut h_ws = vec![
        0.0f32;
        HybridConvolver::memory_requirements(h_cfg, &fft)
            .unwrap()
            .total_f32
    ];

    // DirectConvolver: prepare, process_sample, process_block, reset, metadata
    let mut d_conv = None;
    assert_zero_alloc("direct::prepare", || {
        d_conv = Some(DirectConvolver::prepare(&ir, d_cfg, &mut d_ws, backend).unwrap());
    });
    let d_conv = d_conv.as_mut().unwrap();
    assert_zero_alloc("direct::process_sample", || {
        for &s in &input[..64] {
            black_box(d_conv.process_sample(s));
        }
    });
    assert_zero_alloc("direct::process_block", || {
        for _ in 0..16 {
            d_conv
                .process_block(&input[..32], &mut output[..32])
                .unwrap();
        }
    });
    assert_zero_alloc("direct::process_block_in_place", || {
        for _ in 0..16 {
            d_conv.process_block_in_place(&mut output[..37]).unwrap();
        }
    });
    assert_zero_alloc("direct::reset", || d_conv.reset());
    assert_zero_alloc("direct::metadata", || {
        black_box(d_conv.latency_samples());
        black_box(d_conv.capabilities());
    });

    // UniformConvolver (MonolithicFft): prepare, process_block, reset, metadata
    let mut p_conv = None;
    assert_zero_alloc("partitioned_monolithic::prepare", || {
        p_conv = Some(UniformConvolver::prepare(&ir, p_cfg, &mut p_ws, backend, fft).unwrap());
    });
    let p_conv = p_conv.as_mut().unwrap();
    assert_zero_alloc("partitioned_monolithic::process_block", || {
        for _ in 0..16 {
            p_conv
                .process_block(&input[..64], &mut output[..64])
                .unwrap();
        }
    });
    assert_zero_alloc("partitioned_monolithic::process_block_in_place", || {
        for _ in 0..16 {
            p_conv.process_block_in_place(&mut output[..64]).unwrap();
        }
    });
    assert_zero_alloc("partitioned_monolithic::reset", || p_conv.reset());
    assert_zero_alloc("partitioned_monolithic::metadata", || {
        black_box(p_conv.latency_samples());
        black_box(p_conv.capabilities());
    });

    // MimoConvolver (1 input, 2 outputs): prepare, set_path (Class B), process_block, reset.
    {
        use rtconv_simd::{MimoConfig, MimoConvolver};
        let m_cfg = MimoConfig {
            block_size: 64,
            inputs: 1,
            outputs: 2,
            max_ir_len: 512,
        };
        let mut m_ws = vec![
            0.0f32;
            MimoConvolver::memory_requirements(m_cfg, &fft)
                .unwrap()
                .total_f32
        ];
        let mut m_conv = None;
        assert_zero_alloc("mimo::prepare", || {
            m_conv = Some(MimoConvolver::prepare(m_cfg, &mut m_ws, backend, fft).unwrap());
        });
        let m_conv = m_conv.as_mut().unwrap();
        assert_zero_alloc("mimo::set_path", || {
            m_conv.set_path(0, 0, &ir[..512]).unwrap();
            m_conv.set_path(0, 1, &ir[..200]).unwrap();
        });
        let mut out2 = [0.0f32; 64];
        assert_zero_alloc("mimo::process_block", || {
            for _ in 0..16 {
                m_conv
                    .process_block(&[&input[..64]], &mut [&mut output[..64], &mut out2])
                    .unwrap();
            }
        });
        assert_zero_alloc("mimo::reset", || m_conv.reset());
    }

    // Filter exchange (issue #17): bank construction, preparation (Class B) and the crossfaded
    // block, including a second exchange that reuses the bank.
    let mut fb_ws = vec![0.0f32; FilterBank::workspace_len(p_cfg, &fft).unwrap()];
    let mut bank = None;
    assert_zero_alloc("exchange::bank_new", || {
        bank = Some(FilterBank::new(p_cfg, &mut fb_ws, &fft).unwrap());
    });
    let bank = bank.as_mut().unwrap();
    assert_zero_alloc("exchange::prepare", || {
        bank.prepare(&ir[..300], &fft).unwrap();
    });
    assert_zero_alloc("exchange::process_block_crossfade", || {
        p_conv
            .process_block_crossfade(&input[..64], &mut output[..64], bank)
            .unwrap();
    });
    assert_zero_alloc("exchange::second_exchange", || {
        bank.prepare(&ir, &fft).unwrap();
        p_conv
            .process_block_crossfade(&input[..64], &mut output[..64], bank)
            .unwrap();
    });

    // HybridConvolver (MonolithicFft): prepare, process_block, reset, metadata
    let mut h_conv = None;
    assert_zero_alloc("hybrid_monolithic::prepare", || {
        h_conv = Some(HybridConvolver::prepare(&ir, h_cfg, &mut h_ws, backend, fft).unwrap());
    });
    let h_conv = h_conv.as_mut().unwrap();
    assert_zero_alloc("hybrid_monolithic::process_block", || {
        for _ in 0..32 {
            h_conv
                .process_block(&input[..32], &mut output[..32])
                .unwrap();
        }
    });
    assert_zero_alloc("hybrid_monolithic::process_block_in_place", || {
        for _ in 0..32 {
            h_conv.process_block_in_place(&mut output[..37]).unwrap();
        }
    });
    assert_zero_alloc("hybrid_monolithic::reset", || h_conv.reset());
    assert_zero_alloc("hybrid_monolithic::metadata", || {
        black_box(h_conv.latency_samples());
        black_box(h_conv.capabilities());
    });
}

fn verify_simd_fixed_and_tail_spreading(backend: Backend) {
    let ir = [0.25f32; 1024];
    let input = [0.5f32; 128];
    let mut output = [0.0f32; 128];
    let fft = RtFft::with_backend(backend.into());

    let p_cfg = UniformConfig {
        block_size: 128,
        max_ir_len: 1024,
    };
    let mut p_ws = vec![
        0.0f32;
        UniformConvolver::memory_requirements(p_cfg, &fft)
            .unwrap()
            .total_f32
    ];
    let h_cfg = HybridConfig {
        head_len: 128,
        tail_block_size: 128,
        max_ir_len: 1024,
        tail_mode: TailMode::Spread,
    };
    let mut h_ws = vec![
        0.0f32;
        HybridConvolver::memory_requirements(h_cfg, &fft)
            .unwrap()
            .total_f32
    ];

    let mut p_conv = None;
    assert_zero_alloc("partitioned_simdfixed::prepare", || {
        p_conv = Some(UniformConvolver::prepare(&ir, p_cfg, &mut p_ws, backend, fft).unwrap());
    });
    let p_conv = p_conv.as_mut().unwrap();
    assert_zero_alloc("partitioned_simdfixed::process_block", || {
        for _ in 0..8 {
            p_conv.process_block(&input, &mut output).unwrap();
        }
    });
    assert_zero_alloc("partitioned_simdfixed::process_block_in_place", || {
        for _ in 0..8 {
            p_conv.process_block_in_place(&mut output).unwrap();
        }
    });
    assert_zero_alloc("partitioned_simdfixed::reset", || p_conv.reset());
    assert_zero_alloc("partitioned_simdfixed::metadata", || {
        black_box(p_conv.latency_samples());
        black_box(p_conv.capabilities());
    });

    let mut h_conv = None;
    assert_zero_alloc("hybrid_simdfixed_spread::prepare", || {
        h_conv = Some(HybridConvolver::prepare(&ir, h_cfg, &mut h_ws, backend, fft).unwrap());
    });
    let h_conv = h_conv.as_mut().unwrap();
    assert_zero_alloc("hybrid_simdfixed_spread::process_block", || {
        for _ in 0..32 {
            h_conv
                .process_block(&input[..32], &mut output[..32])
                .unwrap();
        }
    });
    assert_zero_alloc("hybrid_simdfixed_spread::process_block_in_place", || {
        for _ in 0..32 {
            h_conv.process_block_in_place(&mut output[..37]).unwrap();
        }
    });
    assert_zero_alloc("hybrid_simdfixed_spread::reset", || h_conv.reset());
    assert_zero_alloc("hybrid_simdfixed_spread::metadata", || {
        black_box(h_conv.latency_samples());
        black_box(h_conv.capabilities());
    });
}

#[cfg(feature = "nonuniform")]
fn verify_nonuniform(backend: Backend) {
    use rtconv_simd::nonuniform::{NonUniformConvolver, NonUniformPlan};

    let ir = [0.25f32; 2048];
    let input = [0.5f32; 32];
    let mut output = [0.0f32; 32];
    let fft = RtFft::with_backend(backend.into());
    let plan = NonUniformPlan::default_profile(2048, 32).unwrap();
    let req = NonUniformConvolver::memory_requirements(&plan, &fft).unwrap();
    let mut ws = vec![0.0f32; req.total_f32];

    let mut conv = None;
    assert_zero_alloc("nonuniform::prepare", || {
        conv = Some(NonUniformConvolver::prepare(&ir, plan, &mut ws, backend, fft).unwrap());
    });
    let conv = conv.as_mut().unwrap();
    assert_zero_alloc("nonuniform::process_block", || {
        for _ in 0..32 {
            conv.process_block(&input, &mut output).unwrap();
        }
    });
    assert_zero_alloc("nonuniform::process_block_in_place", || {
        for _ in 0..32 {
            conv.process_block_in_place(&mut output).unwrap();
        }
    });
    assert_zero_alloc("nonuniform::reset", || conv.reset());
    assert_zero_alloc("nonuniform::metadata", || {
        black_box(conv.latency_samples());
        black_box(conv.capabilities());
        black_box(conv.deadline_misses());
    });
}

#[cfg(feature = "q15")]
fn verify_fixed_q15_direct() {
    use rtconv_simd::q15::{Q15DirectConfig, Q15DirectConvolver};

    let ir = [8192i16; 128];
    let input = [4096i16; 32];
    let mut output = [0i16; 32];
    let cfg = Q15DirectConfig { max_ir_len: 128 };
    let req = Q15DirectConvolver::memory_requirements(cfg).unwrap();
    let mut ws = vec![0i16; req.total_i16];

    let mut conv = None;
    assert_zero_alloc("fixed_q15_direct::prepare", || {
        conv = Some(Q15DirectConvolver::prepare(&ir, cfg, &mut ws).unwrap());
    });
    let conv = conv.as_mut().unwrap();
    assert_zero_alloc("fixed_q15_direct::process_sample", || {
        for &x in &input {
            black_box(conv.process_sample(x));
        }
    });
    assert_zero_alloc("fixed_q15_direct::process_block", || {
        for _ in 0..16 {
            conv.process_block(&input, &mut output).unwrap();
        }
    });
    assert_zero_alloc("fixed_q15_direct::reset", || conv.reset());
    assert_zero_alloc("fixed_q15_direct::metadata", || {
        black_box(conv.latency_samples());
        black_box(conv.capabilities());
        black_box(conv.saturation_count());
    });
}

#[cfg(feature = "q15-fft")]
fn verify_fixed_q15_partitioned() {
    use rtconv_simd::q15::{Q15UniformConfig, Q15UniformConvolver};

    let ir = [1024i16; 512];
    let input = [4096i16; 64];
    let mut output = [0i16; 64];
    let cfg = Q15UniformConfig {
        block_size: 64,
        max_ir_len: 512,
    };
    let req = Q15UniformConvolver::memory_requirements(cfg).unwrap();
    let mut ws = vec![0i16; req.total_i16];

    let mut conv = None;
    assert_zero_alloc("fixed_q15_partitioned::prepare", || {
        conv = Some(Q15UniformConvolver::prepare(&ir, cfg, &mut ws).unwrap());
    });
    let conv = conv.as_mut().unwrap();
    assert_zero_alloc("fixed_q15_partitioned::process_block", || {
        for _ in 0..16 {
            conv.process_block(&input, &mut output).unwrap();
        }
    });
    assert_zero_alloc("fixed_q15_partitioned::reset", || conv.reset());
    assert_zero_alloc("fixed_q15_partitioned::metadata", || {
        black_box(conv.latency_samples());
        black_box(conv.capabilities());
        black_box(conv.saturation_count());
    });
}

#[cfg(feature = "q15-nonuniform")]
fn verify_fixed_q15_nonuniform() {
    use rtconv_simd::nonuniform::NonUniformPlan;
    use rtconv_simd::q15::Q15NonUniformConvolver;

    let ir = [512i16; 1024];
    let input = [4096i16; 32];
    let mut output = [0i16; 32];
    let plan = NonUniformPlan::default_profile(1024, 32).unwrap();
    let req = Q15NonUniformConvolver::memory_requirements(&plan).unwrap();
    let mut ws = vec![0i16; req.total_i16];

    let mut conv = None;
    assert_zero_alloc("fixed_q15_nonuniform::prepare", || {
        conv = Some(Q15NonUniformConvolver::prepare(&ir, plan, &mut ws).unwrap());
    });
    let conv = conv.as_mut().unwrap();
    assert_zero_alloc("fixed_q15_nonuniform::process_block", || {
        for _ in 0..32 {
            conv.process_block(&input, &mut output).unwrap();
        }
    });
    assert_zero_alloc("fixed_q15_nonuniform::reset", || conv.reset());
    assert_zero_alloc("fixed_q15_nonuniform::metadata", || {
        black_box(conv.latency_samples());
        black_box(conv.capabilities());
        black_box(conv.deadline_misses());
        black_box(conv.saturation_count());
    });
}

#[cfg(feature = "auto")]
fn verify_auto() {
    use rtconv_simd::auto::{NativeElem, StereoConvolver, workspace_len};

    // 2,000-tap stereo IEEE-float WAV (rePhase "32 bits IEEE stereo" layout), built before arming.
    let taps = 2000usize;
    let mut data = Vec::new();
    for k in 0..taps {
        let v = if k == 1000 {
            0.9f32
        } else {
            1e-3 * ((k % 7) as f32 - 3.0)
        };
        data.extend_from_slice(&v.to_le_bytes());
        data.extend_from_slice(&(-v).to_le_bytes());
    }
    let mut wav = Vec::new();
    wav.extend_from_slice(b"RIFF");
    wav.extend_from_slice(&(36 + data.len() as u32).to_le_bytes());
    wav.extend_from_slice(b"WAVEfmt ");
    wav.extend_from_slice(&16u32.to_le_bytes());
    for v in [3u16, 2] {
        wav.extend_from_slice(&v.to_le_bytes());
    }
    for v in [48_000u32, 48_000 * 8] {
        wav.extend_from_slice(&v.to_le_bytes());
    }
    for v in [8u16, 32] {
        wav.extend_from_slice(&v.to_le_bytes());
    }
    wav.extend_from_slice(b"data");
    wav.extend_from_slice(&(data.len() as u32).to_le_bytes());
    wav.extend_from_slice(&data);

    // Native domain of the build: f32-domain stereo pair with an FPU, Q1.31 without one (and
    // under `auto-q31`).
    let mut wss = vec![NativeElem::default(); 2 * workspace_len(taps)];
    let in_f = [0.25f32; 37];
    let mut out_f = [0.0f32; 37];
    let mut out_r = [0.0f32; 37];
    let mut inter = [4096i16; 64];

    let mut stereo = None;
    assert_zero_alloc("auto::stereo::from_bytes", || {
        stereo = Some(StereoConvolver::from_bytes(&wav, &mut wss).unwrap());
    });
    let stereo = stereo.as_mut().unwrap();
    let mut ip_f_l = [0.25f32; 37];
    let mut ip_f_r = [-0.25f32; 37];
    let mut ip_16_l = [1024i16; 37];
    let mut ip_16_r = [-1024i16; 37];
    let mut ip_32_l = [1i32 << 24; 37];
    let mut ip_32_r = [-(1i32 << 24); 37];
    assert_zero_alloc("auto::stereo::process", || {
        for _ in 0..64 {
            stereo
                .process_f32(&in_f, &in_f, &mut out_f, &mut out_r)
                .unwrap();
            stereo
                .process_f32_in_place(&mut ip_f_l, &mut ip_f_r)
                .unwrap();
            stereo
                .process_i16_in_place(&mut ip_16_l, &mut ip_16_r)
                .unwrap();
            stereo
                .process_i32_in_place(&mut ip_32_l, &mut ip_32_r)
                .unwrap();
            stereo.process_interleaved_i16(&mut inter).unwrap();
        }
        black_box(stereo.left().info());
        black_box(stereo.left().saturation_count());
    });
    assert_zero_alloc("auto::stereo::reset", || stereo.reset());
}

#[cfg(rtconv_fft_q31)]
fn verify_fixed_fft_q31() {
    use rtconv_simd::dsp::fixed::fft_q31::{
        Q31StagedFftState, fft_q31_staged_steps, irfft_q31_bfp_step_with_scratch,
        irfft_q31_bfp_with_scratch, irfft_q31_scratch_len_i32, rfft_q31_bfp_step_with_scratch,
        rfft_q31_bfp_with_scratch, rfft_q31_scratch_len_i32,
    };
    use rtconv_simd::fft::FftSize;

    for &size in &[
        FftSize::N64,
        FftSize::N256,
        FftSize::N512,
        FftSize::N1024,
        FftSize::N2048,
    ] {
        let n = size.len();
        let bins = size.bins();
        let x = vec![1i32 << 28; n];
        let mut re = vec![0i32; bins];
        let mut im = vec![0i32; bins];
        let mut out = vec![0i32; n];
        let mut sc_fwd = vec![0i32; rfft_q31_scratch_len_i32(size)];
        let mut sc_inv = vec![0i32; irfft_q31_scratch_len_i32(size)];

        assert_zero_alloc("fixed_fft_q31::rfft_irfft", || {
            let exp = rfft_q31_bfp_with_scratch(size, &x, &mut re, &mut im, &mut sc_fwd).unwrap();
            let sats =
                irfft_q31_bfp_with_scratch(size, &re, &im, exp, &mut out, &mut sc_inv).unwrap();
            black_box((sats, &out));
        });

        assert_zero_alloc("fixed_fft_q31::staged_steps", || {
            let steps = fft_q31_staged_steps(size);
            let mut fstate = Q31StagedFftState::new();
            let mut exp = 0i32;
            for step in 0..steps {
                let t_in: &[i32] = if step == 0 { &x } else { &[] };
                let (r_out, i_out): (&mut [i32], &mut [i32]) = if step + 1 == steps {
                    (&mut re, &mut im)
                } else {
                    (&mut [], &mut [])
                };
                if let Some(e) = rfft_q31_bfp_step_with_scratch(
                    size,
                    step,
                    t_in,
                    r_out,
                    i_out,
                    &mut sc_fwd,
                    &mut fstate,
                )
                .unwrap()
                {
                    exp = e;
                }
            }
            let mut istate = Q31StagedFftState::new();
            let mut sats = 0u64;
            for step in 0..steps {
                let (sr, si): (&[i32], &[i32]) = if step == 0 { (&re, &im) } else { (&[], &[]) };
                let t_out: &mut [i32] = if step + 1 == steps { &mut out } else { &mut [] };
                if let Some(s) = irfft_q31_bfp_step_with_scratch(
                    size,
                    step,
                    sr,
                    si,
                    exp,
                    t_out,
                    &mut sc_inv,
                    &mut istate,
                )
                .unwrap()
                {
                    sats = s;
                }
            }
            black_box((sats, &out));
        });
    }
}

#[cfg(rtconv_q31)]
fn verify_fixed_q31() {
    use rtconv_simd::nonuniform::NonUniformPlan;
    use rtconv_simd::q31::{
        Q31DirectConfig, Q31DirectConvolver, Q31NonUniformConvolver, Q31UniformConfig,
        Q31UniformConvolver,
    };

    // 255-tap Type I symmetric crossover-like FIR (folded path) + plain direct.
    let mut sym = [0i32; 255];
    for k in 0..128 {
        let v = (k as i32 + 1) * 65_536;
        sym[k] = v;
        sym[254 - k] = v;
    }
    let input = [1 << 28; 64];
    let mut output = [0i32; 64];
    let cfg = Q31DirectConfig { max_ir_len: 255 };
    let mut ws = vec![0i32; 3 * 255];
    let mut conv = None;
    assert_zero_alloc("fixed_q31_direct::prepare", || {
        conv = Some(Q31DirectConvolver::prepare(&sym, cfg, &mut ws).unwrap());
    });
    let conv = conv.as_mut().unwrap();
    assert_zero_alloc("fixed_q31_direct::process_block", || {
        for _ in 0..16 {
            conv.process_block(&input, &mut output).unwrap();
        }
        black_box(conv.capabilities());
        black_box(conv.saturation_count());
    });
    assert_zero_alloc("fixed_q31_direct::reset", || conv.reset());

    let ir = [1i32 << 20; 1024];
    let pcfg = Q31UniformConfig {
        block_size: 64,
        max_ir_len: 1024,
    };
    let preq = Q31UniformConvolver::memory_requirements(pcfg).unwrap();
    let mut pws = vec![0i32; preq.total_i32];
    let mut pconv = None;
    assert_zero_alloc("fixed_q31_partitioned::prepare", || {
        pconv = Some(Q31UniformConvolver::prepare(&ir, pcfg, &mut pws).unwrap());
    });
    let pconv = pconv.as_mut().unwrap();
    assert_zero_alloc("fixed_q31_partitioned::process_block", || {
        for _ in 0..32 {
            pconv.process_block(&input, &mut output).unwrap();
        }
        black_box(pconv.capabilities());
    });
    assert_zero_alloc("fixed_q31_partitioned::reset", || pconv.reset());

    let plan = NonUniformPlan::default_profile(2048, 64).unwrap();
    let req = Q31NonUniformConvolver::memory_requirements(&plan).unwrap();
    let ir2 = [1i32 << 19; 2048];
    let mut nws = vec![0i32; req.total_i32];
    let mut nconv = None;
    assert_zero_alloc("fixed_q31_nonuniform::prepare", || {
        nconv = Some(Q31NonUniformConvolver::prepare(&ir2, plan, &mut nws).unwrap());
    });
    let nconv = nconv.as_mut().unwrap();
    assert_zero_alloc("fixed_q31_nonuniform::process_block", || {
        for _ in 0..64 {
            nconv.process_block(&input, &mut output).unwrap();
        }
        black_box(nconv.capabilities());
        black_box(nconv.deadline_misses());
    });
    assert_zero_alloc("fixed_q31_nonuniform::reset", || nconv.reset());

    // AutoConvolver in the Q1.31 domain, both engines the cost model can pick for a long filter:
    // the hybrid (default hints, 2,048 taps) and the integer-planned non-uniform engine (32-sample
    // callbacks, 4,096 taps), each in the caller's i32 workspace.
    #[cfg(feature = "auto")]
    for (taps, callback, hybrid) in [(2048usize, 64usize, true), (4096, 32, false)] {
        use rtconv_simd::auto::{Convolver, Hints, SelectedEngine, workspace_len_q31_with};
        let hints = Hints::DEFAULT.with_callback_len(callback);
        let bytes: Vec<u8> = (0..taps)
            .flat_map(|k| {
                (if k == 7 {
                    0.5f32
                } else {
                    1e-4 * (k % 5) as f32
                })
                .to_le_bytes()
            })
            .collect();
        let mut ws = vec![0i32; workspace_len_q31_with(taps, &hints)];
        let mut a = None;
        assert_zero_alloc("auto::q31::from_bytes", || {
            a = Some(Convolver::from_bytes_with(&bytes, 0, &mut ws, &hints).unwrap());
        });
        let a = a.as_mut().unwrap();
        assert_eq!(
            matches!(a.info().engine, SelectedEngine::Q31Hybrid { .. }),
            hybrid,
            "{:?}",
            a.info().engine
        );
        let fin = [0.25f32; 37];
        let mut fout = [0.0f32; 37];
        let iin = [1i32 << 28; 37];
        let mut iout = [0i32; 37];
        let mut s16 = [2048i16; 37];
        assert_zero_alloc("auto::q31::process", || {
            for _ in 0..32 {
                a.process_i32(&iin, &mut iout).unwrap();
                a.process_f32(&fin, &mut fout).unwrap();
                a.process_f32_in_place(&mut fout).unwrap();
                a.process_i16_in_place(&mut s16).unwrap();
                a.process_i32_in_place(&mut iout).unwrap();
            }
        });
        assert_zero_alloc("auto::q31::reset", || a.reset());
    }
}

fn verify_large_ffts_f32(backend: Backend) {
    use rtconv_simd::fft::{FftEngine, FftSize};

    let micro = MonolithicFft::new();
    let simd = RtFft::with_backend(backend.into());

    for &size in &[
        FftSize::N512,
        FftSize::N1024,
        FftSize::N2048,
        FftSize::N4096,
        FftSize::N8192,
        FftSize::N16384,
    ] {
        let n = size.len();
        let bins = size.bins();
        let x = vec![0.25f32; n];
        let mut re = vec![0.0f32; bins];
        let mut im = vec![0.0f32; bins];
        let mut out = vec![0.0f32; n];
        let mut sc_micro = vec![0.0f32; micro.scratch_len(size)];
        let mut sc_simd = vec![0.0f32; simd.scratch_len(size)];

        assert_zero_alloc("monolithic_large::rfft_irfft", || {
            micro
                .forward(size, &x, &mut re, &mut im, &mut sc_micro)
                .unwrap();
            micro
                .inverse(size, &re, &im, &mut out, &mut sc_micro)
                .unwrap();
            black_box(&out);
        });
        assert_zero_alloc("simdfixed_large::rfft_irfft", || {
            simd.forward(size, &x, &mut re, &mut im, &mut sc_simd)
                .unwrap();
            simd.inverse(size, &re, &im, &mut out, &mut sc_simd)
                .unwrap();
            black_box(&out);
        });
        assert_zero_alloc("simdfixed_large::staged_steps", || {
            let fwd_steps = simd.forward_steps(size);
            for step in 0..fwd_steps {
                let t_in: &[f32] = if step == 0 { &x } else { &[] };
                simd.forward_step(size, step, t_in, &mut re, &mut im, &mut [])
                    .unwrap();
            }
            let inv_steps = simd.inverse_steps(size);
            for step in 0..inv_steps {
                let t_out: &mut [f32] = if step + 1 == inv_steps {
                    &mut out
                } else {
                    &mut []
                };
                simd.inverse_step(size, step, &mut re, &mut im, t_out, &mut [])
                    .unwrap();
            }
            black_box(&out);
        });
    }

    // UniformConvolver with B = 8192 (FFT N16384)
    let ir_16k = vec![0.01f32; 16_384];
    let in_8k = vec![0.25f32; 8192];
    let mut out_8k = vec![0.0f32; 8192];
    let p_cfg = UniformConfig {
        block_size: 8192,
        max_ir_len: 16_384,
    };
    let mut p_ws = vec![
        0.0f32;
        UniformConvolver::memory_requirements(p_cfg, &simd)
            .unwrap()
            .total_f32
    ];
    let mut p_conv = None;
    assert_zero_alloc("partitioned_n16384::prepare", || {
        p_conv = Some(UniformConvolver::prepare(&ir_16k, p_cfg, &mut p_ws, backend, simd).unwrap());
    });
    let p_conv = p_conv.as_mut().unwrap();
    assert_zero_alloc("partitioned_n16384::process_block", || {
        p_conv.process_block(&in_8k, &mut out_8k).unwrap();
        p_conv.process_block(&in_8k, &mut out_8k).unwrap();
    });
    assert_zero_alloc("partitioned_n16384::reset", || p_conv.reset());

    // NonUniformConvolver with large stages up to B = 8192 (FFT N16384)
    #[cfg(feature = "nonuniform")]
    {
        use rtconv_simd::nonuniform::{
            NonUniformConfig, NonUniformConvolver, NonUniformPlan, NonUniformStageConfig,
        };
        let stages = [
            NonUniformStageConfig {
                ir_offset: 0,
                ir_len: 64,
                block_size: 1,
            },
            NonUniformStageConfig {
                ir_offset: 64,
                ir_len: 192,
                block_size: 64,
            },
            NonUniformStageConfig {
                ir_offset: 256,
                ir_len: 768,
                block_size: 256,
            },
            NonUniformStageConfig {
                ir_offset: 1024,
                ir_len: 3072,
                block_size: 1024,
            },
            NonUniformStageConfig {
                ir_offset: 4096,
                ir_len: 4096,
                block_size: 4096,
            },
            NonUniformStageConfig {
                ir_offset: 8192,
                ir_len: 8192,
                block_size: 8192,
            },
        ];
        let plan = NonUniformPlan::validate(NonUniformConfig {
            max_ir_len: 16_384,
            host_block_max: 64,
            stages: &stages,
        })
        .unwrap();
        let req = NonUniformConvolver::memory_requirements(&plan, &simd).unwrap();
        let mut ws = vec![0.0f32; req.total_f32];
        let in_64 = [0.25f32; 64];
        let mut out_64 = [0.0f32; 64];
        let mut nu = None;
        assert_zero_alloc("nonuniform_n16384::prepare", || {
            nu = Some(NonUniformConvolver::prepare(&ir_16k, plan, &mut ws, backend, simd).unwrap());
        });
        let nu = nu.as_mut().unwrap();
        assert_zero_alloc("nonuniform_n16384::process_block", || {
            for _ in 0..130 {
                nu.process_block(&in_64, &mut out_64).unwrap();
            }
        });
        assert_zero_alloc("nonuniform_n16384::reset", || nu.reset());
    }
}

#[cfg(feature = "q15-fft")]
fn verify_large_ffts_q15() {
    use rtconv_simd::dsp::fixed::{
        Q15StagedFftState, fixed_fft_scratch_len_i32, fixed_fft_staged_steps,
        irfft_q15_bfp_step_with_scratch, irfft_q15_bfp_with_scratch,
        rfft_q15_bfp_step_with_scratch, rfft_q15_bfp_with_scratch,
    };
    use rtconv_simd::fft::FftSize;
    use rtconv_simd::q15::{Q15UniformConfig, Q15UniformConvolver};

    for &size in &[FftSize::N512, FftSize::N1024, FftSize::N2048] {
        let n = size.len();
        let bins = size.bins();
        let x = vec![4096i16; n];
        let mut re = vec![0i16; bins];
        let mut im = vec![0i16; bins];
        let mut out = vec![0i16; n];
        let mut sc = vec![0i32; fixed_fft_scratch_len_i32(size)];
        assert_zero_alloc("fixed_fft_large::rfft_irfft", || {
            let exp = rfft_q15_bfp_with_scratch(size, &x, &mut re, &mut im, &mut sc).unwrap();
            let sats = irfft_q15_bfp_with_scratch(size, &re, &im, exp, &mut out, &mut sc).unwrap();
            black_box((sats, &out));
        });
        assert_zero_alloc("fixed_fft_large::staged_steps", || {
            let steps = fixed_fft_staged_steps(size);
            let mut fstate = Q15StagedFftState::new();
            let mut exp = 0i8;
            for step in 0..steps {
                let t_in: &[i16] = if step == 0 { &x } else { &[] };
                if let Some(e) = rfft_q15_bfp_step_with_scratch(
                    size,
                    step,
                    t_in,
                    &mut re,
                    &mut im,
                    &mut sc,
                    &mut fstate,
                )
                .unwrap()
                {
                    exp = e;
                }
            }
            let mut istate = Q15StagedFftState::new();
            let mut sats = 0u64;
            for step in 0..steps {
                let t_out: &mut [i16] = if step + 1 == steps { &mut out } else { &mut [] };
                if let Some(s) = irfft_q15_bfp_step_with_scratch(
                    size,
                    step,
                    &re,
                    &im,
                    exp,
                    t_out,
                    &mut sc,
                    &mut istate,
                )
                .unwrap()
                {
                    sats = s;
                }
            }
            black_box((sats, &out));
        });
    }

    let ir = vec![64i16; 2048];
    let input = vec![4096i16; 1024];
    let mut output = vec![0i16; 1024];
    let cfg = Q15UniformConfig {
        block_size: 1024,
        max_ir_len: 2048,
    };
    let req = Q15UniformConvolver::memory_requirements(cfg).unwrap();
    let mut ws = vec![0i16; req.total_i16];
    let mut conv = None;
    assert_zero_alloc("fixed_q15_partitioned_n2048::prepare", || {
        conv = Some(Q15UniformConvolver::prepare(&ir, cfg, &mut ws).unwrap());
    });
    let conv = conv.as_mut().unwrap();
    assert_zero_alloc("fixed_q15_partitioned_n2048::process_block", || {
        conv.process_block(&input, &mut output).unwrap();
        conv.process_block(&input, &mut output).unwrap();
    });
    assert_zero_alloc("fixed_q15_partitioned_n2048::reset", || conv.reset());

    #[cfg(feature = "q15-nonuniform")]
    {
        use rtconv_simd::nonuniform::{NonUniformConfig, NonUniformPlan, NonUniformStageConfig};
        use rtconv_simd::q15::Q15NonUniformConvolver;
        let stages = [
            NonUniformStageConfig {
                ir_offset: 0,
                ir_len: 128,
                block_size: 1,
            },
            NonUniformStageConfig {
                ir_offset: 128,
                ir_len: 128,
                block_size: 128,
            },
            NonUniformStageConfig {
                ir_offset: 256,
                ir_len: 256,
                block_size: 256,
            },
            NonUniformStageConfig {
                ir_offset: 512,
                ir_len: 512,
                block_size: 512,
            },
            NonUniformStageConfig {
                ir_offset: 1024,
                ir_len: 1024,
                block_size: 1024,
            },
        ];
        let plan = NonUniformPlan::validate(NonUniformConfig {
            max_ir_len: 2048,
            host_block_max: 64,
            stages: &stages,
        })
        .unwrap();
        let req = Q15NonUniformConvolver::memory_requirements(&plan).unwrap();
        let mut ws = vec![0i16; req.total_i16];
        let in_64 = [4096i16; 64];
        let mut out_64 = [0i16; 64];
        let mut nu = None;
        assert_zero_alloc("fixed_q15_nonuniform_n2048::prepare", || {
            nu = Some(Q15NonUniformConvolver::prepare(&ir, plan, &mut ws).unwrap());
        });
        let nu = nu.as_mut().unwrap();
        assert_zero_alloc("fixed_q15_nonuniform_n2048::process_block", || {
            for _ in 0..34 {
                nu.process_block(&in_64, &mut out_64).unwrap();
            }
        });
        assert_zero_alloc("fixed_q15_nonuniform_n2048::reset", || nu.reset());
    }
}

#[cfg(feature = "nonuniform")]
fn verify_nupc_optimizer(backend: Backend) {
    use rtconv_simd::NonUniformConvolver;
    use rtconv_simd::plan::{
        BlockModePolicy, ClearancePolicy, CostModel, NonUniformPlan, OptimizerScratchCell,
        block_mode_scratch_len, optimize_block_mode, optimizer_scratch_len, preset_esp32_c6_q31,
        preset_esp32_p4_f32,
    };

    let model = CostModel::for_backend_f32(backend);
    let ir_len = 16_384usize;
    let mut sc = vec![OptimizerScratchCell::ZERO; optimizer_scratch_len(ir_len, 8192)];
    let mut opt_plan = None;
    assert_zero_alloc("nupc_optimizer::optimize_sample_time", || {
        let (plan, rep) =
            NonUniformPlan::optimize(ir_len, 64, &model, ClearancePolicy::Strategy2, &mut sc)
                .unwrap();
        black_box(rep);
        opt_plan = Some(plan);
    });
    let opt_plan = opt_plan.unwrap();

    // Block-mode Viterbi DP (Wefers §6.12: 88,200 taps, B=128)
    let w_model = CostModel::wefers_2015_test_system();
    let mut bsc = vec![OptimizerScratchCell::ZERO; block_mode_scratch_len(88_200, 128, 8192)];
    assert_zero_alloc("nupc_optimizer::optimize_block_mode", || {
        let part = optimize_block_mode(
            88_200,
            128,
            8192,
            &w_model,
            BlockModePolicy::Strategy2TableA25,
            &mut bsc,
        )
        .unwrap();
        black_box(part);
    });

    // Zero-scratch MCU presets
    assert_zero_alloc("nupc_optimizer::mcu_presets", || {
        black_box(preset_esp32_p4_f32(16_384, 64).unwrap());
        black_box(preset_esp32_c6_q31(16_384, 64).unwrap());
    });

    // Prepare + process optimized NUPC plan with zero heap allocation
    let fft = RtFft::with_backend(backend.into());
    let req = NonUniformConvolver::memory_requirements(&opt_plan, &fft).unwrap();
    let mut ws = vec![0.0f32; req.total_f32];
    let ir = vec![0.01f32; ir_len];
    let inp = [0.25f32; 64];
    let mut out = [0.0f32; 64];
    let mut nu = None;
    assert_zero_alloc("nupc_optimizer::convolver_prepare", || {
        nu = Some(NonUniformConvolver::prepare(&ir, opt_plan, &mut ws, backend, fft).unwrap());
    });
    let nu = nu.as_mut().unwrap();
    assert_zero_alloc("nupc_optimizer::convolver_process", || {
        for _ in 0..32 {
            nu.process_block(&inp, &mut out).unwrap();
        }
    });
    assert_zero_alloc("nupc_optimizer::convolver_reset", || nu.reset());

    // Convolver selecting cost-optimized SelectedEngine::NonUniform (98,304 taps, in-place DP):
    // the mean-load objective sends very long filters there, the default one keeps the hybrid.
    #[cfg(all(feature = "auto", not(rtconv_no_fpu)))]
    {
        use rtconv_simd::auto::{Convolver, Hints, Objective, SelectedEngine, engine_len_f32_with};
        let hints = Hints::DEFAULT.with_objective(Objective::MeanLoad);
        let long: Vec<f32> = (0..98_304)
            .map(|k| 0.01 * ((k as f32) * 0.37).sin() * (-(k as f32) / 30_000.0).exp())
            .collect();
        let mut auto_ws = vec![0.0f32; engine_len_f32_with(long.len(), &hints)];
        let mut aconv = None;
        assert_zero_alloc("auto::nonuniform_96k::prepare_f32", || {
            aconv = Some(Convolver::prepare_f32_with(&long, &mut auto_ws, &hints).unwrap());
        });
        let aconv = aconv.as_mut().unwrap();
        assert_eq!(aconv.info().engine, SelectedEngine::NonUniform);
        assert_zero_alloc("auto::nonuniform_96k::process_f32", || {
            for _ in 0..32 {
                aconv.process_f32(&inp, &mut out).unwrap();
                aconv.process_f32_in_place(&mut out).unwrap();
            }
        });
        assert_zero_alloc("auto::nonuniform_96k::reset", || aconv.reset());
    }
}

fn main() {
    // Warm up runtime environment and CPU feature detection before arming instrumentation.
    let backend = Backend::auto();
    println!(
        "no_alloc_rt: standalone harness starting (simd_active={})",
        backend.is_simd()
    );

    verify_positive_control();
    verify_monolithic_engines(backend);
    verify_simd_fixed_and_tail_spreading(backend);
    verify_large_ffts_f32(backend);
    #[cfg(feature = "nonuniform")]
    verify_nonuniform(backend);
    #[cfg(feature = "nonuniform")]
    verify_nupc_optimizer(backend);
    #[cfg(feature = "q15")]
    verify_fixed_q15_direct();
    #[cfg(feature = "q15-fft")]
    verify_fixed_q15_partitioned();
    #[cfg(feature = "q15-fft")]
    verify_large_ffts_q15();
    #[cfg(feature = "q15-nonuniform")]
    verify_fixed_q15_nonuniform();
    #[cfg(rtconv_fft_q31)]
    verify_fixed_fft_q31();
    #[cfg(feature = "auto")]
    verify_auto();
    #[cfg(rtconv_q31)]
    verify_fixed_q31();

    println!("no_alloc_rt: ALL ZERO-ALLOCATION AND POSITIVE-CONTROL CHECKS PASSED");
}
