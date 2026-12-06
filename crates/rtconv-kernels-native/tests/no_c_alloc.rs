// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! Standalone (`harness = false`) proof that processing blocks performs no heap allocation and no
//! free, **in C or in Rust**, once the plans and engines exist. `rtconv-simd`'s
//! `tests/no_alloc_rt.rs` counts Rust's `GlobalAlloc` only and cannot see pffft's `malloc`.
//!
//! How: this binary itself defines `malloc`, `calloc`, `realloc`, `free`, `memalign`,
//! `aligned_alloc` and `posix_memalign`. On glibc a definition in the executable wins for every
//! caller in the process, the statically linked pffft included, and forwards to glibc's `__libc_*`
//! entry points. Rust's `System` allocator calls the same symbols, so both sides are counted. The
//! run first proves the counters see pffft's own setup allocations, then requires zero while
//! processing.
//!
//! Linux with glibc only, and not in a sanitizer build (the sanitizer owns the allocator; see
//! `build.rs`); otherwise it prints `NOT_TESTED` and succeeds.

#[cfg(all(target_os = "linux", target_env = "gnu", not(rtconv_sanitizer)))]
mod linux {
    use core::ffi::c_void;
    use core::sync::atomic::{AtomicBool, AtomicUsize, Ordering::SeqCst};
    use std::alloc::{Layout as MemLayout, alloc, dealloc};
    use std::hint::black_box;

    use rtconv_kernels_native::{
        AlignedBuf, AnyFft, BackendChoice, Direction, Layout, RealFft, Setup, select,
    };
    use rtconv_simd::nonuniform::{NonUniformConvolver, NonUniformPlan};
    use rtconv_simd::{
        FilterBank, HybridConfig, HybridConvolver, MimoConfig, MimoConvolver, TailMode,
        UniformConfig, UniformConvolver,
    };

    static ARMED: AtomicBool = AtomicBool::new(false);
    static ALLOCS: AtomicUsize = AtomicUsize::new(0);
    static FREES: AtomicUsize = AtomicUsize::new(0);

    fn count(counter: &AtomicUsize) {
        if ARMED.load(SeqCst) {
            counter.fetch_add(1, SeqCst);
        }
    }

    mod interposed {
        use super::{ALLOCS, FREES, c_void, count};

        const EINVAL: i32 = 22;
        const ENOMEM: i32 = 12;

        unsafe extern "C" {
            fn __libc_malloc(size: usize) -> *mut c_void;
            fn __libc_calloc(count: usize, size: usize) -> *mut c_void;
            fn __libc_realloc(ptr: *mut c_void, size: usize) -> *mut c_void;
            fn __libc_memalign(align: usize, size: usize) -> *mut c_void;
            fn __libc_free(ptr: *mut c_void);
        }

        // Each function has the C signature of the symbol it replaces (`unsafe`: the caller upholds
        // the libc contract), only bumps a lock-free counter (no TLS, no formatting, no
        // allocation) and forwards its arguments unchanged to glibc's own implementation, so every
        // block comes from and returns to one allocator.

        #[unsafe(no_mangle)]
        unsafe extern "C" fn malloc(size: usize) -> *mut c_void {
            count(&ALLOCS);
            // SAFETY: forwarded unchanged to glibc's malloc.
            unsafe { __libc_malloc(size) }
        }

        #[unsafe(no_mangle)]
        unsafe extern "C" fn calloc(items: usize, size: usize) -> *mut c_void {
            count(&ALLOCS);
            // SAFETY: forwarded unchanged to glibc's calloc.
            unsafe { __libc_calloc(items, size) }
        }

        #[unsafe(no_mangle)]
        unsafe extern "C" fn realloc(ptr: *mut c_void, size: usize) -> *mut c_void {
            count(&ALLOCS);
            // SAFETY: the caller upholds realloc's contract; forwarded unchanged.
            unsafe { __libc_realloc(ptr, size) }
        }

        #[unsafe(no_mangle)]
        unsafe extern "C" fn free(ptr: *mut c_void) {
            if !ptr.is_null() {
                count(&FREES);
            }
            // SAFETY: the caller upholds free's contract; forwarded unchanged.
            unsafe { __libc_free(ptr) }
        }

        #[unsafe(no_mangle)]
        unsafe extern "C" fn memalign(align: usize, size: usize) -> *mut c_void {
            count(&ALLOCS);
            // SAFETY: forwarded unchanged to glibc's memalign.
            unsafe { __libc_memalign(align, size) }
        }

        #[unsafe(no_mangle)]
        unsafe extern "C" fn aligned_alloc(align: usize, size: usize) -> *mut c_void {
            count(&ALLOCS);
            // SAFETY: glibc's aligned_alloc is memalign with the same arguments.
            unsafe { __libc_memalign(align, size) }
        }

        #[unsafe(no_mangle)]
        unsafe extern "C" fn posix_memalign(
            out: *mut *mut c_void,
            align: usize,
            size: usize,
        ) -> i32 {
            count(&ALLOCS);
            if !align.is_power_of_two() || align < size_of::<*mut c_void>() {
                return EINVAL;
            }
            // SAFETY: forwarded to glibc's memalign with a validated alignment.
            let block = unsafe { __libc_memalign(align, size) };
            if block.is_null() {
                return ENOMEM;
            }
            // SAFETY: the caller passes a valid place for the result (posix_memalign's contract).
            unsafe { *out = block };
            0
        }
    }

    /// `(allocations, frees)` performed by `f`, from any caller in the process.
    fn measure(f: impl FnOnce()) -> (usize, usize) {
        ALLOCS.store(0, SeqCst);
        FREES.store(0, SeqCst);
        ARMED.store(true, SeqCst);
        f();
        ARMED.store(false, SeqCst);
        (ALLOCS.load(SeqCst), FREES.load(SeqCst))
    }

    fn assert_silent(label: &str, f: impl FnOnce()) {
        let (allocs, frees) = measure(f);
        println!("  {label:40} {allocs} allocations, {frees} frees");
        assert!(
            allocs == 0 && frees == 0,
            "{label} touched the heap: {allocs} allocations, {frees} frees"
        );
    }

    /// The counters must see what they claim to see, or the zeros below would mean nothing.
    fn counters_are_live() {
        // pffft's own setup: no Rust allocation happens in `Setup::new_real`.
        let mut setup = None;
        let (c_allocs, _) = measure(|| setup = Some(Setup::new_real(1024).unwrap()));
        let (_, c_frees) = measure(|| drop(setup.take()));
        println!("  pffft setup/destroy:  {c_allocs} allocations, {c_frees} frees (C side)");
        assert!(
            c_allocs >= 2 && c_frees >= 2,
            "pffft's malloc/free not seen"
        );

        let (rust_allocs, rust_frees) = measure(|| drop(black_box(Vec::<f32>::with_capacity(100))));
        println!("  Rust Vec:             {rust_allocs} allocations, {rust_frees} frees");
        assert!(
            rust_allocs >= 1 && rust_frees >= 1,
            "Rust allocation not seen"
        );

        // Over-aligned requests take another libc entry point.
        let layout = MemLayout::from_size_align(256, 64).unwrap();
        let (aligned_allocs, _) = measure(|| {
            // SAFETY: `layout` has a non-zero size; the block is freed with the same layout.
            unsafe {
                let block = alloc(layout);
                assert!(!block.is_null());
                dealloc(black_box(block), layout);
            }
        });
        println!("  Rust 64-byte aligned: {aligned_allocs} allocations");
        assert!(aligned_allocs >= 1, "aligned allocation not seen");
    }

    fn signal(len: usize, step: usize) -> Vec<f32> {
        (0..len)
            .map(|i| ((i * step % 101) as f32 / 101.0) - 0.5)
            .collect()
    }

    fn engines_do_not_touch_the_heap(choice: BackendChoice) {
        println!("{choice:?}:");
        let ir = signal(4000, 37);
        let x = signal(8192, 53);
        let mut y = vec![0.0f32; x.len()];

        {
            let backend = select(choice).unwrap();
            let bank_fft = select(choice).unwrap().fft;
            let config = UniformConfig {
                block_size: 256,
                max_ir_len: ir.len(),
            };
            let req = UniformConvolver::memory_requirements(config, &backend.fft).unwrap();
            let mut workspace = vec![0.0f32; req.total_f32];
            let mut bank_ws = vec![0.0f32; FilterBank::workspace_len(config, &bank_fft).unwrap()];
            let mut bank = FilterBank::new(config, &mut bank_ws, &bank_fft).unwrap();
            let mut conv =
                UniformConvolver::prepare(&ir, config, &mut workspace, backend.simd, backend.fft)
                    .unwrap();
            let block = config.block_size;
            // From the very first block: no warm-up call is excluded.
            assert_silent("uniform process_block, reset", || {
                for (i, o) in x.chunks_exact(block).zip(y.chunks_exact_mut(block)) {
                    conv.process_block(i, o).unwrap();
                }
                conv.reset();
                conv.process_block(&x[..block], &mut y[..block]).unwrap();
                let _ = black_box(conv.capabilities());
            });
            assert_silent("filter bank prepare and crossfade", || {
                bank.prepare(&ir, &bank_fft).unwrap();
                conv.process_block_crossfade(&x[..256], &mut y[..256], &mut bank)
                    .unwrap();
                conv.process_block(&x[256..512], &mut y[256..512]).unwrap();
            });
        }

        for spread in [false, true] {
            let backend = select(choice).unwrap();
            let config = HybridConfig {
                head_len: 64,
                tail_block_size: 64,
                max_ir_len: ir.len(),
                tail_mode: if spread {
                    TailMode::Spread
                } else {
                    TailMode::Burst
                },
            };
            let req = HybridConvolver::memory_requirements(config, &backend.fft).unwrap();
            let mut workspace = vec![0.0f32; req.total_f32];
            let mut conv =
                HybridConvolver::prepare(&ir, config, &mut workspace, backend.simd, backend.fft)
                    .unwrap();
            let label = if spread {
                "hybrid (spread tail)"
            } else {
                "hybrid"
            };
            assert_silent(label, || {
                for (i, o) in x.chunks(100).zip(y.chunks_mut(100)) {
                    conv.process_block(i, o).unwrap();
                }
                conv.reset();
                conv.process_block(&x[..37], &mut y[..37]).unwrap();
            });
        }

        {
            let backend = select(choice).unwrap();
            let plan = NonUniformPlan::default_profile(ir.len(), 32).unwrap();
            let req =
                NonUniformConvolver::<AnyFft>::memory_requirements(&plan, &backend.fft).unwrap();
            let mut workspace = vec![0.0f32; req.total_f32];
            let mut conv =
                NonUniformConvolver::prepare(&ir, plan, &mut workspace, backend.simd, backend.fft)
                    .unwrap();
            assert_silent("non-uniform", || {
                for (i, o) in x.chunks(48).zip(y.chunks_mut(48)) {
                    conv.process_block(i, o).unwrap();
                }
                black_box(conv.process_sample(0.5).unwrap());
                conv.reset();
                conv.process_block(&x[..32], &mut y[..32]).unwrap();
            });
        }

        {
            let backend = select(choice).unwrap();
            let config = MimoConfig {
                block_size: 128,
                inputs: 2,
                outputs: 2,
                max_ir_len: 900,
            };
            let req = MimoConvolver::memory_requirements(config, &backend.fft).unwrap();
            let mut workspace = vec![0.0f32; req.total_f32];
            let mut conv =
                MimoConvolver::prepare(config, &mut workspace, backend.simd, backend.fft).unwrap();
            for p in 0..2 {
                for q in 0..2 {
                    conv.set_path(p, q, &ir[..900]).unwrap();
                }
            }
            let (mut y0, mut y1) = (vec![0.0f32; 128], vec![0.0f32; 128]);
            assert_silent("mimo 2x2", || {
                for at in (0..4096).step_by(128) {
                    let inputs = [&x[at..at + 128], &x[at + 4096..at + 4224]];
                    let mut outputs = [&mut y0[..], &mut y1[..]];
                    conv.process_block(&inputs, &mut outputs).unwrap();
                }
                conv.reset();
            });
        }
        black_box(&y);
    }

    /// The raw primitives, including the ones no engine uses yet, and a refused call.
    fn raw_calls_do_not_touch_the_heap() {
        println!("raw wrapper calls:");
        let n = 2048;
        let setup = Setup::new_real(n).unwrap();
        let mut fft = RealFft::new(n).unwrap();
        let x = signal(n, 31);
        let mut input = AlignedBuf::zeroed(n).unwrap();
        input.as_mut_slice().copy_from_slice(&x);
        let mut a = AlignedBuf::zeroed(n).unwrap();
        let mut b = AlignedBuf::zeroed(n).unwrap();
        let mut work = AlignedBuf::zeroed(n).unwrap();
        assert_silent("transforms, reorder, zconvolve, refusal", || {
            for layout in [Layout::Ordered, Layout::Unordered] {
                for direction in [Direction::Forward, Direction::Backward] {
                    setup
                        .transform(
                            layout,
                            direction,
                            input.as_slice(),
                            a.as_mut_slice(),
                            work.as_mut_slice(),
                        )
                        .unwrap();
                    setup
                        .transform_in_place(
                            layout,
                            direction,
                            a.as_mut_slice(),
                            work.as_mut_slice(),
                        )
                        .unwrap();
                    fft.transform(layout, direction, input.as_slice(), b.as_mut_slice())
                        .unwrap();
                }
            }
            setup
                .reorder(Direction::Forward, input.as_slice(), a.as_mut_slice())
                .unwrap();
            setup
                .zconvolve_accumulate(input.as_slice(), a.as_slice(), b.as_mut_slice(), 0.5)
                .unwrap();
            assert!(
                setup
                    .reorder(Direction::Forward, &input.as_slice()[1..], a.as_mut_slice())
                    .is_err()
            );
        });
    }

    pub fn run() {
        println!("no_c_alloc: counter sensitivity");
        counters_are_live();
        for choice in [
            BackendChoice::Scalar,
            BackendChoice::RustSimd,
            BackendChoice::Native,
        ] {
            engines_do_not_touch_the_heap(choice);
        }
        raw_calls_do_not_touch_the_heap();
        println!("no_c_alloc: PASS");
    }
}

fn main() {
    #[cfg(all(target_os = "linux", target_env = "gnu", not(rtconv_sanitizer)))]
    linux::run();
    #[cfg(not(all(target_os = "linux", target_env = "gnu", not(rtconv_sanitizer))))]
    println!(
        "no_c_alloc: NOT_TESTED in this build (needs Linux/glibc without a sanitizer to replace malloc)"
    );
}
