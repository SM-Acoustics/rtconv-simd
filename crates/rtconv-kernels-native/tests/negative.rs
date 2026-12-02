// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! Negative tests: every precondition of the C library is refused in safe Rust, before any FFI
//! call, and the one assert pffft has for alignment is shown to be live (so it is the wrapper's
//! validation, not luck, that keeps the process alive).

#![cfg(feature = "native-kernels")]

mod common;

use common::*;
use rtconv_kernels_native::{
    AlignedBuf, Buffer, Direction, Layout, NativeError, REQUIRED_ALIGN_BYTES, RealFft, Setup,
    is_aligned,
};

const SENTINEL: f32 = 7.0;

/// Valid for the 4-lane code: 32 * 2^a * 3^b * 5^c (and at most `MAX_SIZE`).
const VALID: [usize; 15] = [
    32,
    64,
    96,
    128,
    160,
    192,
    256,
    288,
    384,
    480,
    512,
    1024,
    1440,
    16384,
    1 << 20,
];
const INVALID: [usize; 14] = [
    0,
    1,
    2,
    16,
    31,
    33,
    48,
    63,
    100,
    1000,
    (1 << 20) + 32,
    1 << 21,
    (i32::MAX as usize) + 1,
    usize::MAX,
];

#[test]
fn invalid_sizes_are_rejected_and_valid_ones_accepted() {
    for n in INVALID {
        assert_eq!(
            Setup::new_real(n).unwrap_err(),
            NativeError::InvalidSize { n },
            "n = {n}"
        );
    }
    for n in VALID {
        let setup = Setup::new_real(n).unwrap_or_else(|e| panic!("n = {n}: {e}"));
        assert_eq!(setup.size(), n);
    }
}

fn run_all_calls(
    setup: &Setup,
    input: &[f32],
    output: &mut [f32],
    work: &mut [f32],
) -> Vec<Result<(), NativeError>> {
    let mut results = Vec::new();
    for layout in [Layout::Ordered, Layout::Unordered] {
        for direction in [Direction::Forward, Direction::Backward] {
            results.push(setup.transform(layout, direction, input, output, work));
        }
    }
    for direction in [Direction::Forward, Direction::Backward] {
        results.push(setup.reorder(direction, input, output));
    }
    results.push(setup.zconvolve_accumulate(input, input, output, 1.0));
    results
}

#[test]
fn misaligned_buffers_are_rejected_before_the_c_library_runs() {
    let n = 256;
    let setup = Setup::new_real(n).unwrap();
    let good_in = aligned_from(&random_signal(1, n));
    let mut good_out = AlignedBuf::zeroed(n).unwrap();
    let mut good_work = AlignedBuf::zeroed(n).unwrap();
    let mut backing_a = AlignedBuf::zeroed(n + 8).unwrap();
    let mut backing_b = AlignedBuf::zeroed(n + 8).unwrap();
    let mut backing_w = AlignedBuf::zeroed(n + 8).unwrap();

    // Elements 1..=3 are 4, 8 and 12 bytes off a 16-byte boundary; element 4 is on one.
    for skip in 1..=3 {
        // Input misaligned.
        backing_a.as_mut_slice().fill(0.25);
        let bad_in = &backing_a.as_slice()[skip..skip + n];
        assert!(!is_aligned(bad_in.as_ptr()));
        good_out.as_mut_slice().fill(SENTINEL);
        let r = setup.transform(
            Layout::Ordered,
            Direction::Forward,
            bad_in,
            good_out.as_mut_slice(),
            good_work.as_mut_slice(),
        );
        assert_eq!(
            r,
            Err(NativeError::Misaligned {
                what: Buffer::Input,
                required: REQUIRED_ALIGN_BYTES
            }),
            "input, skip {skip}"
        );
        assert!(
            good_out.as_slice().iter().all(|&v| v == SENTINEL),
            "output touched"
        );

        // Output misaligned.
        backing_b.as_mut_slice().fill(SENTINEL);
        let bad_out = &mut backing_b.as_mut_slice()[skip..skip + n];
        let r = setup.transform(
            Layout::Unordered,
            Direction::Backward,
            good_in.as_slice(),
            bad_out,
            good_work.as_mut_slice(),
        );
        assert_eq!(
            r,
            Err(NativeError::Misaligned {
                what: Buffer::Output,
                required: REQUIRED_ALIGN_BYTES
            }),
            "output, skip {skip}"
        );
        assert!(
            backing_b.as_slice().iter().all(|&v| v == SENTINEL),
            "output touched"
        );

        // Work misaligned: pffft does not assert on this one, so the wrapper is the only guard.
        backing_w.as_mut_slice().fill(SENTINEL);
        let bad_work = &mut backing_w.as_mut_slice()[skip..skip + n];
        let r = setup.transform(
            Layout::Ordered,
            Direction::Backward,
            good_in.as_slice(),
            good_out.as_mut_slice(),
            bad_work,
        );
        assert_eq!(
            r,
            Err(NativeError::Misaligned {
                what: Buffer::Work,
                required: REQUIRED_ALIGN_BYTES
            }),
            "work, skip {skip}"
        );
        assert!(
            backing_w.as_slice().iter().all(|&v| v == SENTINEL),
            "scratch touched"
        );
    }

    // Reorder and spectral product validate the same way.
    let bad = &backing_a.as_slice()[1..1 + n];
    assert!(matches!(
        setup.reorder(Direction::Forward, bad, good_out.as_mut_slice()),
        Err(NativeError::Misaligned {
            what: Buffer::Input,
            ..
        })
    ));
    assert!(matches!(
        setup.zconvolve_accumulate(good_in.as_slice(), bad, good_out.as_mut_slice(), 1.0),
        Err(NativeError::Misaligned {
            what: Buffer::SpectrumB,
            ..
        })
    ));
    assert!(matches!(
        setup.zconvolve_accumulate(bad, good_in.as_slice(), good_out.as_mut_slice(), 1.0),
        Err(NativeError::Misaligned {
            what: Buffer::SpectrumA,
            ..
        })
    ));
    let bad_ab = &mut backing_b.as_mut_slice()[2..2 + n];
    assert!(matches!(
        setup.zconvolve_accumulate(good_in.as_slice(), good_in.as_slice(), bad_ab, 1.0),
        Err(NativeError::Misaligned {
            what: Buffer::SpectrumAb,
            ..
        })
    ));
}

#[test]
fn sixteen_byte_alignment_is_enough() {
    // 16-byte aligned but not 64: the requirement of pffft's f32 code, nothing stricter.
    let n = 128;
    let setup = Setup::new_real(n).unwrap();
    let x = random_signal(5, n);
    let mut a = AlignedBuf::zeroed(n + 16).unwrap();
    let mut o = AlignedBuf::zeroed(n + 16).unwrap();
    let mut w = AlignedBuf::zeroed(n + 16).unwrap();
    a.as_mut_slice()[4..4 + n].copy_from_slice(&x);
    let input = &a.as_slice()[4..4 + n];
    assert_ne!((input.as_ptr() as usize) % 64, 0);
    assert!(is_aligned(input.as_ptr()));
    let (out, work) = (
        &mut o.as_mut_slice()[4..4 + n],
        &mut w.as_mut_slice()[4..4 + n],
    );
    setup
        .transform(Layout::Ordered, Direction::Forward, input, out, work)
        .unwrap();
    assert!(out.iter().any(|&v| v != 0.0));
}

#[test]
fn wrong_lengths_are_rejected_and_nothing_is_written() {
    let n = 64;
    let setup = Setup::new_real(n).unwrap();
    let input = aligned_from(&random_signal(2, n));
    let mut out = AlignedBuf::zeroed(n).unwrap();
    let mut work = AlignedBuf::zeroed(n).unwrap();
    let long = AlignedBuf::zeroed(n + 4).unwrap();
    let mut long_out = AlignedBuf::zeroed(n + 4).unwrap();

    for len in [0, 1, n - 1] {
        let short = &input.as_slice()[..len];
        let r = setup.transform(
            Layout::Ordered,
            Direction::Forward,
            short,
            out.as_mut_slice(),
            work.as_mut_slice(),
        );
        assert!(
            matches!(r, Err(NativeError::LengthMismatch { what: Buffer::Input, expected, actual }) if expected == n && actual == len),
            "{r:?}"
        );
    }
    let r = setup.transform(
        Layout::Ordered,
        Direction::Forward,
        long.as_slice(),
        out.as_mut_slice(),
        work.as_mut_slice(),
    );
    assert!(matches!(
        r,
        Err(NativeError::LengthMismatch {
            what: Buffer::Input,
            ..
        })
    ));
    long_out.as_mut_slice().fill(SENTINEL);
    let r = setup.transform(
        Layout::Ordered,
        Direction::Forward,
        input.as_slice(),
        long_out.as_mut_slice(),
        work.as_mut_slice(),
    );
    assert!(matches!(
        r,
        Err(NativeError::LengthMismatch {
            what: Buffer::Output,
            ..
        })
    ));
    assert!(long_out.as_slice().iter().all(|&v| v == SENTINEL));

    // Scratch shorter than N, including a truly empty slice: its pointer is dangling (4-byte
    // aligned, not null) and must never reach pffft.
    let r = setup.transform(
        Layout::Unordered,
        Direction::Forward,
        input.as_slice(),
        out.as_mut_slice(),
        &mut [],
    );
    assert_eq!(
        r,
        Err(NativeError::ScratchTooSmall {
            required: n,
            provided: 0
        })
    );
    for len in [1, n - 1] {
        let r = setup.transform(
            Layout::Unordered,
            Direction::Forward,
            input.as_slice(),
            out.as_mut_slice(),
            &mut work.as_mut_slice()[..len],
        );
        assert_eq!(
            r,
            Err(NativeError::ScratchTooSmall {
                required: n,
                provided: len
            })
        );
    }
    // A scratch longer than N is fine.
    let mut big = AlignedBuf::zeroed(n + 64).unwrap();
    setup
        .transform(
            Layout::Unordered,
            Direction::Forward,
            input.as_slice(),
            out.as_mut_slice(),
            big.as_mut_slice(),
        )
        .unwrap();

    // Same length rules for the spectral product.
    let short = &input.as_slice()[..n - 1];
    assert!(matches!(
        setup.zconvolve_accumulate(short, input.as_slice(), out.as_mut_slice(), 1.0),
        Err(NativeError::LengthMismatch {
            what: Buffer::SpectrumA,
            ..
        })
    ));
}

#[test]
fn every_entry_point_reports_the_same_error_for_the_same_bad_buffer() {
    let n = 64;
    let setup = Setup::new_real(n).unwrap();
    let input = aligned_from(&random_signal(3, n));
    let mut out = AlignedBuf::zeroed(n).unwrap();
    let mut work = AlignedBuf::zeroed(n).unwrap();
    let results = run_all_calls(
        &setup,
        input.as_slice(),
        out.as_mut_slice(),
        work.as_mut_slice(),
    );
    assert_eq!(results.len(), 7);
    assert!(results.iter().all(Result::is_ok), "{results:?}");

    let backing = aligned_from(&random_signal(4, n + 4));
    let bad = &backing.as_slice()[1..1 + n];
    out.as_mut_slice().fill(SENTINEL);
    let results = run_all_calls(&setup, bad, out.as_mut_slice(), work.as_mut_slice());
    assert!(
        results
            .iter()
            .all(|r| matches!(r, Err(NativeError::Misaligned { .. }))),
        "{results:?}"
    );
    assert!(out.as_slice().iter().all(|&v| v == SENTINEL));
}

#[test]
fn in_place_transform_validates_like_the_others() {
    let n = 64;
    let setup = Setup::new_real(n).unwrap();
    let mut work = AlignedBuf::zeroed(n).unwrap();
    let mut backing = AlignedBuf::zeroed(n + 4).unwrap();
    let mut good = AlignedBuf::zeroed(n).unwrap();
    for skip in 1..=3 {
        backing.as_mut_slice().fill(SENTINEL);
        let r = setup.transform_in_place(
            Layout::Ordered,
            Direction::Forward,
            &mut backing.as_mut_slice()[skip..skip + n],
            work.as_mut_slice(),
        );
        assert_eq!(
            r,
            Err(NativeError::Misaligned {
                what: Buffer::Input,
                required: REQUIRED_ALIGN_BYTES
            })
        );
        assert!(backing.as_slice().iter().all(|&v| v == SENTINEL));
        let r = setup.transform_in_place(
            Layout::Unordered,
            Direction::Backward,
            good.as_mut_slice(),
            &mut backing.as_mut_slice()[skip..skip + n],
        );
        assert!(matches!(
            r,
            Err(NativeError::Misaligned {
                what: Buffer::Work,
                ..
            })
        ));
    }
    let r = setup.transform_in_place(
        Layout::Ordered,
        Direction::Forward,
        &mut good.as_mut_slice()[..n - 1],
        work.as_mut_slice(),
    );
    assert!(matches!(r, Err(NativeError::LengthMismatch { .. })));
    let r = setup.transform_in_place(
        Layout::Ordered,
        Direction::Forward,
        good.as_mut_slice(),
        &mut [],
    );
    assert_eq!(
        r,
        Err(NativeError::ScratchTooSmall {
            required: n,
            provided: 0
        })
    );
}

/// `reorder` and `zconvolve_accumulate` are public API of a safe wrapper that no engine calls yet,
/// so each of their buffers is refused on its own, whatever the others are: taking one `check` out
/// of `setup.rs` must break this test. The bad buffer lives in a larger block of memory the test
/// owns, so that a call wrongly let through would write inside it (and show) instead of beyond it.
#[test]
fn reorder_and_the_spectral_product_check_every_buffer_on_its_own() {
    let n = 64;
    let setup = Setup::new_real(n).unwrap();
    let good_a = aligned_from(&random_signal(5, n));
    let good_b = aligned_from(&random_signal(6, n));
    let mut good_out = AlignedBuf::zeroed(n).unwrap();
    let mut backing = AlignedBuf::zeroed(n + 8).unwrap();

    // (offset, length): wrong lengths at an aligned start, then right length at a start that is
    // not 16-byte aligned.
    let mut cases = vec![(0, 0), (0, 1), (0, n - 1), (0, n + 1), (0, n + 8)];
    cases.extend((1..=3).map(|skip| (skip, n)));

    for (skip, len) in cases {
        let end = skip + len;
        let error = |what| {
            if skip == 0 {
                NativeError::LengthMismatch {
                    what,
                    expected: n,
                    actual: len,
                }
            } else {
                NativeError::Misaligned {
                    what,
                    required: REQUIRED_ALIGN_BYTES,
                }
            }
        };
        let untouched = |buf: &AlignedBuf| buf.as_slice().iter().all(|&v| v == SENTINEL);
        let label = format!("offset {skip}, length {len}");

        for direction in [Direction::Forward, Direction::Backward] {
            backing.as_mut_slice().fill(SENTINEL);
            good_out.as_mut_slice().fill(SENTINEL);
            let r = setup.reorder(
                direction,
                &backing.as_slice()[skip..end],
                good_out.as_mut_slice(),
            );
            assert_eq!(r, Err(error(Buffer::Input)), "reorder input, {label}");
            assert!(untouched(&good_out), "reorder input, {label}");

            let r = setup.reorder(
                direction,
                good_a.as_slice(),
                &mut backing.as_mut_slice()[skip..end],
            );
            assert_eq!(r, Err(error(Buffer::Output)), "reorder output, {label}");
            assert!(untouched(&backing), "reorder output, {label}");
        }

        let a = good_a.as_slice();
        let b = good_b.as_slice();
        good_out.as_mut_slice().fill(SENTINEL);
        let r = setup.zconvolve_accumulate(
            &backing.as_slice()[skip..end],
            b,
            good_out.as_mut_slice(),
            1.0,
        );
        assert_eq!(r, Err(error(Buffer::SpectrumA)), "product a, {label}");
        let r = setup.zconvolve_accumulate(
            a,
            &backing.as_slice()[skip..end],
            good_out.as_mut_slice(),
            1.0,
        );
        assert_eq!(r, Err(error(Buffer::SpectrumB)), "product b, {label}");
        assert!(untouched(&good_out), "product a and b, {label}");

        let r = setup.zconvolve_accumulate(a, b, &mut backing.as_mut_slice()[skip..end], 1.0);
        assert_eq!(r, Err(error(Buffer::SpectrumAb)), "product ab, {label}");
        assert!(untouched(&backing), "product ab, {label}");
    }

    // The same calls with all buffers right do run.
    setup
        .reorder(
            Direction::Forward,
            good_a.as_slice(),
            good_out.as_mut_slice(),
        )
        .unwrap();
    setup
        .zconvolve_accumulate(
            good_a.as_slice(),
            good_b.as_slice(),
            good_out.as_mut_slice(),
            1.0,
        )
        .unwrap();
}

#[test]
fn real_fft_uses_its_own_aligned_scratch_so_work_is_never_a_parameter() {
    let n = 512;
    let mut fft = RealFft::new(n).unwrap();
    assert_eq!(fft.setup().size(), n);
    let input = aligned_from(&random_signal(6, n));
    let mut out = AlignedBuf::zeroed(n).unwrap();
    for _ in 0..3 {
        fft.transform(
            Layout::Ordered,
            Direction::Forward,
            input.as_slice(),
            out.as_mut_slice(),
        )
        .unwrap();
    }
    assert!(out.as_slice().iter().any(|&v| v != 0.0));
    // The scratch is not a parameter: a bad buffer is the only thing that can be refused.
    let misaligned = &input.as_slice()[1..];
    assert!(matches!(
        fft.transform(
            Layout::Ordered,
            Direction::Forward,
            misaligned,
            out.as_mut_slice()
        ),
        Err(NativeError::LengthMismatch { .. })
    ));
}

/// The wrapper never builds a null pointer: pffft's stack fallback (`work == NULL`) is
/// unreachable by construction, not only by convention. Guards the source against a regression.
#[test]
fn library_source_never_passes_a_null_pointer() {
    let src = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
    let mut checked = 0;
    for entry in std::fs::read_dir(src).unwrap() {
        let path = entry.unwrap().path();
        if path.extension().is_none_or(|e| e != "rs") {
            continue;
        }
        let text = std::fs::read_to_string(&path).unwrap();
        for (n, line) in text.lines().enumerate() {
            let t = line.trim_start();
            if t.starts_with("#[cfg(test)]") {
                break;
            }
            if t.starts_with("//") {
                continue;
            }
            assert!(
                !t.contains("null()") && !t.contains("null_mut()") && !t.contains("ptr::null"),
                "{}:{}: {t}",
                path.display(),
                n + 1
            );
        }
        checked += 1;
    }
    assert!(checked >= 4, "found {checked} source files");
}

/// Proof that the assert exists and the wrapper is what stands in front of it: calling the C
/// function directly with a misaligned input aborts the process. Runs the call in a child (this
/// same test binary) and checks it died of the assert. Skipped when the C library was built with
/// `NDEBUG` (release profile without the `c-asserts` feature: the call would then be undefined
/// behaviour, which is exactly why the wrapper validates) and on Windows, where the CRT's abort
/// may open an error-reporting dialog; run it in Linux (WSL) to exercise it.
#[cfg(unix)]
#[test]
fn raw_misaligned_call_dies_on_the_c_assert() {
    use std::os::unix::process::ExitStatusExt;

    if std::env::var_os("RTCONV_NEGATIVE_CHILD").is_some() {
        return; // The child runs `raw_misaligned_call_child` only.
    }
    if !rtconv_kernels_native_sys::C_ASSERTS_ENABLED {
        eprintln!("C asserts compiled out (NDEBUG): not exercised");
        return;
    }
    let out = std::process::Command::new(std::env::current_exe().unwrap())
        .args([
            "--exact",
            "raw_misaligned_call_child",
            "--nocapture",
            "--test-threads=1",
        ])
        .env("RTCONV_NEGATIVE_CHILD", "1")
        .output()
        .unwrap();
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(!out.status.success(), "the child survived: {stderr}");
    assert_eq!(
        out.status.signal(),
        Some(6),
        "not SIGABRT: {:?}\n{stderr}",
        out.status
    );
    assert!(
        stderr.contains("VALIGNED"),
        "unexpected abort reason: {stderr}"
    );
}

#[cfg(unix)]
#[test]
fn raw_misaligned_call_child() {
    use rtconv_kernels_native_sys as ffi;

    if std::env::var_os("RTCONV_NEGATIVE_CHILD").is_none() {
        return;
    }
    let n = 256;
    let backing = AlignedBuf::zeroed(n + 4).unwrap();
    let mut out = AlignedBuf::zeroed(n).unwrap();
    let mut work = AlignedBuf::zeroed(n).unwrap();
    // SAFETY: deliberately violates the alignment precondition of pffft to observe its assert; the
    // setup is valid, every buffer holds `n` elements, and the process is expected to abort.
    unsafe {
        let setup = ffi::pffft_new_setup(n as i32, ffi::pffft_transform_t::PFFFT_REAL);
        assert!(!setup.is_null());
        // +1 byte violates VALIGNED on both 16-byte (SSE/RVV) and 4-byte (NEON/WASM/Helium) paths.
        ffi::pffft_transform_ordered(
            setup,
            backing
                .as_slice()
                .as_ptr()
                .cast::<u8>()
                .add(1)
                .cast::<f32>(),
            out.as_mut_slice().as_mut_ptr(),
            work.as_mut_slice().as_mut_ptr(),
            ffi::pffft_direction_t::PFFFT_FORWARD,
        );
    }
    unreachable!("pffft accepted a misaligned input");
}

#[test]
fn setup_create_and_drop_loop_is_stable() {
    // Leaks, double frees and use-after-free in the RAII path show up under ASan / LeakSanitizer.
    for round in 0..500 {
        let n = [32, 64, 96, 256, 1024][round % 5];
        let setup = Setup::new_real(n).unwrap();
        let mut fft = RealFft::new(n).unwrap();
        let input = aligned_from(&random_signal(round as u64, n));
        let mut out = AlignedBuf::zeroed(n).unwrap();
        fft.transform(
            Layout::Ordered,
            Direction::Forward,
            input.as_slice(),
            out.as_mut_slice(),
        )
        .unwrap();
        drop(setup);
    }
}
