// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics) and contributors
// SPDX-License-Identifier: MPL-2.0

//! Which compiler flags may build pffft. Shared by `build.rs` and `tests/build_flags.rs`, so that
//! the rule that refuses a flag is the one under test.
//!
//! The promise (docs/NATIVE_KERNELS.md, "Build and instruction set") is that pffft's `f32` code is
//! plain IEEE 754 single precision, the SSE1 code path on x86, with every product and sum rounded
//! on its own. Three things break it:
//!
//! - fast-math flags, which let the compiler reassociate and drop NaN and infinity handling;
//! - floating-point contraction, which fuses a multiply and an add into one rounding;
//! - FMA being enabled on x86: pffft then selects explicit `_mm_fmadd_ps` intrinsics
//!   (`PFFFT_X86_HAVE_FMA` in `pf_fma_x86.h`), which no contraction flag turns off.
//!
//! `build.rs` appends `-mno-fma` on x86 for gcc and clang. `cc` puts builder flags after its own
//! defaults, so this overrides what it inherits from `RUSTFLAGS` (`-C target-feature=+fma`).
//! Flags from `CFLAGS` come last and could undo it, so they are checked here.
//!
//! ## Limits
//! The rule reads the argument list that `cc` builds, so it protects against an accidental
//! configuration, not a deliberate one. It does not see response files (`CFLAGS=@file`,
//! `_CL_=@file`), flags inside the compiler variable (`CC="gcc -ffast-math"`), compiler pass-through
//! (`-Xclang -target-feature -Xclang +fma`, `CCC_OVERRIDE_OPTIONS`, clang-cl's `/clang:`), or flags
//! it does not list (`-mfpmath=387`, `-fno-honor-nans`). Nothing checks the effect: compiling a
//! probe file with the same flags and refusing `__FMA__` or `__FAST_MATH__` would. See
//! docs/NATIVE_KERNELS.md, "Limits of that rule".

/// Flags that always change IEEE 754 results (compared in lower case, whole argument).
const NUMERICS_FLAGS: [&str; 9] = [
    "-ffast-math",
    "-ofast",
    "-funsafe-math-optimizations",
    "-ffinite-math-only",
    "-fassociative-math",
    "-freciprocal-math",
    "-fno-signed-zeros",
    "/fp:fast",
    "/fp:contract",
];

/// Options whose value is a path or a definition, never a compiler flag: a directory called
/// `geofast` must not look like `-Ofast`.
const PATH_PREFIXES: [&str; 8] = ["-I", "-L", "-D", "-U", "/I", "/D", "/U", "/Fo"];

/// Options that take their value as the next list entry.
const PATH_OPTIONS: [&str; 6] = ["-I", "-isystem", "-iquote", "-idirafter", "-include", "/I"];

/// Flags that turn FMA on in a gcc or clang that has already seen `-mno-fma`. Explicit `-m` flags
/// beat what `-march=` implies whatever the order, so `-march=` is not in this list; AVX-512
/// implies FMA in clang and so does undo `-mno-fma`.
const FMA_ENABLING: [&str; 3] = ["-mfma", "-mavx512", "-mavx10"];

/// Flags that can turn FMA on where there is no counter-flag (`cl`, `clang-cl`). `cl` defines
/// `__AVX2__`, which pffft takes as FMA, only from `/arch:AVX2` up; `/arch:AVX` is harmless.
const FMA_ENABLING_MSVC: [&str; 8] = [
    "-mfma",
    "-mavx512",
    "-mavx10",
    "-march=",
    "-mcpu=",
    "/arch:avx2",
    "/arch:avx512",
    "/arch:avx10",
];

/// What is wrong with `args`, one sentence per problem; empty when pffft may be built with them.
///
/// `msvc_like` is true for `cl` and `clang-cl`, which have no `-mno-fma` counter-flag, so any flag
/// that can enable FMA is refused wherever it appears. `x86` is true on x86 and x86-64 targets.
pub fn violations(args: &[String], msvc_like: bool, x86: bool) -> Vec<String> {
    let mut problems = Vec::new();
    let mut last_contract = None;
    let mut last_fma_off = None;
    let mut fma_enabling = Vec::new();
    let mut skip_next = false;

    for (position, arg) in args.iter().enumerate() {
        if skip_next {
            skip_next = false;
            continue;
        }
        if PATH_OPTIONS.contains(&arg.as_str()) {
            skip_next = true;
            continue;
        }
        if PATH_PREFIXES.iter().any(|prefix| arg.starts_with(prefix)) {
            continue;
        }
        let flag = arg.to_ascii_lowercase();

        if NUMERICS_FLAGS.contains(&flag.as_str()) {
            problems.push(format!(
                "{arg}: changes IEEE 754 results (fast-math or contraction)"
            ));
        } else if flag.starts_with("-ffp-model=") {
            problems.push(format!(
                "{arg}: -ffp-model can re-enable contraction after -ffp-contract=off"
            ));
        }
        if let Some(value) = flag.strip_prefix("-ffp-contract=") {
            last_contract = Some((arg, value.to_owned()));
        }
        if flag == "-mno-fma" {
            last_fma_off = Some(position);
        }
        let enabling: &[&str] = if msvc_like {
            &FMA_ENABLING_MSVC
        } else {
            &FMA_ENABLING
        };
        if x86 && enabling.iter().any(|prefix| flag.starts_with(prefix)) {
            fma_enabling.push((position, arg));
        }
    }

    if let Some((arg, value)) = last_contract
        && value != "off"
    {
        problems.push(format!(
            "{arg}: the last -ffp-contract is not `off`; contraction fuses a multiply and an add"
        ));
    }
    // Where a counter-flag exists, only what comes after it can undo it.
    for (position, arg) in fma_enabling {
        if msvc_like || last_fma_off.is_none_or(|off| position > off) {
            problems.push(format!(
                "{arg}: can enable FMA, and pffft then uses explicit fused multiply-add intrinsics"
            ));
        }
    }
    problems
}

/// Problems with the flags `cl` reads from its own environment variables (`CL` before the command
/// line, `_CL_` after it), which `cc` cannot see.
pub fn msvc_env_violations(value: &str) -> Vec<String> {
    let tokens: Vec<String> = value.split_whitespace().map(str::to_owned).collect();
    violations(&tokens, true, true)
}
