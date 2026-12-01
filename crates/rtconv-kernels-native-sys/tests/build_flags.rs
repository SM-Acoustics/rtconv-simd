// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics) and contributors
// SPDX-License-Identifier: MPL-2.0

//! The rule that decides which C compiler flags may build pffft. It is the file `build.rs` uses
//! (`build_flags.rs`), included here, so these cases test the rule that refuses a build. They need
//! no C compiler.

#[path = "../build_flags.rs"]
mod build_flags;

use build_flags::{msvc_env_violations, violations};

fn args(list: &[&str]) -> Vec<String> {
    list.iter().map(|arg| (*arg).to_owned()).collect()
}

fn refused(list: &[&str], msvc_like: bool, x86: bool) -> bool {
    !violations(&args(list), msvc_like, x86).is_empty()
}

#[test]
fn the_flags_this_build_passes_are_accepted() {
    let gnu = [
        "-O3",
        "-ffunction-sections",
        "-fdata-sections",
        "-fPIC",
        "-m64",
        "-I/work/vendor/pffft/include/pffft",
        "-I/work/vendor/pffft/src",
        "-DPFFFT_STATIC_DEFINE",
        "-DNDEBUG",
        "-ffp-contract=off",
        "-mno-fma",
    ];
    assert_eq!(violations(&args(&gnu), false, true), Vec::<String>::new());
    let msvc = ["-nologo", "-MD", "-O2", "/fp:precise", "-DNDEBUG"];
    assert_eq!(violations(&args(&msvc), true, true), Vec::<String>::new());
}

#[test]
fn every_fast_math_flag_is_refused_whatever_its_case() {
    for flag in [
        "-ffast-math",
        "-Ofast",
        "-OFAST",
        "-funsafe-math-optimizations",
        "-ffinite-math-only",
        "-fassociative-math",
        "-freciprocal-math",
        "-fno-signed-zeros",
        "/fp:fast",
        "/fp:contract",
    ] {
        assert!(refused(&[flag], false, true), "{flag}");
        assert!(refused(&["-O2", flag, "-DNDEBUG"], true, false), "{flag}");
    }
}

#[test]
fn a_path_or_definition_that_contains_ofast_is_not_a_flag() {
    // A checkout in `.../geofast/` used to stop the build.
    for list in [
        &["-I/home/geofast/include"][..],
        &["-L/opt/ofast/lib"],
        &["-DOFAST=1", "-UOFAST"],
        &["-isystem", "/opt/ofast/inc"],
        &["-I", "/opt/ofast/inc"],
        &["/IC:\\geofast\\inc", "/DFAST"],
    ] {
        assert!(!refused(list, false, true), "{list:?}");
    }
    // The value after a path option is skipped, nothing else.
    assert!(refused(&["-isystem", "/opt/inc", "-Ofast"], false, true));
}

#[test]
fn flags_that_turn_a_hazard_off_are_not_refused() {
    for flag in [
        "-fno-fast-math",
        "-fno-associative-math",
        "-fno-finite-math-only",
        "-fsigned-zeros",
    ] {
        assert!(!refused(&[flag], false, true), "{flag}");
    }
}

#[test]
fn contraction_is_judged_by_the_last_flag() {
    assert!(!refused(&["-ffp-contract=off"], false, true));
    // `cc` puts CFLAGS after this script's flags: the later one wins in gcc and clang.
    assert!(refused(
        &["-ffp-contract=off", "-ffp-contract=fast"],
        false,
        true
    ));
    assert!(refused(
        &["-ffp-contract=off", "-ffp-contract=on"],
        false,
        true
    ));
    assert!(!refused(
        &["-ffp-contract=fast", "-ffp-contract=off"],
        false,
        true
    ));
    // clang's -ffp-model can set it too.
    assert!(refused(&["-ffp-model=fast"], false, true));
    assert!(refused(
        &["-ffp-contract=off", "-ffp-model=precise"],
        false,
        true
    ));
}

#[test]
fn fma_is_off_only_if_nothing_turns_it_on_after_mno_fma() {
    // RUSTFLAGS `-C target-feature=+avx2,+fma` arrives as `-mavx2 -mfma`, before this script's flag.
    assert!(!refused(&["-mavx2", "-mfma", "-mno-fma"], false, true));
    assert!(!refused(&["-march=haswell", "-mno-fma"], false, true));
    // Explicit `-m` flags beat what -march implies, whichever comes first.
    assert!(!refused(&["-mno-fma", "-march=haswell"], false, true));
    // CFLAGS come last and can undo it.
    assert!(refused(&["-mno-fma", "-mfma"], false, true));
    assert!(refused(&["-mno-fma", "-mavx512f"], false, true));
    assert!(refused(&["-mno-fma", "-mavx10.1"], false, true));
    // A compiler that was not given -mno-fma gets no benefit of the doubt.
    assert!(refused(&["-mfma"], false, true));
    // AVX alone does not define __FMA__.
    assert!(!refused(&["-mavx2", "-mno-fma"], false, true));
    // Nothing to protect elsewhere.
    assert!(!refused(&["-mfma"], false, false));
}

#[test]
fn cl_and_clang_cl_have_no_counter_flag_so_any_fma_flag_is_refused() {
    for flag in [
        "/arch:AVX2",
        "/arch:AVX512",
        "-mfma",
        "-march=haswell",
        "-mavx512f",
    ] {
        assert!(refused(&[flag], true, true), "{flag}");
        assert!(refused(&["-mno-fma", flag], true, true), "{flag}");
    }
    assert!(!refused(&["/arch:SSE2", "/arch:AVX"], true, true));
}

#[test]
fn the_cl_environment_variables_are_checked_like_flags() {
    assert!(msvc_env_violations("/fp:fast").len() == 1);
    assert!(msvc_env_violations("/O2 /arch:AVX2").len() == 1);
    assert!(msvc_env_violations("/W3 /MD /DNDEBUG /IC:\\geofast\\inc").is_empty());
    assert!(msvc_env_violations("").is_empty());
}

#[test]
fn a_refusal_names_the_flag() {
    let problems = violations(&args(&["-O2", "-ffast-math"]), false, true);
    assert_eq!(problems.len(), 1);
    assert!(problems[0].starts_with("-ffast-math:"), "{problems:?}");
}
