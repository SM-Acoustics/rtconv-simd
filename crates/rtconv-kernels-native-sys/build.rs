// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics) and contributors
// SPDX-License-Identifier: MPL-2.0

//! Builds the vendored pffft v1.3.2 `f32` core (`vendor/pffft`, see `docs/PROVENANCE.md`) into a
//! static library.
//!
//! - **Instruction set.** pffft's `f32` code picks SSE / NEON / ... only from the compiler's
//!   predefined macros; it has no run-time dispatch (`fmv.h` belongs to the C++ files, which are
//!   not vendored). No ISA flag is passed here, so the library is built for the baseline of the
//!   *target* (x86-64: SSE, AArch64: NEON), never for the host: `-C target-cpu=native` in
//!   `RUSTFLAGS` does not reach the C compiler, and the library cannot execute an instruction the
//!   target lacks. A faster ISA needs its own, separately gated translation unit.
//! - **Floating point.** IEEE 754 semantics: contraction into FMA is off (`-ffp-contract=off`,
//!   `/fp:precise`) and the build fails when any flag, `CFLAGS` included, asks for fast-math.
//! - **Asserts.** pffft checks buffer alignment with `assert`. They stay active in debug builds
//!   and with the `c-asserts` feature, and are compiled out (`NDEBUG`) otherwise. The safe wrapper
//!   validates alignment first either way, so no assert is reachable through it.
//! - **Runtime.** The library needs a C runtime (`malloc`/`free` in setup, `libm`); targets without
//!   an OS (`target_os = "none"`) are refused instead of failing inside the C compiler.

use std::env;
use std::fs;
use std::path::PathBuf;

/// Substrings (lower case) of compiler flags that change IEEE 754 results.
const FORBIDDEN_FLAGS: [&str; 5] = [
    "fast-math",
    "ofast",
    "/fp:fast",
    "unsafe-math",
    "finite-math-only",
];

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-changed=vendor/pffft");

    // Without the `pffft` feature nothing is compiled: a `--workspace` build must not need a C
    // compiler (this build script itself is Rust-only).
    if env::var_os("CARGO_FEATURE_PFFFT").is_none() {
        return;
    }

    let target_os = env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
    let target_family = env::var("CARGO_CFG_TARGET_FAMILY").unwrap_or_default();
    assert!(
        !matches!(target_os.as_str(), "none" | "unknown"),
        "rtconv-kernels-native-sys needs a C runtime (malloc/free, libm); target_os = {target_os:?} has none"
    );

    let manifest = PathBuf::from(env::var_os("CARGO_MANIFEST_DIR").expect("set by cargo"));
    let out_dir = PathBuf::from(env::var_os("OUT_DIR").expect("set by cargo"));
    let vendor = manifest.join("vendor").join("pffft");

    let c_asserts = env::var_os("CARGO_FEATURE_C_ASSERTS").is_some()
        || env::var("PROFILE").is_ok_and(|profile| profile == "debug");

    let mut build = cc::Build::new();
    build
        .include(vendor.join("include").join("pffft"))
        .include(vendor.join("src"))
        .file(vendor.join("src").join("pffft.c"))
        .file(vendor.join("src").join("pffft_common.c"))
        // pffft.h's own switch for a static library: without it MSVC makes PFFFT_EXPORT
        // `dllimport` and rejects the function definitions (C2491).
        .define("PFFFT_STATIC_DEFINE", None)
        // Third-party code: its warnings are not ours to fix (the vendored bytes stay untouched).
        .warnings(false);
    if !c_asserts {
        build.define("NDEBUG", None);
    }

    let tool = build.get_compiler();
    let compiler_family = if tool.is_like_msvc() {
        build.flag("/fp:precise");
        "msvc"
    } else {
        build.flag_if_supported("-ffp-contract=off");
        if tool.is_like_clang() {
            "clang"
        } else if tool.is_like_gnu() {
            "gnu"
        } else {
            "other"
        }
    };

    for arg in build.get_compiler().args() {
        let arg = arg.to_string_lossy().to_ascii_lowercase();
        assert!(
            !FORBIDDEN_FLAGS.iter().any(|bad| arg.contains(bad)),
            "refusing C flag {arg:?}: the native backend must keep IEEE 754 semantics"
        );
    }

    build.compile("pffft_rtconv");
    if target_family.contains("unix") {
        println!("cargo:rustc-link-lib=m");
    }

    fs::write(
        out_dir.join("build_info.rs"),
        format!(
            "/// `true` when pffft was compiled with `assert()` active (debug profile or the `c-asserts` feature).\n\
             pub const C_ASSERTS_ENABLED: bool = {c_asserts};\n\
             /// Family of the C compiler that built pffft: `\"msvc\"`, `\"clang\"`, `\"gnu\"` or `\"other\"`.\n\
             pub const C_COMPILER_FAMILY: &str = \"{compiler_family}\";\n"
        ),
    )
    .expect("write build_info.rs");
}
