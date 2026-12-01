// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics) and contributors
// SPDX-License-Identifier: MPL-2.0

//! Builds the vendored pffft v1.3.2 `f32` core (`vendor/pffft`, see `docs/PROVENANCE.md`) into a
//! static library.
//!
//! - **Instruction set.** pffft's `f32` code picks SSE / NEON / ... only from the compiler's
//!   predefined macros; it has no run-time dispatch (`fmv.h` belongs to the C++ files, which are
//!   not vendored). No ISA-widening flag is passed here (the one target flag is `-mno-fma`, below),
//!   so the library is built for the baseline of the *target* (x86-64: SSE, AArch64: NEON), never
//!   for the host: `-C target-cpu` in `RUSTFLAGS` does not reach the C compiler. `-C target-feature`
//!   does: `cc` maps it to `-m` flags, so a global `+avx2` makes the compiler emit AVX2 instructions
//!   too, while the SSE1 code path stays the one selected. A faster ISA needs its own,
//!   separately gated translation unit.
//! - **Floating point.** IEEE 754 semantics, checked by `build_flags.rs` on the final argument list
//!   (`CFLAGS` and the `CL`/`_CL_` variables of `cl` included): fast-math flags and any effective
//!   contraction (`-ffp-contract` other than `off`, `/fp:contract`, `-ffp-model`) fail the build.
//!   On x86, gcc and clang get `-mno-fma`, because with `__FMA__` defined pffft switches to explicit
//!   `_mm_fmadd_ps` intrinsics, which no contraction flag disables; it overrides `+fma` inherited
//!   from `RUSTFLAGS`, and flags that turn FMA on again after it (`CFLAGS=-mfma`) fail the build.
//!   `cl` and `clang-cl` have no such flag, so any FMA-enabling flag fails there. This guards against
//!   an accidental configuration only: see the limits in `build_flags.rs`.
//! - **Asserts.** pffft checks buffer alignment with `assert`. They stay active in debug builds
//!   and with the `c-asserts` feature, and are compiled out (`NDEBUG`) otherwise. The safe wrapper
//!   validates alignment first either way, so no assert is reachable through it.
//! - **Runtime.** The library needs a C runtime (`malloc`/`free` in setup, `libm`); targets without
//!   an OS (`target_os = "none"`) are refused instead of failing inside the C compiler.

use std::env;
use std::fs;
use std::path::PathBuf;

#[path = "build_flags.rs"]
mod build_flags;

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-changed=build_flags.rs");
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

    let target_arch = env::var("CARGO_CFG_TARGET_ARCH").unwrap_or_default();
    let x86 = matches!(target_arch.as_str(), "x86" | "x86_64");
    let tool = build.get_compiler();
    let msvc_like = tool.is_like_msvc();
    let compiler_family = if msvc_like {
        build.flag("/fp:precise");
        "msvc"
    } else {
        build.flag_if_supported("-ffp-contract=off");
        if tool.is_like_clang() || tool.is_like_gnu() {
            if x86 {
                build.flag("-mno-fma");
            }
            if tool.is_like_clang() { "clang" } else { "gnu" }
        } else {
            "other"
        }
    };

    // The final list: defaults (with what `cc` inherits from RUSTFLAGS), this script's flags, then
    // CFLAGS. `cl` also reads `CL` and `_CL_` itself, where `cc` cannot see them.
    let args: Vec<String> = build
        .get_compiler()
        .args()
        .iter()
        .map(|arg| arg.to_string_lossy().into_owned())
        .collect();
    let mut problems = build_flags::violations(&args, msvc_like, x86);
    if msvc_like {
        for variable in ["CL", "_CL_"] {
            println!("cargo:rerun-if-env-changed={variable}");
            if let Ok(value) = env::var(variable) {
                for problem in build_flags::msvc_env_violations(&value) {
                    problems.push(format!("{variable}: {problem}"));
                }
            }
        }
    }
    assert!(
        problems.is_empty(),
        "refusing the C compiler flags: the native backend keeps IEEE 754 single precision and \
         the SSE1 code path (see build_flags.rs).\n  {}",
        problems.join("\n  ")
    );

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
