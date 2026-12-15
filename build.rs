// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! Classifies the compilation target as having a hardware FPU or not and picks the native
//! numeric domain of `rtconv_simd::auto`.
//!
//! - `cfg(rtconv_no_fpu)`: targets whose `f32` arithmetic would be software-emulated (the `f32`
//!   engines leave the automatic layer and `auto::NativeElem = i32`, Q1.31). The `auto-q31`
//!   feature forces it on any target.
//! - `cfg(rtconv_q31)`: the Q1.31 engines are compiled, either requested with `q31` or
//!   needed by `auto` on an FPU-less / `auto-q31` build.
//!
//! On stable Rust the RISC-V `F`/`D` extensions are not exposed as `cfg(target_feature)`
//! (`riscv32imafc-unknown-none-elf`, used by ESP32-P4, and `riscv32imac-unknown-none-elf`, used
//! by ESP32-C6, report identical cfgs), so the ISA string of the target triple is inspected.

use std::env;

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-env-changed=TARGET");
    println!("cargo:rustc-check-cfg=cfg(rtconv_no_fpu)");
    println!("cargo:rustc-check-cfg=cfg(rtconv_q31)");

    emit_fpu_cfg();
}

fn emit_fpu_cfg() {
    let target = env::var("TARGET").unwrap_or_default();
    let arch = env::var("CARGO_CFG_TARGET_ARCH").unwrap_or_default();
    let abi = env::var("CARGO_CFG_TARGET_ABI").unwrap_or_default();
    let features = env::var("CARGO_CFG_TARGET_FEATURE").unwrap_or_default();
    let has_feature = |name: &str| features.split(',').any(|f| f == name);
    let feature = |name: &str| env::var_os(format!("CARGO_FEATURE_{name}")).is_some();
    let native_q31 = feature("AUTO_Q31");

    let has_fpu = match arch.as_str() {
        "riscv32" | "riscv64" => {
            // ISA letters follow the width, e.g. "riscv32imafc" -> "imafc", "riscv64gc" -> "gc".
            let isa = target
                .split('-')
                .next()
                .unwrap_or("")
                .trim_start_matches("riscv32")
                .trim_start_matches("riscv64");
            has_feature("f")
                || has_feature("d")
                || isa
                    .split('_')
                    .next()
                    .unwrap_or("")
                    .contains(['f', 'd', 'g'])
        }
        "arm" => {
            abi == "eabihf"
                || ["vfp2", "vfp3", "vfp4", "fp-armv8"]
                    .iter()
                    .any(|f| has_feature(f))
        }
        "avr" | "msp430" => false,
        // ESP32-S2 (Xtensa LX7) has no FPU; ESP32 and ESP32-S3 do.
        "xtensa" => !target.contains("esp32s2"),
        _ => true,
    };

    let no_fpu = native_q31 || !has_fpu;
    if no_fpu {
        println!("cargo:rustc-cfg=rtconv_no_fpu");
    }
    let q31_engines = feature("Q31") || (feature("AUTO") && no_fpu);
    if q31_engines {
        println!("cargo:rustc-cfg=rtconv_q31");
    }
}
