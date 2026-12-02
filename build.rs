// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! Classifies the compilation target as having a hardware FPU or not and picks the native
//! numeric domain of `rtconv_simd::auto`.
//!
//! - `cfg(rtconv_no_fpu)`: targets whose `f32` arithmetic would be software-emulated (the `f32`
//!   engines leave the automatic layer). The features `native-q15` and `native-q31` force it on
//!   any target.
//! - `cfg(rtconv_native_q31)`: `auto::NativeElem = i32` (Q1.31). Default on FPU-less targets;
//!   forced on any target by `native-q31`. The `native-q15` feature (compact profile for
//!   extremely limited targets) opts out of it unless `native-q31` is also enabled.
//! - `cfg(rtconv_q31)`: the Q1.31 engines are compiled, either requested with `fixed-q31` or
//!   needed by `auto` because the native domain is Q1.31.
//!
//! On stable Rust the RISC-V `F`/`D` extensions are not exposed as `cfg(target_feature)`
//! (`riscv32imafc-unknown-none-elf`, used by ESP32-P4, and `riscv32imac-unknown-none-elf`, used
//! by ESP32-C6, report identical cfgs), so the ISA string of the target triple is inspected.

use std::env;
use std::f64::consts::PI;
use std::fmt::Write as _;
use std::fs;
use std::path::PathBuf;

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-env-changed=TARGET");
    println!("cargo:rustc-check-cfg=cfg(rtconv_no_fpu)");
    println!("cargo:rustc-check-cfg=cfg(rtconv_native_q31)");
    println!("cargo:rustc-check-cfg=cfg(rtconv_q31)");

    emit_fpu_cfg();
    generate_fft_tables();
}

fn emit_fpu_cfg() {
    let target = env::var("TARGET").unwrap_or_default();
    let arch = env::var("CARGO_CFG_TARGET_ARCH").unwrap_or_default();
    let abi = env::var("CARGO_CFG_TARGET_ABI").unwrap_or_default();
    let features = env::var("CARGO_CFG_TARGET_FEATURE").unwrap_or_default();
    let has_feature = |name: &str| features.split(',').any(|f| f == name);
    let feature = |name: &str| env::var_os(format!("CARGO_FEATURE_{name}")).is_some();
    let native_q15 = feature("NATIVE_Q15");
    let native_q31 = feature("NATIVE_Q31");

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

    if native_q15 || native_q31 || !has_fpu {
        println!("cargo:rustc-cfg=rtconv_no_fpu");
    }
    // Q1.31 is the native domain without an FPU; `native-q15` selects the compact Q1.15
    // profile instead, and `native-q31` wins when both features are on (`--all-features`).
    let q31_native = native_q31 || (!has_fpu && !native_q15);
    if q31_native {
        println!("cargo:rustc-cfg=rtconv_native_q31");
    }
    if feature("FIXED_Q31") || (feature("AUTO") && q31_native) {
        println!("cargo:rustc-cfg=rtconv_q31");
    }
}

/// Generates single-table quarter-wave twiddle ROMs in `OUT_DIR`:
/// - `simd_fft_tables_gen.rs`: `[f32; 4097]` (`16,388 B` ROM) for `N <= 16384`, computed in
///   `f64` (`p = 53`) and rounded to `f32` (`p = 24`) under round-to-nearest-even: IEEE Std
///   754-1985 §4.1 (round to nearest is the default and, on a tie, the value whose least
///   significant bit is zero is delivered) and §5.3 (conversion to a narrower format is rounded
///   as in §4).
/// - `fft_q15_tables_gen.rs`: `[i16; 513]` (`1,026 B` ROM) for `N <= 2048`, computed in `f64`
///   and rounded with round-to-nearest-even (`f64::round_ties_even`).
/// - `fft_q31_tables_gen.rs`: `[i32; 513]` (`2,052 B` ROM) Q1.31 table for the 32-bit-mantissa
///   BFP FFT (`N <= 2048`), same construction.
fn generate_fft_tables() {
    let out_dir = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR not set"));

    // 1. f32 twiddle ROMs for N_MAX = 16384:
    //    - `compact-fft-rom`: single quarter-wave cosine table `[f32; 4097]` (`16,388 B`).
    //    - default: contiguous per-stage Q1 cosine/sine tables `TW_W1_COS`/`TW_W1_SIN`
    //      (`[f32; 8188]` each = `65,504 B` total) for stages `s = 4, 8, ..., 4096`
    //      (offset `s - 4`, length `s`, angle `2*pi*k / (4*s)`), enabling unit-stride SIMD loads
    //      across Stockham Radix-4 stages, staged DIT stages, and R2C/C2R untangling.
    const F32_N_MAX: usize = 16_384;
    const F32_Q: usize = F32_N_MAX / 4;
    const F32_W1_LEN: usize = 2 * F32_Q - 4; // 4 + 8 + ... + 4096 = 8188
    let mut f32_src = String::with_capacity(F32_W1_LEN * 56 + F32_Q * 24 + 1024);
    f32_src.push_str(
        "// Auto-generated by build.rs: IEEE 754 f64->f32 RNE twiddle ROMs for SimdFixedFftBackend.\n",
    );

    // 1a. Compact quarter-wave cosine table (`16,388 B`), compiled under `compact-fft-rom`.
    f32_src.push_str("#[cfg(feature = \"compact-fft-rom\")]\n");
    let _ = writeln!(f32_src, "pub(crate) const TW_QUARTER: usize = {F32_Q};");
    f32_src.push_str("#[cfg(feature = \"compact-fft-rom\")]\n");
    let _ = writeln!(
        f32_src,
        "pub(crate) static TW_COS_Q: [f32; {}] = [",
        F32_Q + 1
    );
    for k in 0..=F32_Q {
        let val: f32 = if k == 0 {
            1.0f32
        } else if k == F32_Q {
            0.0f32
        } else {
            let angle = 2.0 * PI * (k as f64) / (F32_N_MAX as f64);
            angle.cos() as f32
        };
        let bits = val.to_bits();
        let _ = writeln!(f32_src, "    f32::from_bits(0x{bits:08x}),");
    }
    f32_src.push_str("];\n");

    // 1b. Contiguous per-stage Q1 cosine & sine tables (`65,504 B`), compiled by default.
    f32_src.push_str("#[cfg(not(feature = \"compact-fft-rom\"))]\n");
    let _ = writeln!(f32_src, "pub(crate) const TW_W1_LEN: usize = {F32_W1_LEN};");
    f32_src.push_str("#[cfg(not(feature = \"compact-fft-rom\"))]\n");
    let _ = writeln!(
        f32_src,
        "pub(crate) static TW_W1_COS: [f32; {F32_W1_LEN}] = ["
    );
    let mut s = 4usize;
    while s <= F32_Q {
        for k in 0..s {
            let val: f32 = if k == 0 {
                1.0f32
            } else {
                let angle = 2.0 * PI * (k as f64) / ((4 * s) as f64);
                angle.cos() as f32
            };
            let bits = val.to_bits();
            let _ = writeln!(f32_src, "    f32::from_bits(0x{bits:08x}),");
        }
        s <<= 1;
    }
    f32_src.push_str("];\n");

    f32_src.push_str("#[cfg(not(feature = \"compact-fft-rom\"))]\n");
    let _ = writeln!(
        f32_src,
        "pub(crate) static TW_W1_SIN: [f32; {F32_W1_LEN}] = ["
    );
    let mut s = 4usize;
    while s <= F32_Q {
        for k in 0..s {
            let val: f32 = if k == 0 {
                0.0f32
            } else {
                let angle = 2.0 * PI * (k as f64) / ((4 * s) as f64);
                angle.sin() as f32
            };
            let bits = val.to_bits();
            let _ = writeln!(f32_src, "    f32::from_bits(0x{bits:08x}),");
        }
        s <<= 1;
    }
    f32_src.push_str("];\n");

    fs::write(out_dir.join("simd_fft_tables_gen.rs"), f32_src)
        .expect("failed to write simd_fft_tables_gen.rs");

    // 2. Q1.15 quarter-wave cosine table for N_MAX = 2048 (Q = 512, 513 entries = 1,026 B).
    const Q15_N_MAX: usize = 2_048;
    const Q15_Q: usize = Q15_N_MAX / 4;
    let mut q15_src = String::with_capacity(Q15_Q * 8 + 512);
    q15_src.push_str(
        "// Auto-generated by build.rs: Q1.15 RNE quarter-wave cosine table for N <= 2048.\n",
    );
    let _ = writeln!(
        q15_src,
        "pub(crate) const MAX_Q15_FFT_SIZE: usize = {Q15_N_MAX};"
    );
    let _ = writeln!(q15_src, "pub(crate) const Q15_TW_QUARTER: usize = {Q15_Q};");
    let _ = writeln!(
        q15_src,
        "pub(crate) static TWIDDLE_COS_Q_2048: [i16; {}] = [",
        Q15_Q + 1
    );
    for k in 0..=Q15_Q {
        let val: i16 = if k == 0 {
            i16::MAX
        } else if k == Q15_Q {
            0
        } else {
            let angle = 2.0 * PI * (k as f64) / (Q15_N_MAX as f64);
            let scaled = (32768.0 * angle.cos()).round_ties_even() as i32;
            scaled.clamp(i16::MIN as i32, i16::MAX as i32) as i16
        };
        let _ = writeln!(q15_src, "    {val},");
    }
    q15_src.push_str("];\n");
    fs::write(out_dir.join("fft_q15_tables_gen.rs"), q15_src)
        .expect("failed to write fft_q15_tables_gen.rs");

    // 3. Q1.31 quarter-wave cosine table for N_MAX = 2048 (Q = 512, 513 entries = 2,052 B),
    //    `round_ties_even(2^31 * cos(2*pi*k/2048))` (IEEE Std 754-1985 §4.1 rounding of the
    //    f64 value, then RNE to the Q1.31 grid). `cos(0) = 1` does not fit Q1.31 and is stored
    //    as `i32::MAX`; the FFT applies the exact unit twiddles `W^0 = 1` and `W^{N/4} = -j`
    //    without this table, so that entry is never read.
    const Q31_N_MAX: usize = 2_048;
    const Q31_Q: usize = Q31_N_MAX / 4;
    let mut q31_src = String::with_capacity(Q31_Q * 16 + 512);
    q31_src.push_str(
        "// Auto-generated by build.rs: Q1.31 RNE quarter-wave cosine table for N <= 2048.\n",
    );
    let _ = writeln!(
        q31_src,
        "pub(crate) const MAX_Q31_FFT_SIZE: usize = {Q31_N_MAX};"
    );
    let _ = writeln!(q31_src, "pub(crate) const Q31_TW_QUARTER: usize = {Q31_Q};");
    let _ = writeln!(
        q31_src,
        "pub(crate) static TWIDDLE_COS_Q31_2048: [i32; {}] = [",
        Q31_Q + 1
    );
    for k in 0..=Q31_Q {
        let val: i32 = if k == 0 {
            i32::MAX
        } else if k == Q31_Q {
            0
        } else {
            let angle = 2.0 * PI * (k as f64) / (Q31_N_MAX as f64);
            let scaled = (2_147_483_648.0 * angle.cos()).round_ties_even() as i64;
            scaled.clamp(i32::MIN as i64, i32::MAX as i64) as i32
        };
        let _ = writeln!(q31_src, "    {val},");
    }
    q31_src.push_str("];\n");
    fs::write(out_dir.join("fft_q31_tables_gen.rs"), q31_src)
        .expect("failed to write fft_q31_tables_gen.rs");
}
