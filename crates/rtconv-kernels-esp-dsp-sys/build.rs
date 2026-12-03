// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! Build script for `rtconv-kernels-esp-dsp-sys`.
//!
//! Without `esp-dsp-ansi` or `esp-dsp-pie`, this script does nothing so workspace builds remain
//! 100% C-free and ESP-toolchain-free.

#[allow(dead_code)]
mod build_flags;

fn main() {
    println!("cargo::rerun-if-changed=build.rs");
    println!("cargo::rerun-if-changed=build_flags.rs");

    let ansi = std::env::var_os("CARGO_FEATURE_ESP_DSP_ANSI").is_some();
    let pie = std::env::var_os("CARGO_FEATURE_ESP_DSP_PIE").is_some();
    if !ansi && !pie {
        return;
    }

    let target_arch = std::env::var("CARGO_CFG_TARGET_ARCH").unwrap_or_default();
    if pie && target_arch != "riscv32" {
        panic!(
            "`rtconv-kernels-esp-dsp-sys/esp-dsp-pie` requires a `riscv32` ESP32-P4 target \
             (got `{target_arch}`); enable `esp-dsp-ansi` for host testing"
        );
    }

    let vendor = std::path::PathBuf::from("vendor/esp-dsp");
    let shim = std::path::PathBuf::from("shim");
    for rel in [
        "shim/sdkconfig.h",
        "shim/esp_err.h",
        "shim/esp_attr.h",
        "shim/esp_log.h",
        "shim/esp_idf_version.h",
        "shim/pwroftwo.c",
        "shim/ansi_init.c",
    ] {
        println!("cargo::rerun-if-changed={rel}");
    }

    if ansi {
        build_ansi(&vendor, &shim, &target_arch);
    }
    if pie {
        build_pie(&vendor, &shim);
    }
}

fn check_compiler_flags(build: &cc::Build) {
    let cmd = build.get_compiler().to_command();
    let mut args: Vec<String> = cmd
        .get_args()
        .map(|a| a.to_string_lossy().into_owned())
        .collect();
    for env_key in ["CFLAGS", "CL", "_CL_"] {
        if let Ok(val) = std::env::var(env_key) {
            args.extend(val.split_whitespace().map(str::to_owned));
        }
    }
    let refs: Vec<&str> = args.iter().map(String::as_str).collect();
    if let Err(msg) = build_flags::check_c_flags(refs) {
        panic!("rtconv-kernels-esp-dsp-sys refused C flags: {msg}");
    }
}

fn build_ansi(vendor: &std::path::Path, shim: &std::path::Path, target_arch: &str) {
    let mut build = cc::Build::new();
    let is_msvc = build.get_compiler().is_like_msvc();
    build.warnings(false);
    build.include(shim);
    if is_msvc || (target_arch != "x86" && target_arch != "x86_64") {
        build.include(shim.join("non_x86"));
    }
    build.include(vendor.join("modules/common/include"));
    build.include(vendor.join("modules/fft/include"));
    build.include(vendor.join("modules/dotprod/include"));

    if is_msvc {
        build.flag("/fp:precise");
        build.define("_USE_MATH_DEFINES", None);
    } else {
        build.flag("-ffp-contract=off");
    }

    let files = [
        vendor.join("modules/fft/float/dsps_fft2r_fc32_ansi.c"),
        vendor.join("modules/fft/float/dsps_fft2r_bitrev_tables_fc32.c"),
        vendor.join("modules/fft/float/dsps_fft4r_fc32_ansi.c"),
        vendor.join("modules/fft/float/dsps_fft4r_bitrev_tables_fc32.c"),
        vendor.join("modules/dotprod/float/dsps_dotprod_f32_ansi.c"),
        shim.join("pwroftwo.c"),
        shim.join("ansi_init.c"),
    ];
    for f in &files {
        println!("cargo::rerun-if-changed={}", f.display());
        build.file(f);
    }

    check_compiler_flags(&build);
    build.compile("esp_dsp_rtconv_ansi");
}

fn build_pie(vendor: &std::path::Path, shim: &std::path::Path) {
    let mut build = cc::Build::new();
    build.warnings(false);
    build.define("RTCONV_ESP_DSP_PIE", "1");
    build.include(shim);
    build.include(vendor.join("modules/common/include"));
    build.include(vendor.join("modules/fft/include"));
    build.include(vendor.join("modules/dotprod/include"));
    build.flag("-march=rv32imafc_zicsr_zifencei_xespv_xesploop");
    build.flag("-mabi=ilp32f");
    build.flag("-ffp-contract=off");

    let files = [
        vendor.join("modules/fft/float/dsps_fft2r_fc32_arp4.S"),
        vendor.join("modules/fft/float/dsps_fft4r_fc32_arp4.S"),
        vendor.join("modules/dotprod/float/dsps_dotprod_f32_arp4.S"),
    ];
    for f in &files {
        println!("cargo::rerun-if-changed={}", f.display());
        build.file(f);
    }

    check_compiler_flags(&build);
    build.compile("esp_dsp_rtconv_pie");
}
