// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics) and contributors
// SPDX-License-Identifier: MPL-2.0

//! Source-level guard for the layering rule of `docs/DESIGN-PLUG-AND-PLAY.md`: the engines, the
//! fixed-point kernels and the artifact parsers do not know which platform they run on. What a
//! platform changes (which engine is cheapest, whether a SIMD level exists, which numeric domain
//! is native) reaches them as a value (`SimdBackend`, `SelectionProfile`, a config field) or as a
//! *capability* cfg set by `build.rs` (`rtconv_no_fpu`, `rtconv_q31`, `rtconv_native_q31`), never
//! as the name of a CPU family, an operating system or a board.
//!
//! One exception exists and is listed: `FOLD_BY_DEFAULT` in `engine/direct/q31.rs` picks the
//! default of `prepare` from `target_arch = "riscv32"`, because folding a symmetric filter was
//! measured slower on the ESP32-C6. The explicit entry point `prepare_folded` already takes the
//! decision as a parameter; moving the default into the selection profile is open work.

use std::fs;
use std::path::{Path, PathBuf};

fn rust_files(dir: &Path, out: &mut Vec<PathBuf>) {
    for entry in fs::read_dir(dir).unwrap() {
        let path = entry.unwrap().path();
        if path.is_dir() {
            rust_files(&path, out);
        } else if path.extension().is_some_and(|e| e == "rs") {
            out.push(path);
        }
    }
}

/// Code lines (comments and the unit-test tail excluded) that name a platform.
fn platform_lines(file: &Path) -> Vec<(usize, String)> {
    let text = fs::read_to_string(file).unwrap();
    let names = [
        "target_arch",
        "target_os",
        "target_env",
        "target_vendor",
        "target_family",
        "esp32",
        "esp-idf",
        "embassy",
        "riscv",
        "cortex",
        "xtensa",
        "aarch64",
        "x86",
        "wasm",
    ];
    let mut out = Vec::new();
    for (n, line) in text.lines().enumerate() {
        let t = line.trim_start();
        if t.starts_with("#[cfg(") && t.contains("test") && !t.contains("not(test)") {
            break;
        }
        if t.starts_with("//") {
            continue;
        }
        let code = line.split("//").next().unwrap_or("").to_ascii_lowercase();
        if names.iter().any(|name| code.contains(name)) {
            out.push((n + 1, t.to_string()));
        }
    }
    out
}

#[test]
fn engines_kernels_and_parsers_do_not_name_a_platform() {
    let src = Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
    let mut files = Vec::new();
    for layer in ["engine", "dsp/fixed", "formats"] {
        rust_files(&src.join(layer), &mut files);
    }
    assert!(files.len() > 20, "found {} source files", files.len());

    // (file suffix, the exact line) of every tolerated exception.
    let allowed = [(
        "engine/direct/q31.rs",
        r#"const FOLD_BY_DEFAULT: bool = !cfg!(target_arch = "riscv32");"#,
    )];
    let mut offences = Vec::new();
    let mut used = vec![false; allowed.len()];
    for file in &files {
        for (n, line) in platform_lines(file) {
            let path = file.to_string_lossy().replace('\\', "/");
            if let Some(i) = allowed
                .iter()
                .position(|(suffix, l)| path.ends_with(suffix) && line == *l)
            {
                used[i] = true;
                continue;
            }
            offences.push(format!("{path}:{n}: {line}"));
        }
    }
    assert!(
        offences.is_empty(),
        "platform names in the portable layers:\n{}",
        offences.join("\n")
    );
    assert!(
        used.iter().all(|&u| u),
        "an allowed exception is gone: remove it from the list"
    );
}

/// The selection layer is where platform knowledge is allowed, and it must stay data: the
/// engines are reached through `prepare*` calls that take a profile or a config, never the other
/// way round. Nothing outside `auto`, `plan` and `dsp::backend` may name a built-in profile.
#[test]
fn only_the_selection_layer_names_built_in_profiles() {
    let src = Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
    let mut files = Vec::new();
    for layer in ["engine", "dsp", "formats"] {
        rust_files(&src.join(layer), &mut files);
    }
    let mut offences = Vec::new();
    for file in &files {
        let text = fs::read_to_string(file).unwrap();
        for (n, line) in text.lines().enumerate() {
            let t = line.trim_start();
            if t.starts_with("//") {
                continue;
            }
            if line.contains("SelectionProfile") || line.contains("preset_esp32") {
                offences.push(format!("{}:{}: {t}", file.display(), n + 1));
            }
        }
    }
    assert!(
        offences.is_empty(),
        "an engine, kernel or parser refers to a platform profile:\n{}",
        offences.join("\n")
    );
}
