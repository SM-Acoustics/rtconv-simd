// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics) and contributors
// SPDX-License-Identifier: MPL-2.0

//! Sets `cfg(rtconv_sanitizer)` in builds with a Rust sanitizer. `tests/no_c_alloc.rs` replaces the
//! C allocator, which a sanitizer runtime also does: the two together crash at start-up. Pure Rust,
//! compiles no C.

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rustc-check-cfg=cfg(rtconv_sanitizer)");
    if std::env::var_os("CARGO_CFG_SANITIZE").is_some() {
        println!("cargo:rustc-cfg=rtconv_sanitizer");
    }
}
