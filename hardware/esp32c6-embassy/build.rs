// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics) and contributors
// SPDX-License-Identifier: MPL-2.0

//! Links esp-hal's memory layout (in the build script rather than `.cargo/config.toml`
//! `rustflags`, so that a `RUSTFLAGS` environment variable, as set by CI, does not drop it).
fn main() {
    println!("cargo:rustc-link-arg=-Tlinkall.x");
}
