// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! Rejects C compiler flags that break IEEE 754 arithmetic (fast-math or floating-point
//! contraction) before compiling vendored `esp-dsp` sources. Unit-tested without a C compiler.

pub const FORBIDDEN_FAST_MATH: &[&str] = &[
    "-ffast-math",
    "-ofast",
    "-funsafe-math-optimizations",
    "-fassociative-math",
    "-freciprocal-math",
    "-ffinite-math-only",
    "/fp:fast",
    "/fp:contract",
];

/// Returns `Err(reason)` if `args` contains any forbidden fast-math or non-`off` contraction flag.
pub fn check_c_flags<'a>(args: impl IntoIterator<Item = &'a str>) -> Result<(), String> {
    let mut contraction: Option<String> = None;
    for raw in args {
        let low = raw.to_ascii_lowercase();
        if FORBIDDEN_FAST_MATH.contains(&low.as_str()) {
            return Err(format!("forbidden IEEE 754 hazard flag: `{raw}`"));
        }
        if low.starts_with("-ffp-model=") {
            return Err(format!("forbidden floating-point model override: `{raw}`"));
        }
        if let Some(val) = low.strip_prefix("-ffp-contract=") {
            contraction = Some(val.to_string());
        }
    }
    if let Some(val) = contraction
        && val != "off"
    {
        return Err(format!(
            "floating-point contraction must stay `off`, got `-ffp-contract={val}`"
        ));
    }
    Ok(())
}
