#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
# SPDX-License-Identifier: MPL-2.0

"""Fails when `src/` breaks the layering rules of docs/ARCHITECTURE.md.

Layers (an arrow means "may import"):

    auto -> engine, plan, dsp, formats, error
    engine -> plan, dsp, error
    plan -> dsp, error
    dsp -> error
    formats -> (nothing)
    error -> (nothing)

Real code is checked, not comments or `#[cfg(test)]` modules. Internal code must also import
from the canonical layer paths, never through the crate-root facade (`crate::ConvError`) or the
legacy module paths (`crate::fixed`, `crate::nonuniform`, ...), so that "who depends on whom"
stays visible. Known debts are listed in DEBT and must be removed, not extended.

SIMD and FFT are ports this crate does not own: vector code is written only against
`rtcore_dsp::simd` (sealed `Isa` / `FloatVec` / `Kernel`), and transforms come through the
`FftEngine` trait. No source file may name a SIMD library or a raw intrinsics module
(VENDOR_SIMD), and `Cargo.toml` may not depend on one (VENDOR_CRATES), so a library change
stays inside `rtcore-dsp` or `rtfft`.

Usage (from the repository root):
    python3 scripts/check-layering.py              check src/
    python3 scripts/check-layering.py --self-test  check the checker itself
"""
import glob
import re
import sys

LAYERS = ("engine", "plan", "dsp", "formats", "auto", "error")
ALLOWED = {
    "auto": {"engine", "plan", "dsp", "formats", "error"},
    "engine": {"plan", "dsp", "error"},
    "plan": {"dsp", "error"},
    "dsp": {"error"},
    "formats": set(),
    "error": set(),
}
# (from, to): reason. `ConvError::Artifact` makes the core error type know the file-format layer.
DEBT = {("error", "formats"): "ConvError::Artifact(FirError); see docs/ARCHITECTURE.md, phase 2"}
# Paths that would tie this crate to one SIMD implementation.
VENDOR_SIMD = ("fearless_simd", "core::arch", "std::arch", "core::simd", "std::simd")
# Dependencies that belong behind `rtcore-dsp` (SIMD) or `rtfft` (transforms).
VENDOR_CRATES = ("fearless_simd", "fearless_simd_macros", "microfft")


def layer_of(path):
    rel = path.replace("\\", "/").split("src/", 1)[1]
    for name in LAYERS:
        if rel.startswith(name + "/") or rel == name + ".rs":
            return name
    return None  # lib.rs: the root facade, not a layer


def code_of(text):
    text = text.split("#[cfg(test)]")[0]
    return "\n".join(l for l in text.splitlines() if not l.strip().startswith("//"))


def scan(sources):
    """`sources` maps a path such as `src/dsp/fft.rs` to its text. Returns (problems, debts)."""
    problems, debts_seen = [], set()
    for path in sorted(sources):
        src = layer_of(path)
        if src is None:
            continue
        code = code_of(sources[path])
        for m in re.finditer(r"crate::(\w+)", code):
            dst = m.group(1)
            if dst in LAYERS:
                if dst != src and dst not in ALLOWED[src]:
                    if (src, dst) in DEBT:
                        debts_seen.add((src, dst))
                    else:
                        problems.append(f"{path}: layer '{src}' must not import '{dst}'")
            else:
                problems.append(
                    f"{path}: `crate::{dst}` goes through the root facade or a non-layer path; "
                    "import from the canonical layer module"
                )
    return problems, debts_seen


def scan_vendor(sources):
    """SIMD library or intrinsics paths named in real code of any file under `src/`."""
    problems = []
    for path in sorted(sources):
        code = code_of(sources[path])
        for name in VENDOR_SIMD:
            if re.search(r"(?<![\w:])" + re.escape(name) + r"\b", code):
                problems.append(f"{path}: names `{name}`; write vector code against `rtcore_dsp::simd`")
    return problems


def scan_manifest(text):
    """Vendor SIMD / FFT crates declared as dependencies of the package."""
    problems = []
    for line in text.splitlines():
        key = line.split("=", 1)[0].strip().strip('"')
        if "=" in line and key in VENDOR_CRATES:
            problems.append(f"Cargo.toml: depends on `{key}`; use `rtcore-dsp` / `rtfft`")
    return problems


def self_test():
    """The checker must accept a valid tree and reject each kind of violation."""
    ok = {"src/engine/direct/f32.rs": "use crate::dsp::fft::FftSize;\nuse crate::error::ConvError;"}
    assert scan(ok) == ([], set()), "valid imports rejected"
    bad_up = {"src/dsp/fft.rs": "use crate::engine::direct::f32::DirectConvolver;"}
    assert scan(bad_up)[0], "upward import (dsp -> engine) not rejected"
    bad_root = {"src/engine/direct/f32.rs": "use crate::ConvError;"}
    assert scan(bad_root)[0], "root-facade import not rejected"
    bad_legacy = {"src/auto/mod.rs": "use crate::fixed::q15::Q15_SHIFT;"}
    assert scan(bad_legacy)[0], "legacy-path import not rejected"
    hidden = {"src/dsp/fft.rs": "// use crate::engine::x;\n#[cfg(test)]\nmod t { use crate::engine::y; }"}
    assert scan(hidden)[0] == [], "comments and test modules must be ignored"
    debt = {"src/error.rs": "use crate::formats::artifact::FirError;"}
    problems, debts = scan(debt)
    assert problems == [] and debts == {("error", "formats")}, "known debt not tracked"
    vendor = {"src/dsp/simd_kernels/dot.rs": "use fearless_simd::{Simd, SimdBase};"}
    assert scan_vendor(vendor), "SIMD library import not rejected"
    arch = {"src/dsp/simd_kernels/dot.rs": "let v = core::arch::x86_64::_mm_setzero_ps();"}
    assert scan_vendor(arch), "raw intrinsics path not rejected"
    port = {"src/dsp/simd_kernels/dot.rs": "use rtcore_dsp::simd::{Backend, FloatVec, Isa, Kernel};\n// fearless_simd"}
    assert scan_vendor(port) == [], "the rtcore_dsp port (or a comment) rejected"
    assert scan_manifest('microfft = { version = "0.6" }'), "vendor dependency not rejected"
    assert scan_manifest('rtfft = { git = "x" }\nstd = ["rtfft/std"]') == [], "port dependency rejected"
    print("check-layering self-test: 11 PASS")


def main():
    if "--self-test" in sys.argv:
        self_test()
        return 0
    sources = {p: open(p, encoding="utf-8").read() for p in glob.glob("src/**/*.rs", recursive=True)}
    problems, debts_seen = scan(sources)
    problems += scan_vendor(sources)
    problems += scan_manifest(open("Cargo.toml", encoding="utf-8").read())
    for edge in sorted(debts_seen):
        print(f"debt (allowed for now): {edge[0]} -> {edge[1]}: {DEBT[edge]}")
    for edge in sorted(set(DEBT) - debts_seen):
        problems.append(f"DEBT entry {edge} no longer occurs; remove it from the script")
    for p in problems:
        print("ERROR:", p)
    print(f"check-layering: {len(problems)} problem(s), {len(debts_seen)} known debt(s)")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
