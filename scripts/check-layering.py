#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics) and contributors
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
DEBT = {("error", "formats"): "ConvError::Artifact(ArtifactError); see docs/ARCHITECTURE.md, phase 2"}


def layer_of(path):
    rel = path.replace("\\", "/").split("src/", 1)[1]
    for name in LAYERS:
        if rel.startswith(name + "/") or rel == name + ".rs":
            return name
    return None  # lib.rs, legacy.rs: the facade, not a layer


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
            elif dst != "legacy":
                problems.append(
                    f"{path}: `crate::{dst}` goes through the root facade or a legacy path; "
                    "import from the canonical layer module"
                )
    return problems, debts_seen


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
    debt = {"src/error.rs": "use crate::formats::artifact::ArtifactError;"}
    problems, debts = scan(debt)
    assert problems == [] and debts == {("error", "formats")}, "known debt not tracked"
    print("check-layering self-test: 6 PASS")


def main():
    if "--self-test" in sys.argv:
        self_test()
        return 0
    sources = {p: open(p, encoding="utf-8").read() for p in glob.glob("src/**/*.rs", recursive=True)}
    problems, debts_seen = scan(sources)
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
