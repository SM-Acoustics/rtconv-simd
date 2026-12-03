#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
# SPDX-License-Identifier: MPL-2.0

"""Fails when the vendored pffft is not byte-for-byte what docs/PROVENANCE.md records.

Checks, without network or git:
  * the set of files under crates/rtconv-kernels-native-sys/vendor/pffft is exactly the set in the
    table of docs/PROVENANCE.md (nothing added, nothing missing);
  * each file's size, SHA-256 and git blob id (SHA-1 of "blob <size>\\0" + bytes, the id upstream's
    git repository gives the same bytes) match the table, so a changed byte, a line-ending
    conversion or a local patch is caught;
  * LICENSES/LicenseRef-pffft-FFTPACK-UCAR.txt is byte-identical to the vendored LICENSE.txt;
  * .gitattributes keeps the vendor directory out of text conversion.

Usage (from anywhere):  python3 scripts/verify-vendored.py
"""
import hashlib
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DOC = ROOT / "docs" / "PROVENANCE.md"
ROW = re.compile(r"^\| `([^`]+)` \| `([0-9a-f]{40})` \| `([0-9a-f]{64})` \| (\d+) \|")

COMPONENTS = [
    (
        "pffft",
        ROOT / "crates" / "rtconv-kernels-native-sys" / "vendor" / "pffft",
        "<!-- vendored-files:begin -->",
        "<!-- vendored-files:end -->",
        "LICENSE.txt",
        ROOT / "LICENSES" / "LicenseRef-pffft-FFTPACK-UCAR.txt",
        "crates/rtconv-kernels-native-sys/vendor/** -text",
    ),
    (
        "esp-dsp",
        ROOT / "crates" / "rtconv-kernels-esp-dsp-sys" / "vendor" / "esp-dsp",
        "<!-- vendored-esp-dsp-files:begin -->",
        "<!-- vendored-esp-dsp-files:end -->",
        "LICENSE",
        ROOT / "LICENSES" / "Apache-2.0.txt",
        "crates/rtconv-kernels-esp-dsp-sys/vendor/** -text",
    ),
]


def blob_id(data: bytes) -> str:
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


def recorded_files(begin_marker: str, end_marker: str) -> dict:
    rows, inside = {}, False
    for line in DOC.read_text(encoding="utf-8").splitlines():
        if begin_marker in line:
            inside = True
        elif end_marker in line:
            inside = False
        elif inside and (m := ROW.match(line)):
            rows[m[1]] = (m[2], m[3], int(m[4]))
    return rows


def main() -> int:
    problems = []
    attributes = (ROOT / ".gitattributes").read_text(encoding="utf-8")
    total_files = 0

    for name, vendor, begin_m, end_m, lic_rel, lic_copy, attr_rule in COMPONENTS:
        rows = recorded_files(begin_m, end_m)
        if not rows:
            problems.append(f"{DOC}: no {name} table found ({begin_m})")
            continue
        present = {p.relative_to(vendor).as_posix() for p in vendor.rglob("*") if p.is_file()}
        for extra in sorted(present - set(rows)):
            problems.append(f"[{name}] not recorded in PROVENANCE.md: {extra}")
        for missing in sorted(set(rows) - present):
            problems.append(f"[{name}] recorded but missing: {missing}")
        for path, (blob, sha256, size) in sorted(rows.items()):
            if path not in present:
                continue
            data = (vendor / path).read_bytes()
            if len(data) != size:
                problems.append(f"[{name}] {path}: {len(data)} bytes, recorded {size}")
            if blob_id(data) != blob:
                problems.append(f"[{name}] {path}: git blob id {blob_id(data)}, recorded {blob}")
            if hashlib.sha256(data).hexdigest() != sha256:
                problems.append(f"[{name}] {path}: SHA-256 differs from the recorded one")

        if lic_copy.read_bytes() != (vendor / lic_rel).read_bytes():
            problems.append(f"[{name}] {lic_copy.name} is not identical to vendored {lic_rel}")

        if attr_rule not in attributes:
            problems.append(f"[{name}] .gitattributes does not freeze the vendor directory ({attr_rule})")
        total_files += len(rows)

    for problem in problems:
        print("FAIL:", problem)
    if not problems:
        print(f"ok: {total_files} vendored files match docs/PROVENANCE.md (pffft + esp-dsp)")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
