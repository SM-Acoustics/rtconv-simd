#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics) and contributors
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
VENDOR = ROOT / "crates" / "rtconv-kernels-native-sys" / "vendor" / "pffft"
DOC = ROOT / "docs" / "PROVENANCE.md"
ROW = re.compile(r"^\| `([^`]+)` \| `([0-9a-f]{40})` \| `([0-9a-f]{64})` \| (\d+) \|")


def blob_id(data: bytes) -> str:
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


def recorded_files() -> dict:
    rows, inside = {}, False
    for line in DOC.read_text(encoding="utf-8").splitlines():
        if "<!-- vendored-files:begin -->" in line:
            inside = True
        elif "<!-- vendored-files:end -->" in line:
            inside = False
        elif inside and (m := ROW.match(line)):
            rows[m[1]] = (m[2], m[3], int(m[4]))
    return rows


def main() -> int:
    problems = []
    rows = recorded_files()
    if not rows:
        problems.append(f"{DOC}: no vendored-files table found")
    present = {p.relative_to(VENDOR).as_posix() for p in VENDOR.rglob("*") if p.is_file()}
    for extra in sorted(present - set(rows)):
        problems.append(f"not recorded in PROVENANCE.md: {extra}")
    for missing in sorted(set(rows) - present):
        problems.append(f"recorded but missing: {missing}")
    for path, (blob, sha256, size) in sorted(rows.items()):
        if path not in present:
            continue
        data = (VENDOR / path).read_bytes()
        if len(data) != size:
            problems.append(f"{path}: {len(data)} bytes, recorded {size}")
        if blob_id(data) != blob:
            problems.append(f"{path}: git blob id {blob_id(data)}, recorded {blob}")
        if hashlib.sha256(data).hexdigest() != sha256:
            problems.append(f"{path}: SHA-256 differs from the recorded one")

    licence = ROOT / "LICENSES" / "LicenseRef-pffft-FFTPACK-UCAR.txt"
    if licence.read_bytes() != (VENDOR / "LICENSE.txt").read_bytes():
        problems.append(f"{licence.name} is not identical to the vendored LICENSE.txt")

    attributes = (ROOT / ".gitattributes").read_text(encoding="utf-8")
    if "crates/rtconv-kernels-native-sys/vendor/** -text" not in attributes:
        problems.append(".gitattributes does not freeze the vendor directory (-text)")

    for problem in problems:
        print("FAIL:", problem)
    if not problems:
        print(f"ok: {len(rows)} vendored files match docs/PROVENANCE.md")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
