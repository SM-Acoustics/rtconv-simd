#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics) and contributors
# SPDX-License-Identifier: MPL-2.0

"""Static worst-case stack depth for a RISC-V ELF (compile-only evidence, not a WCET proof).

Frame size of each function = the first `addi sp,sp,-N` (or `c.addi16sp sp,-N`) in its body;
call edges = direct `jal`/`call`/`tail`/`j` to a symbol, plus `auipc ra` + `jalr (ra)` pairs.
Indirect calls (`jalr` through a register) are counted and reported, because their targets
are unknown to this analysis. Paths into panic / `*_fail` functions are skipped (they diverge).

Limitations: the worst path is taken over every branch, including branches that a given
runtime state never takes (e.g. the Q1.15 fallback of a Q1.31 `AutoConvolver`); code the
ELF does not contain (ESP32-C6 ROM routines) has no frame; a function with a second stack
adjustment is undercounted (check with grep). llvm-objdump prints local labels (`<.L0 >:`)
inside function bodies; they are not function starts (treating them as such cut every body at
its first label and dropped the later calls, which under-estimated the `process_f32` path in
run 1, see docs/ESP32C6-DEVICE-RUN-2.md).

Usage:
  llvm-objdump -d -C --no-show-raw-insn <elf> > fw.dis
  python3 scripts/riscv-stack-depth.py fw.dis '<symbol substring>' [...]
"""
import re
import sys
from functools import lru_cache

dis = open(sys.argv[1]).read().splitlines()
roots = sys.argv[2:]
funcs = {}
starts = {}
for line in dis:
    m = re.match(r'^([0-9a-f]+) <(?!\.L)(.*)>:$', line)
    if m:
        starts[int(m.group(1), 16)] = m.group(2)
cur = None
last_auipc = None
for line in dis:
    m = re.match(r'^([0-9a-f]+) <(?!\.L)(.*)>:$', line)
    if m:
        cur = m.group(2)
        funcs[cur] = {"frame": 0, "calls": set(), "indirect": 0, "seen_frame": False}
        continue
    if cur is None:
        continue
    f = funcs[cur]
    ma = re.match(r'^\s*([0-9a-f]+):\s+auipc\s+ra,\s*(0x[0-9a-f]+|\d+)', line)
    if ma:
        imm = int(ma.group(2), 0)
        if imm >= 1 << 19:
            imm -= 1 << 20
        last_auipc = int(ma.group(1), 16) + (imm << 12)
        continue
    mj = re.match(r'^\s*[0-9a-f]+:\s+jalr\s+(-?0x[0-9a-f]+|-?\d+)\(ra\)', line)
    if mj and last_auipc is not None:
        tgt = last_auipc + int(mj.group(1), 0)
        last_auipc = None
        name = starts.get(tgt)
        if name is not None and name != cur:
            f["calls"].add(name)
            continue
    m = re.search(r'\baddi(?:16sp)?\s+sp,\s*sp,\s*-(0x[0-9a-f]+|\d+)', line)
    if m and not f["seen_frame"]:
        f["frame"] = int(m.group(1), 0)
        f["seen_frame"] = True
    m = re.search(r'\b(jal|jalr|call|tail|j)\s+(?:ra,\s*)?(?:-?0x[0-9a-f]+(?:\(ra\))?|[0-9a-f]+)\s+<(.+?)(?:\+0x[0-9a-f]+)?>\s*$', line)
    if m and m.group(1) == 'j' and m.group(2) == cur:
        m = None
    if m:
        tgt = m.group(2)
        if tgt != cur and not tgt.startswith('.L'):
            f["calls"].add(tgt)
    elif re.search(r'\bjalr\s+[a-z0-9]+\s*$', line) or re.search(r'\bjalr\s+ra,\s*0x0\([a-z0-9]+\)\s*$', line):
        f["indirect"] += 1

sys.setrecursionlimit(10000)


@lru_cache(maxsize=None)
def depth(name, stack=()):
    f = funcs.get(name)
    if f is None:
        return 0, [name]
    best, path = 0, []
    for c in f["calls"]:
        if c in stack:
            continue  # recursion: reported separately
        if "panic" in c or "slice_index_fail" in c or "_fail" in c:
            continue  # diverging error paths (panic handler loops forever)
        d, p = depth(c, stack + (name,))
        if d > best:
            best, path = d, p
    return f["frame"] + best, [f"{name} [{f['frame']} B]"] + path


for r in roots:
    matches = [n for n in funcs if r in n]
    for n in sorted(matches, key=len)[:3]:
        d, p = depth(n)
        ind = sum(funcs[x.split(' [')[0]]["indirect"] for x in p if x.split(' [')[0] in funcs)
        print(f"ROOT {n}\n  worst-case static stack = {d} B (indirect calls on path: {ind})")
        for step in p:
            print("    ", step[:160])

if not roots:
    rows = []
    for n in funcs:
        if "rtconv_simd" in n:
            d, p = depth(n)
            rows.append((d, n, p))
    rows.sort(reverse=True)
    for d, n, p in rows[:25]:
        print(f"{d:6} B  {n[:150]}")
