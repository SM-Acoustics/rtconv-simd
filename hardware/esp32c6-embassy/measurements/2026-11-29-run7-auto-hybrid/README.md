<!--
SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics) and contributors
SPDX-License-Identifier: MPL-2.0
-->

# Run 7: `AutoConvolver` with the cost-model selection, on the board (2026-11-29)

First run of the firmware with the measured, engine-level selection of the automatic layer
(issues #30 and #24): the same `sweep` firmware as runs 5 and 6, built from the tree of the commit
that adds `src/auto/select.rs` (`git log -- src/auto/select.rs`), `rustc 1.100.1`, ELF SHA-256 in
`fw.sha256`. Board, command and procedure as [run 5](../2026-11-29-run5-sweep/README.md);
`RUSTUP_TOOLCHAIN=1.100.1 FEATURES=sweep RUN_SECONDS=900 flash-run.sh <dir>`.

| Item | Result |
| :--- | :--- |
| Evidence label | `DEVICE_VERIFIED` for the numbers of this board and build; not a WCET proof |
| Numerics | `hashes=8/8`, `errors=0`: the scenario `auto_q31_2048_i32` now runs the Q1.31 hybrid (`B = 64`), its new hash `0xd5a049248c1516a2` is the host value, i.e. **the hybrid path is bit-exact on silicon** |
| `auto_q31_2048_i32` | 346k cycles per 64-sample block on average (was 462k), worst block 386k (was 621k): 162 % of the 48 kHz budget (was 217 %) |
| Selection | `Direct` up to 192 taps, `Hybrid` from 256 taps (hybrid `B = 32` at 256, `B = 64` above) at 64-sample callbacks; with default hints the `auto` rows at 32 and 128-sample callbacks use `B = 64` too (the sweep did not pass the callback length yet; run 8 does) |
| `auto` against the best measured candidate (64-sample callbacks) | 1.00 to 1.08 of the best candidate's worst call at every length from 128 to 2,048 taps (1.15 at 64 taps, where the wrapper's own per-call cost shows) |
| Stack criterion | `stack<=512B:3/6`, `RESULT=FAIL`, as in runs 2 to 6. Native `i32` path 440 B (was 460), interleaved stereo 488 B (was 524, now inside the 512 B budget); the Q1.15 `i16` path 524 B (was 508, now outside it); the `i16`/`f32` I/O on the Q1.31 engines are outside it as before (568 / 840 B). The budget and the scope are the project's, not changed here |
