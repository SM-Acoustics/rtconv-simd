<!--
SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics) and contributors
SPDX-License-Identifier: MPL-2.0
-->

# Run 6: engine x taps x callback-length cycle sweep (2026-11-29)

Raw data for issues #24 and #30: cycles per callback of every Q1.31 candidate that
`AutoConvolver` could pick on the ESP32-C6, for callbacks of 32, 64 and 128 samples. Same
procedure and board as [run 5](../2026-11-29-run5-sweep/README.md); the 64-sample rows repeat it
(a repeatability check: over the 69 rows in common the means differ by 1.4 % at the median and 2.5 % at most).

| Item | Value |
| :--- | :--- |
| Evidence label | `DEVICE_VERIFIED` for these cycle counts on this board and build; not a WCET proof (the worst call is the maximum of `96 * 64 / L` calls, including the first, cold-cache one) |
| Firmware | `hardware/esp32c6-embassy` with `--features sweep`, built from the tree of commit `01e2649` (the previous `rtconv-simd` selection logic, before the cost-model change), `rustc 1.100.1`, ELF SHA-256 in `fw.sha256` |
| Board, command | as run 5 (`RUSTUP_TOOLCHAIN=1.100.1 FEATURES=sweep RUN_SECONDS=900 flash-run.sh <dir>`) |
| Sweep | `L = 64` over 64..4096 taps; `L = 32` and `L = 128` over 128, 256, 512, 1024, 2048, 4096 taps; engines `direct` (to 1,024 taps), `hybrid_B` for `B = 32, 64, 128, 256`, `nupc_preset`, and `auto` (to 2,048 taps) |
| Numerics | `hashes=8/8`, `errors=0` |
| Stack criterion | unchanged from run 2: `stack<=512B:3/6`, `RESULT=FAIL` |

Used by `tests/auto_cost_model.rs`, which checks the ESP32-C6 profile of the automatic layer
against these rows.
