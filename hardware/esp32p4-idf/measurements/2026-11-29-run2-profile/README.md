<!--
SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics) and contributors
SPDX-License-Identifier: MPL-2.0
-->

# ESP32-P4 run 2: the sweep after the P4 profile (2026-11-29)

Same board, firmware, procedure and toolchains as [run 1](../2026-11-29-run1-sweep/README.md) (chip
rev v1.3, 359,951 kHz measured, `hardware/esp32p4-idf`, ESP-IDF v6.1), rebuilt after
`SelectionProfile::ESP32_P4_F32` was added: the `auto` rows of run 1 ran the previous `Estimate`
profile, these run the measured one. Built and flashed with `hardware/esp32p4-idf/flash-run.sh`.

| Item | Result |
| :--- | :--- |
| Evidence label | `DEVICE_VERIFIED` for the numbers of this chip and build; not a WCET proof |
| Numerics | `RTCONV\|P4\|agree`: hybrid, non-uniform and `AutoConvolver` agree with the direct engine to 0 ppm of the peak; `errors=0 RESULT=PASS` |
| Selection (64-sample callbacks) | `Direct` to 128 taps, hybrid `B = 32` from 192 to 512 taps, `B = 64` from 768 to 2,048, `B = 128` from 3,072 to 8,192; callback 32 and 128 follow the same ladder |
| `auto` against the best measured candidate | mean within 1.016 at all 28 rows; worst call within 1.11 at the 19 rows from 512 taps (the artifact of the wrapper's first call) |

`fw.sha256` is the ELF; `report.txt` the `RTCONV|` lines of the first run; `run.log` the raw console.
