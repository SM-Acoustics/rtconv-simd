<!--
SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics) and contributors
SPDX-License-Identifier: MPL-2.0
-->

# Run 8: `AutoConvolver` told the callback length, on the board (2026-11-29)

Same firmware and procedure as [run 7](../2026-11-29-run7-auto-hybrid/README.md) (feature `sweep`,
`rustc 1.100.1`, ELF SHA-256 in `fw.sha256`), with one change: the `auto` rows of the sweep now
pass the callback length of the row as the hint (`AutoHints::with_callback_len(L)`), which is what
an application that knows its callback length does.

| Item | Result |
| :--- | :--- |
| Evidence label | `DEVICE_VERIFIED` for the numbers of this board and build; not a WCET proof |
| Numerics | `hashes=8/8`, `errors=0`; stack criterion unchanged (`3/6`, as in run 7) |
| Selection | callback 32: `Direct` to 128 taps, hybrid `B = 32` from 256 up to 2,048 taps; callback 64: as run 7; callback 128: hybrid `B = 128` from 1,024 taps |
| `auto` against the best measured candidate, mean cycles | within 1.00 to 1.04 at 19 of the 20 rows with a measured counterpart; the exception, callback 32 at 256 taps, is 1.00 on the mean (82k) and 1.25 on the worst call (104k against 83k: the first, cold call of the artifact path) |
| `auto` against the best measured candidate, worst call | 17 of 20 rows within 1.10; largest 1.25 (above) |

Compared with run 7, where the sweep passed no hint: at callback 32 the default `B = 64` costs up
to 1.40 times the best candidate's worst call (the tail step of a longer block lands in one
callback); with the hint the choice is the callback-sized block and the ratio is 1.00 from 512 taps.
