<!--
SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics) and contributors
SPDX-License-Identifier: MPL-2.0
-->

# History rewrite of 2026-11-30

On 2026-11-30 (UTC) the history of `main` (and of the branches `release/0.1.0` and `ccr-2beab3af-75eisf`) was rewritten
**for one reason only**: 31 commits had been recorded with a placeholder author and committer identity
(`salatiel@local`, made by a local git configuration that was never linked to a GitHub account). That identity was replaced by the
maintainer's GitHub noreply identity. This file maps every old commit hash to its new hash, so records that quote an old hash
(measurement READMEs, `VALIDATION.md`, issue and pull-request texts, `docs/LICENSING.md`) stay traceable.

## What changed and what did not

- **Changed:** the name and e-mail of the author and committer of 31 commits, and therefore the hash of every commit (a hash covers its parents).
- **Not changed:** every file of every commit (the tree of each rewritten commit equals the tree of the original, checked one by one: 104 commits mapped, 0 differences), the other authors (`Claude`, `AdhonisBR`, `dependabot[bot]` and the maintainer's own noreply identity), every date and every commit subject.
- **No tag was involved:** the tags `v0.1.0` and `v0.2.0` existed only in the maintainer's clone and were never pushed.
- **Not a purge:** GitHub keeps the old commits reachable by hash and through the `refs/pull/*` refs of the merged pull requests until it collects them. This rewrite tidies the branches; it does not remove data from GitHub. The old identity is a placeholder, not a secret.
- The maintainer kept a bundle of all pre-rewrite refs outside the repository.

## How it was done

`git filter-repo --mailmap` with the single mapping `<salatiel@local>` to the maintainer's noreply identity, on a fresh mirror clone; a verification script compared the tree of each old commit with its new one, and the dates, subjects and the other identities; the branches were then force-pushed with a lease on the exact old hash of each.

## Old to new

| Date | Old hash | New hash | Identity replaced | Subject |
| :--- | :--- | :--- | :---: | :--- |
| 2026-11-22 | `0e17e20513` | `7a8ad4d66c` |  | Merge pull request #1 from SM-Acoustics/release/0.1.0 |
| 2026-11-22 | `20b912ff76` | `a39ddf63fe` | yes | chore: add canonical GitHub and docs.rs metadata |
| 2026-11-22 | `2d145ad6b3` | `3178ed7a68` | yes | WO-RTCONV-003: prepare rtconv-simd 0.1.0 open-source release candidate |
| 2026-11-22 | `899d4b2714` | `8519d5a92a` | yes | WO-RTCONV-002: add SimdFixedFftBackend, PhastFftBackend, and HybridConvolver tai |
| 2026-11-22 | `b02c101f5d` | `687a76f12b` |  | policy: adopt agentic software assurance without generated artifacts |
| 2026-11-22 | `b706e71d93` | `6b724a4d13` | yes | docs: record public GitHub release and registry authentication gate |
| 2026-11-22 | `c722c4f5d0` | `eb2b62b941` | yes | docs: add WO-RTCONV-003 RELEASE_READINESS gate matrix (G0-G13) |
| 2026-11-22 | `d1387b31da` | `303307c3a7` | yes | WO-RTCONV-003.1: add MSRV 1.89.0 + macOS CI, fix 1.89 GlobalAlloc TLS recursion, |
| 2026-11-22 | `e214f742ef` | `e555671883` |  | Merge pull request #4 from SM-Acoustics/policy/agentic-software-assurance-clean- |
| 2026-11-22 | `fd79330589` | `7d58e5245b` | yes | Baseline WO-001: rtconv_simd v0.1.0 (microfft 0.6.0 + fearless_simd 1.2.0) |
| 2026-11-23 | `08e6bc2636` | `6bc4bfc15e` | yes | feat(fixed-nonuniform): implement RTCONV-004E integrated Q15/BFP NUPC sharing NU |
| 2026-11-23 | `112256b17a` | `f0ce417777` |  | chore(release): version 0.2.0; research-backed roadmap and issues #13-#24 |
| 2026-11-23 | `14047ac481` | `814401a2c7` | yes | feat(fixed-fft): implement RTCONV-004D Q15/BFP FFT (N64/N128/N256) and FDL convo |
| 2026-11-23 | `141711f4e3` | `34ffd383a4` |  | Merge pull request #7 from SM-Acoustics/feat/rtconv-004c-fixed-q15 |
| 2026-11-23 | `1729262a0e` | `2ad22e7b1b` |  | Merge pull request #9 from SM-Acoustics/feat/rtconv-004e-fixed-nupc |
| 2026-11-23 | `47cd080608` | `f2f79f329f` |  | chore(deps): bump actions/checkout from 4 to 7 |
| 2026-11-23 | `6b59c21aa8` | `664d9e9e6e` |  | fix(f32): guard all f32 engines against IEEE 754 subnormal slowdowns |
| 2026-11-23 | `6cba28d492` | `9c14886933` | yes | fix(ci): standalone no_alloc_rt harness with positive control and SHA-pinned MSR |
| 2026-11-23 | `6fd2fc6c07` | `e2215e5b41` |  | Merge pull request #25 from SM-Acoustics/claude/convolver-dsp-review-si55uj |
| 2026-11-23 | `8d3eef39e3` | `279079e8ef` | yes | docs: refresh README, roadmap, and technical guides for 0.2.0 engines |
| 2026-11-23 | `96a75d39df` | `1f661c8e44` |  | Merge pull request #5 from SM-Acoustics/fix/rtconv-004a-ci-harness |
| 2026-11-23 | `aae40879ae` | `6a762fdd19` |  | docs,ci: adversarial review report, honest claims, ESP32-P4/C6 CI coverage |
| 2026-11-23 | `ae524a6bd6` | `8b9f19bd0c` | yes | chore(esp32c6): remove build target artifacts from git tracking |
| 2026-11-23 | `aea6ccd8d6` | `562be693fb` |  | Merge pull request #6 from SM-Acoustics/feat/rtconv-004b-nonuniform |
| 2026-11-23 | `b8cdb5db30` | `e5faca8b6d` |  | feat(artifact,auto): no_std FIR artifact decoder and zero-config AutoConvolver |
| 2026-11-23 | `bdb358940b` | `0adb314f08` |  | Merge pull request #12 from SM-Acoustics/claude/convolver-dsp-review-si55uj |
| 2026-11-23 | `c0b7dd78b1` | `49af43a3c9` | yes | test(esp32c6): add RTCONV-004F bare-metal RV32IMAC harness and WO-RTCONV-004 fin |
| 2026-11-23 | `c9725aa35b` | `f1966a8326` |  | Merge pull request #11 from SM-Acoustics/docs/refresh-readme-and-roadmap |
| 2026-11-23 | `ce4e3549f9` | `f3cdb7eda4` | yes | feat(fixed-q15): implement RTCONV-004C Q1.15 direct FIR convolver and tests |
| 2026-11-23 | `cec6f51ac9` | `93c8af33e3` |  | fix(fixed,nonuniform): true BFP Q15 FFT, single-rounding fixed NUPC, honest budg |
| 2026-11-23 | `dd982a2a43` | `913f03a9c9` |  | Merge pull request #2 from SM-Acoustics/dependabot/github_actions/actions/checko |
| 2026-11-23 | `e58dcf0458` | `b961ead2a1` |  | fix(clippy): use as_chunks for constant-size chunking (clippy 1.100) |
| 2026-11-23 | `e7168a7572` | `b6f5ac1230` | yes | feat(nonuniform): implement RTCONV-004B NUPC engine, sample-time scheduler, and  |
| 2026-11-23 | `e85d080138` | `898e5ffe93` |  | Merge pull request #10 from SM-Acoustics/test/rtconv-004f-esp32c6 |
| 2026-11-23 | `f1404d4f9c` | `002065ec12` |  | Merge pull request #8 from SM-Acoustics/feat/rtconv-004d-fixed-fft |
| 2026-11-23 | `fa0c0d85d3` | `d9032a84d6` |  | Atualizar o VALIDATION.md |
| 2026-11-24 | `2a643eef39` | `e3f21f0abd` |  | Merge pull request #26 from SM-Acoustics/claude/issue-14-large-ffts |
| 2026-11-24 | `77dff8b751` | `f3f88549b7` |  | Merge pull request #28 from SM-Acoustics/claude/issue-16-time-distributed-fft |
| 2026-11-24 | `8386b40a19` | `ead84701ce` |  | Merge pull request #27 from SM-Acoustics/claude/issue-15-nupc-optimizer |
| 2026-11-24 | `8faf32482a` | `4c300f1129` |  | feat(nonuniform): implement Wefers/Garcia NUPC cost-model optimizer and AutoConv |
| 2026-11-24 | `ba21a57d29` | `88fc456fbd` |  | feat(nonuniform): implement time-distributed FFT/IFFT, clearance deferral, and 2 |
| 2026-11-24 | `f5af98db6e` | `06babafed9` |  | feat(fft): support N512-N16384 in f32 backends and up to N2048 in fft_q15 (#14) |
| 2026-11-25 | `49ff3817dd` | `0e2e3172fc` | yes | chore(license): transition rtconv-simd 0.2.0+ to GPL-3.0-or-later |
| 2026-11-26 | `16cb127b32` | `9ba0f8e953` |  | Merge pull request #33 from SM-Acoustics/chore/license-gpl3-or-later |
| 2026-11-26 | `caa0581b9b` | `f6f5415fc5` |  | Revise release status and planned work in README |
| 2026-11-26 | `dbd1943ad7` | `87656107fe` | yes | Merge origin/main into chore/license-gpl3-or-later and update for post-v0.2.0 |
| 2026-11-26 | `ee50ebb2c1` | `8a863e7d61` |  | Remove historical note from README |
| 2026-11-28 | `0dd980e096` | `32f424c9a9` | yes | docs(auto): device evidence for the approx-q31-direct dispatch and its stack cos |
| 2026-11-28 | `11a79dd77e` | `99b61179c6` |  | Merge pull request #34 from SM-Acoustics/ccr-2beab3af-75eisf |
| 2026-11-28 | `236345e817` | `87fd0f5191` |  | perf(fixed-q31): Type I folding with one i32 x i32 product per pair on RV32 |
| 2026-11-28 | `29aa4106ab` | `5058f2c530` | yes | docs(fixed-q31): approximate engine contract, device evidence and changelog |
| 2026-11-28 | `32155b76db` | `0095ca7de8` | yes | docs(esp32c6): device run 2 analysis, evidence and status update |
| 2026-11-28 | `3ff23a0839` | `9e938ae3c7` |  | fix(no-fpu): integer-only auto path, no f32 engines/dec2flt/soft-float on FPU-le |
| 2026-11-28 | `48cdf76e50` | `79148b568a` | yes | test(esp32c6): measure the CPU clock, time in cycles, profile per stage; fix sta |
| 2026-11-28 | `53e7c10eb0` | `56a2ec669f` |  | feat(auto)!: Q1.31 is the FPU-less default; native-q15 becomes the compact profi |
| 2026-11-28 | `542fed332f` | `3af5cc7461` |  | fix(auto): as_chunks for stereo i32 frames (clippy 1.100) and test interleaved = |
| 2026-11-28 | `6904740bb7` | `2eb7867250` | yes | perf(fixed-q31): do not fold FIR Type I by default on riscv32; add prepare_folde |
| 2026-11-28 | `7a21a1eba4` | `72e513d125` |  | docs(esp32c6): audit of device run 1 and handoff for the local agent |
| 2026-11-28 | `7df44e40aa` | `1e7e1221e7` | yes | test(esp32c6): device scenario and profile for the approximate Q1.31 engine |
| 2026-11-28 | `895c80268d` | `d34798d5c4` | yes | test(esp32c6): check the AutoConvolver approximate dispatch on the device; CI bu |
| 2026-11-28 | `8edd4b06e9` | `332671c5ba` | yes | feat(auto): feature approx-q31-direct makes AutoConvolver select the approximate |
| 2026-11-28 | `929dd48b16` | `6881090899` | yes | style(fixed-q31): satisfy clippy 1.100 in the approximate engine and its tests |
| 2026-11-28 | `954de3e0ea` | `5c0e534ee6` |  | test(esp32c6): esp-hal + embassy on-device verification firmware with verified f |
| 2026-11-28 | `96f5bc6b89` | `d33c89c599` | yes | feat(fixed-q31): opt-in approximate direct FIR engine for Type I filters (mulh-o |
| 2026-11-28 | `b38ab5e15c` | `ca7ad318b9` |  | Merge pull request #35 from SM-Acoustics/feat/esp32c6-cycle-profile |
| 2026-11-28 | `e68d6a2d8b` | `6982cd8405` |  | feat(fixed): 32-bit-mantissa BFP real FFT core with Q1.31 twiddles for the Q1.15 |
| 2026-11-28 | `fa654bffa7` | `af8430d132` |  | feat(fixed-q31): Q1.31 engine family, native-q31 auto domain and ESP32-C6 mcycle |
| 2026-11-29 | `01e2649157` | `0348a248cd` |  | feat(hardware): sweep callback lengths 32, 64 and 128 on the ESP32-C6 |
| 2026-11-29 | `0338f84b0b` | `84439ae103` |  | style(auto): satisfy clippy (collapsible conditions, feature-gated test import) |
| 2026-11-29 | `0386259a3a` | `d962edda30` |  | Merge pull request #44 from SM-Acoustics/chore/crates-io-readiness |
| 2026-11-29 | `0876a8c83c` | `c16ad3bf84` |  | Merge pull request #40 from SM-Acoustics/feat/auto-calibration |
| 2026-11-29 | `0969157ec1` | `ff3eaa90a3` |  | feat(uniform): glitch-free filter exchange by frequency-domain crossfade, first  |
| 2026-11-29 | `12f55c2db7` | `1628b53331` |  | chore(release): number the first crates.io release 0.1.0 and correct the version |
| 2026-11-29 | `154d34d06a` | `035c511a92` |  | data(hardware): ESP32-C6 run 8, AutoConvolver with the callback length as a hint |
| 2026-11-29 | `27d57f4c29` | `e9612503f7` |  | Merge pull request #42 from SM-Acoustics/chore/license-mpl-2.0 |
| 2026-11-29 | `31b9c76644` | `e587d1eb7d` |  | feat(auto): measured ESP32-P4 profile (DeviceVerified), tests and documentation  |
| 2026-11-29 | `3465708c95` | `ba73512a7e` |  | chore(package): keep tests that read repository files out of the crates.io packa |
| 2026-11-29 | `371aeceb38` | `9a94decc26` |  | feat(hardware): ESP32-C6 engine x taps cycle sweep (feature `sweep`) |
| 2026-11-29 | `45039b0e3c` | `99b0c334c5` | yes | refactor: organize the crate by layer and by algorithm x numeric domain; partiti |
| 2026-11-29 | `49fc1bfcc2` | `5d759c3acc` |  | Merge pull request #39 from SM-Acoustics/chore/fearless-simd-1.3-q31-hybrid |
| 2026-11-29 | `4b4dccf772` | `7a49e4e2c2` | yes | fix(dsp): import ConvError in backend.rs only where it is used |
| 2026-11-29 | `4e2194abe8` | `08e0442e49` |  | chore(dco): require a Developer Certificate of Origin sign-off on every commit |
| 2026-11-29 | `527fabbc53` | `a9b58dd644` | yes | docs: state the crate scope and the layering; rewrite ARCHITECTURE; CI checks th |
| 2026-11-29 | `563d43d7af` | `f97c291a34` |  | docs(licensing): record the contributor's written confirmation |
| 2026-11-29 | `5e863b7b04` | `6f5b368581` |  | feat(mimo): MimoConvolver, frequency-domain MIMO with shared transforms (#18) |
| 2026-11-29 | `678a9a6983` | `92e23d74e6` |  | data(hardware): ESP32-C6 run 5, engine x taps cycle sweep (#24, #30) |
| 2026-11-29 | `6d664b3677` | `ca3a7ae15f` |  | docs(hardware): record the third-party components of the ESP32-P4 build |
| 2026-11-29 | `72c4b47f47` | `98eca2f9e2` |  | feat(hybrid): Q1.31 hybrid convolver; document and test the default numeric doma |
| 2026-11-29 | `792d581629` | `1b07339af6` |  | chore(deps): fearless_simd 1.2.0 -> 1.3.0 |
| 2026-11-29 | `80b2fc4155` | `97a2e863cd` |  | feat(auto): measured engine-level selection, worst-callback objective, AutoHints |
| 2026-11-29 | `96be889451` | `a0529d1790` |  | data(hardware): ESP32-C6 run 6, sweep at callbacks of 32, 64 and 128 samples (#2 |
| 2026-11-29 | `9bb735752c` | `6f0d1a3e9d` | yes | test(auto): state the approx-q31-direct expectations of two existing tests exact |
| 2026-11-29 | `b4f711cebb` | `3bb6eece30` |  | feat(hardware): ESP32-P4 calibration firmware (Rust std on ESP-IDF) and its firs |
| 2026-11-29 | `be2596a09a` | `6d642cf514` |  | fix(auto): selection in integer arithmetic; share one partition-preparation copy |
| 2026-11-29 | `c2ea1fe12c` | `c4ab7e1718` |  | docs(benchmarks): number the AutoConvolver selection section 10; the P4 profile  |
| 2026-11-29 | `c67bbb7d89` | `6353870ca0` |  | Merge pull request #43 from SM-Acoustics/feat/filter-exchange |
| 2026-11-29 | `ce4785c662` | `bc2309e8e3` |  | feat(bench): auto-selection calibration bench and the host measurements (#30, #2 |
| 2026-11-29 | `d038833473` | `cbdbc516b1` |  | Merge pull request #36 from SM-Acoustics/feat/q31-approx-direct |
| 2026-11-29 | `d3ced02a93` | `9911d46fab` |  | Merge pull request #37 from SM-Acoustics/feat/auto-approx-q31-direct |
| 2026-11-29 | `d6d2b2d960` | `fb5396f3c7` |  | Merge pull request #38 from SM-Acoustics/refactor/crate-layout |
| 2026-11-29 | `dcdadae1a1` | `0cb5b26a33` |  | Merge pull request #46 from SM-Acoustics/chore/version-0.1.0 |
| 2026-11-29 | `df37c082fe` | `fda34d958f` |  | Merge pull request #41 from SM-Acoustics/feat/mimo-convolver |
| 2026-11-29 | `e5543e765f` | `7af1244466` |  | chore(license): MPL-2.0, SPDX headers on every file, REUSE compliance |
| 2026-11-29 | `e8b9970aae` | `777e3fc498` |  | Merge pull request #45 from SM-Acoustics/chore/dco |
