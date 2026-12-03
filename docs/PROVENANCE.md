<!--
SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
SPDX-License-Identifier: MPL-2.0
-->

# Provenance of third-party code

The third-party sources in this repository are two opt-in vendored subsets under `crates/*`:
**pffft v1.3.2** (`crates/rtconv-kernels-native-sys/vendor/pffft/`, compiled only with
`rtconv-kernels-native/native-kernels`) and **espressif/esp-dsp v1.8.2**
(`crates/rtconv-kernels-esp-dsp-sys/vendor/esp-dsp/`, compiled only with `esp-dsp-ansi` or
`esp-dsp-pie`). The `rtconv-simd` crate itself contains no C, no assembly, and no third-party code.
Notices to ship with a binary: [`THIRD-PARTY-NOTICES.md`](../THIRD-PARTY-NOTICES.md).

## Upstream and pin

| | |
| :--- | :--- |
| Project | pffft, "a pretty fast FFT" (FFTPACK-derived, SIMD) |
| Repository | <https://github.com/marton78/pffft> |
| Pin | tag `v1.3.2` = commit `74d3570c5f291814454447888ae6bcc4d986b4e3` (merge of PR #145, branch `release/1.3`, 2026-11-29) |
| Retrieved | 2026-11-30, `git clone`, then `git cat-file blob v1.3.2:<path>` per file: raw blobs, no filter applied |
| Local patches | **none**: every file is byte-identical to the upstream blob (table below, checked by `scripts/verify-vendored.py`) |
| Not a submodule | the files are copied into the repository, so the pin cannot move |

### Why `v1.3.2` and not the current `master`

`master` at the time of the audit was `7b366d025dd34c3344656806bbac6f679870acd2` (2026-11-29). It is
**not** a descendant of `v1.3.2` (that tag lives on `release/1.3`); both contain the allocation-failure fix
(`pffft_new_setup` returns `NULL`, upstream issue #142) and the MSVC alignment fix. `master` additionally:

- grows `pffft_priv_impl.h` from 92 KB to 179 KB (roughly +2,200 / -340 lines): prefetching, cache-blocked "split"
  transforms, fused reordering, exact twiddle-angle reduction, and a tuning table. **No 8-lane `f32`
  (AVX2) path**: every `f32` SIMD header defines `SIMD_SZ 4` (or 1 for the scalar build), the only AVX file
  is `pf_avx_double.h`, and `pf_sse1_float.h` says that 256-bit vectors "would need work";
- adds ~340 lines to `pffft_common.c` that **identify the CPU inside `pffft_new_setup`** (`cpuid`, reading
  `/proc/cpuinfo` and `/sys/devices/system/cpu`, the Windows registry on Arm) to choose tuning thresholds.
  That is setup-time only, but it is file and OS access the native backend does not need, in a library whose
  documentation promises a setup that only allocates;
- adds `pffft_types.h`, `pffft_tuning.h`, `pffft_new_setup_tuned`, `pffft_default_tuning`, `pffft_cpu_describe`.

Neither the throughput gain of `master` nor its extra numerical care (twiddles) is needed to introduce the
backend, and none of it is measured here. Moving the pin is a reviewed change: update the table, run
`scripts/verify-vendored.py`, the differential tests and the benchmarks.

## Vendored files

Columns: path inside `vendor/pffft/` (same as upstream), upstream git blob id, SHA-256, size in bytes,
license text (see below). The table is machine-read by `scripts/verify-vendored.py`.

<!-- vendored-files:begin -->
| File | Git blob id | SHA-256 | Bytes | License text |
| :--- | :--- | :--- | ---: | :--- |
| `include/pffft/pffft.h` | `f9d72579e0f38d89a9d0a17eec1c3129ab78594f` | `0935379f8b7904b1140050b2c6196c1b86dc08b11fc67da8773df965678469fb` | 13307 | `LicenseRef-pffft-FFTPACK-UCAR` |
| `LICENSE.txt` | `1ee09cd56c1767a1ca1f81df90b4e62d9d33bab1` | `6c99fce38c991ff104307ecebe20ff014b5e1f5d9e3426da292da8417c7a78cd` | 1686 | `LicenseRef-pffft-FFTPACK-UCAR` |
| `src/pffft.c` | `52320c6d732e7658a403d01955dfc4de9f63625b` | `342c3d411ed6236db1d787cf3347ee8e8c8315bed3ad2a05a732f3bad667956b` | 5668 | `LicenseRef-pffft-FFTPACK-UCAR` |
| `src/pffft_common.c` | `955889f7ea507006f0e68f4292fbb00e2f10e15f` | `3e89b8c5d345227f5e8f3a35ba04c6713b119687c752834784cdf48823ed0467` | 1808 | none upstream (covered by `LICENSE.txt`) |
| `src/pffft_priv_impl.h` | `d695f80f39bad09097e70df6f87c7cce011c9395` | `8d9ab3fccc169e1c25fa8effe59b4cf383317fcf0c36c49847d9117e0dca331f` | 92021 | `LicenseRef-pffft-FFTPACK-UCAR` |
| `src/simd/pf_altivec_float.h` | `d0e37b08eec947a20d2d71af5e38d29a4b22ce59` | `dc42daac1418a8a265655b6edf74e218a41dfa3fe425d6b300ebb39ba918eb25` | 3929 | `LicenseRef-pffft-FFTPACK-UCAR` |
| `src/simd/pf_float.h` | `a7bab51e233174a58d174f3b1117f7dbf181472a` | `23af7d983f35c7ac9fa8c58f0bb20994f78c827da8d1780fe1afad74d5ff92f9` | 3064 | `LicenseRef-pffft-FFTPACK-UCAR` |
| `src/simd/pf_fma_x86.h` | `fac388d8f94f66ea22d38c7c09d16fc38319b6e9` | `3356625968c71b6ec71dcef8b15e6cca17794f3ccef84671c1c210224ecddcbe` | 3842 | `LicenseRef-pffft-simd-fma-x86` |
| `src/simd/pf_helium_float.h` | `67542945e5959cb678e702554f05d5c99ab130c6` | `b577a8ef42ace740023e45522b40e9995384dbe56964343b5ae4dbf35cc1979f` | 5014 | `LicenseRef-pffft-FFTPACK-UCAR` |
| `src/simd/pf_neon_float.h` | `d1b56ca8307f0cfa9321d178859d185ae762290e` | `85a7c5ffda1e8870556f2e1107041521440c0d499ddbd6e4cecaf9498474284c` | 5909 | `LicenseRef-pffft-FFTPACK-UCAR` |
| `src/simd/pf_rvv_float.h` | `67ee86d3c936d2bb6a366981fcf87477c9ef01e1` | `c1e2282c5331f9c53beaf5db088b45e34dbf27374d0b423c133bf69948e7fa6b` | 5396 | `LicenseRef-pffft-FFTPACK-UCAR` |
| `src/simd/pf_scalar_float.h` | `fb4719c8eea3bf85729f5d99c0959f35f490bcd5` | `70a7480163508ab457909c65a8398d889846cc24df6f5169d617a12106bd237d` | 4754 | `LicenseRef-pffft-FFTPACK-UCAR` |
| `src/simd/pf_sse1_float.h` | `b8bc821465757626868738218f28ff8bac2de1e3` | `19e728e2bcae40d9b8aae748d481306c4f595f49650ec4e3d4bb7589a9bacf4c` | 3376 | `LicenseRef-pffft-FFTPACK-UCAR` |
| `src/simd/pf_wasm_float.h` | `101cfc01b6dc28e4d7f72e5ed8e8697f75c96f9a` | `674b554458a5f4464ac31bac7f72c54abf869d68e1b32025ea15aa547b57236c` | 4069 | `LicenseRef-pffft-FFTPACK-UCAR` |
<!-- vendored-files:end -->

Total: 153,843 bytes, 14 files.

## espressif/esp-dsp v1.8.2 (`rtconv-kernels-esp-dsp-sys`)

| | |
| :--- | :--- |
| Project | ESP-DSP (Espressif Digital Signal Processing library) |
| Repository | <https://github.com/espressif/esp-dsp> |
| Pin | tag `v1.8.2` = commit `a53a0756833c045311ea1d79a2badf495cdfde4c` |
| Retrieved | 2026-12-02, `git clone`, then `git cat-file blob v1.8.2:<path>` per file: raw blobs, no filter applied |
| Local patches | **none**: every file is byte-identical to the upstream blob (table below, checked by `scripts/verify-vendored.py`) |
| License | `Apache-2.0` (`2018-2024 Espressif Systems (Shanghai) PTE LTD`; verbatim text in [`LICENSES/Apache-2.0.txt`](../LICENSES/Apache-2.0.txt)) |

### Vendored `esp-dsp` files

<!-- vendored-esp-dsp-files:begin -->
| File | Git blob id | SHA-256 | Bytes | License text |
| :--- | :--- | :--- | ---: | :--- |
| `LICENSE` | `d645695673349e3947e8e5ae42332d0ac3164cd7` | `cfc7749b96f63bd31c3c42b5c471bf756814053e847c10f3eb003417bc523d30` | 11358 | `Apache-2.0` |
| `modules/common/include/dsp_common.h` | `41270923f123b7be7c57c7949488252b8e4e9975` | `c37997972d8b0cb206dc23bdd2e51d3b68a19b1ec490445d30c5207bc42b303e` | 2321 | `Apache-2.0` |
| `modules/common/include/dsp_err.h` | `4268eaaeefb582e3db8cfd8dea17e8ecfd264aa3` | `a3f4d7382e0214db6b84881181913d5e8f78f874895adda836bb1fd38ee29256` | 752 | `Apache-2.0` |
| `modules/common/include/dsp_err_codes.h` | `b86e2914e0e9c0e5860d5553a23fdf9e88298c7c` | `949c15c39cad0e26ed510c0e45c05e77524f343c98a11eb6d779ef579423e90a` | 1228 | `Apache-2.0` |
| `modules/common/include/dsp_types.h` | `bd03e2c4ce82f769f7cd81d03d17cd9c3bb5aebc` | `8f499d079ed12a68725adf98a4681eee3c23da5a615b3ea7bdf903a54843dac9` | 938 | none upstream (covered by `LICENSE`, `Apache-2.0`) |
| `modules/common/misc/dsps_pwroftwo.cpp` | `540f0281519fbe6ebe86c77902b27d6410c21821` | `dd9a641a850218a47410fd4083032258e688bec03f6a2cfdf99e71fccc092a29` | 890 | `Apache-2.0` |
| `modules/dotprod/float/dsps_dotprod_f32_ansi.c` | `ec260e6e25a83d52117aa24ede579168b88197a4` | `f45f47ddaa5f651dbb76c05d06c2cb77274bc967443453047ba007a59294d7c7` | 875 | `Apache-2.0` |
| `modules/dotprod/float/dsps_dotprod_f32_arp4.S` | `f4ea85206fd2b0d95eea65c47debe9b8d7b1cf42` | `8b570a4dedf1371c495ffe77bc7a56bdded0ff0c6fe961f3400f4cc2855b61fa` | 1926 | `Apache-2.0` |
| `modules/dotprod/include/dsps_dotprod.h` | `6dd9b225574603e59ba6edf7f65519b260a3f645` | `7adef76091b540aaee57d774991a0cb1d5a6d1e8ea8d6d7a7ed20ebb79910b95` | 6023 | `Apache-2.0` |
| `modules/dotprod/include/dsps_dotprod_platform.h` | `cc88728365f5a11b56b3b4e085d2293310d11856` | `17fa1e20b62913329ba44e888f5a54b26c87bef0983c8f57b7e93bfed6abf455` | 906 | none upstream (covered by `LICENSE`, `Apache-2.0`) |
| `modules/fft/float/dsps_fft2r_bitrev_tables_fc32.c` | `527ce4a59c80838d74b5358f6387929b733392a2` | `5aeffab252b3d597e33c51eee072fac51ac1d1e83187c6a4ae1c89f2cedd7386` | 55509 | `Apache-2.0` |
| `modules/fft/float/dsps_fft2r_fc32_ansi.c` | `e91d2ba67a8ba297c7f3798961d6964a5073e1fa` | `10e9d9916c691a8bc61df0d6cf91c9c4d7ee98240e64dbf059991dac340d3d8c` | 10335 | `Apache-2.0` |
| `modules/fft/float/dsps_fft2r_fc32_arp4.S` | `554b0422160a956c406de2f54d604d0f9f8385e2` | `a5ecc890827802c0ffaf30f61c15d952d5b519b9be6bc083f87e4b104fd710a6` | 3118 | `Apache-2.0` |
| `modules/fft/float/dsps_fft4r_bitrev_tables_fc32.c` | `d91d65aed942dfed3f63e40a0643d46c52b61495` | `b46bc5b5d3d0532fb586734bca2e56c58cc3a4d65169fa8085d1891d93406a63` | 38087 | `Apache-2.0` |
| `modules/fft/float/dsps_fft4r_fc32_ansi.c` | `08bc50170825b8e0f7d1547e26f18c84d305005e` | `bebc2d5729de5a64055d7eceb8ab4105d729435366ad9f18798613c7b1a22c50` | 10216 | `Apache-2.0` |
| `modules/fft/float/dsps_fft4r_fc32_arp4.S` | `6accb1b4f78a9fde0d71e0f15b00f91e82632fe8` | `865a80f593de49d4d9a7bfa185762656c024e52635f6c7e79945394a6ec4c2d9` | 6414 | `Apache-2.0` |
| `modules/fft/include/dsps_fft2r.h` | `e2e650de6cbc8518a7bfdb83ff0266e0a0776516` | `c4a1a7111859fb503fa1068bfa8d985d0cbec3710329424c4d52087b2dde6dbe` | 9572 | `Apache-2.0` |
| `modules/fft/include/dsps_fft2r_platform.h` | `2eca03fcf4fa8bdf58d6d3fa3d6428f1e1820b59` | `a3a99a51ed44dd3b0bf3ec00feb17a407998448e9aa9af217c38c4df72d2b32b` | 947 | none upstream (covered by `LICENSE`, `Apache-2.0`) |
| `modules/fft/include/dsps_fft4r.h` | `dbc1e771b953a6c9a4a9e4a18847a33369823e38` | `a04de9542c50811376fad35ff0f801e04c62a8d7b64e787985539cfe91b7e300` | 7462 | `Apache-2.0` |
| `modules/fft/include/dsps_fft4r_platform.h` | `ac9e8f40ca54de860b65c317289788e5add7bb5f` | `1484d6c58aa244d6e3e3f77fb17835c7206aba2eec12f4c6a6c73a8ad401e037` | 1191 | none upstream (covered by `LICENSE`, `Apache-2.0`) |
| `modules/fft/include/dsps_fft_tables.h` | `22d3ee643ae7047af4f2525316e1378018975b9b` | `6aef7ca9d1f674770c9f646b725b752c4bb246c5d5ea8880dbd4821208f37a76` | 2909 | `Apache-2.0` |
<!-- vendored-esp-dsp-files:end -->

Total: 172,977 bytes, 21 files.

### Audit findings for `esp-dsp v1.8.2` (`f32` kernels)

- **ESP32-P4 PIE (`xespv`) is integer-only; `f32` `*_arp4.S` uses `xesploop` (`esp.lp.setup`) + RV32F scheduling:**
  every `f32` `*_arp4.S` file in `v1.8.2` emits `0` `esp.v*` 128-bit vector instructions and accelerates via
  hardware zero-overhead loops (`esp.lp.setup`) plus hand-scheduled RV32F (`flw`/`fmadd.s`/`fnmsub.s`/`fsw`).
- **Stateless assembly entry points on ESP32-P4 (`esp-dsp-pie`):** `dsps_fft2r_fc32_arp4_`, `dsps_fft4r_fc32_arp4_`
  and `dsps_dotprod_f32_arp4` touch zero global state, perform zero allocations, and clobber only RV32 `ilp32f`
  caller-saved registers; ESP-IDF v6.1 FreeRTOS (`portasm.S`) saves/restores both `SOC_CPU_HAS_HWLOOP`
  (including the P4 rev v1.3 errata workaround) and `SOC_CPU_HAS_PIE`.
- **Two upstream hazards mitigated in safe Rust without patching `vendor/esp-dsp/`:**
  1. `dsps_fft4r_fc32_arp4_` requires `N_complex` to be a power of 4 (`16, 64, 256, 1024, 4096`); odd powers of 2
     underflow `a1` into `esp.lp.setup 0, 0`. `EspDspFft` routes `N_real ∈ {128, 512, 2048, 8192}` to Radix-4 and
     `N_real ∈ {64, 256, 1024, 4096, 16384}` to Radix-2.
  2. `dsps_dotprod_f32_arp4.S` (lines 44–57) pre-loads element 0 and executes `len` loop iterations loading the
     next element, over-reading 1 `f32` (+4 B) past the end of `src1` and `src2` (and looping on `len <= 0`).
     `dotprod_f32` handles `len < 4` in Rust and passes `len - 1` to FFI, then adds `a[len - 1] * b[len - 1]`
     in safe Rust so every load stays strictly inside both slices.

### Left out, and why

| Upstream | Reason |
| :--- | :--- |
| `src/fmv.h`, `PF_TARGET_CLONES` | used only by the C++ files (`pf_mixer.cpp`, `pf_cic.cpp`, `pf_carrier.cpp`); the `f32` FFT has no run-time dispatch |
| `include/pffft/pffft_double.h`, `src/pffft_double.c`, `src/simd/pf_*_double.h` | double precision; not used (this is also where the 32-byte AVX alignment lives) |
| `src/fftpack.c`, `src/fftpack.h`, `src/sse2neon.h` | not referenced by the `f32` core |
| `pffastconv.*`, `pf_mixer.*`, `pf_cic.*`, `pf_carrier.*`, `pffft.hpp`, `*.cpp` | fast convolution and DSP helpers, C++ wrappers: the partitioned convolution here uses `pffft_zconvolve_accumulate` |
| tests, benchmarks, examples, CMake files | not needed to build the library |
| submodules `greenffts`, `kissfft`, `ooura`, `pocketfft` | benchmark comparisons; their licenses are not reviewed here |

## Licensing

All vendored code is permissively licensed, with no copyleft: compatible with distributing it next to
MPL-2.0 files. MPL-2.0 is file-level: the vendored files stay under their own terms and are never relicensed;
nothing under `crates/*` other than `vendor/` is third-party. **This is a record of facts, not legal advice**
(same status as `docs/LICENSING.md`); the maintainers decide, and SM-ENG-005 asks for rights-holder review.

- **The text is not the SPDX `BSD-3-Clause` text.** The upstream `LICENSE.txt` is the UCAR/NCAR FFTPACK
  license (with the copyrights of Dario Mambro, Hayati Ayguen and Julien Pommier). It has the same three
  conditions as BSD-3-Clause (keep the notice in source, reproduce it in binary documentation, no endorsement
  by NCAR/UCAR) but different wording, so it has its own identifier,
  `LicenseRef-pffft-FFTPACK-UCAR` ([`LICENSES/`](../LICENSES/LicenseRef-pffft-FFTPACK-UCAR.txt), verbatim).
- `src/simd/pf_fma_x86.h` carries a second text (`LicenseRef-pffft-simd-fma-x86`): BSD-3-Clause wording with
  "PFFFT" in place of the NCAR names in the endorsement clause.
- `src/pffft_common.c` has **no license header upstream**; it is covered by the upstream `LICENSE.txt` (same
  project, same authors) and annotated as such in `REUSE.toml`.
- Per-file copyright holders as written in the files: `LICENSE.txt`: UCAR 2004, Julien Pommier 2013,
  Hayati Ayguen 2019, Dario Mambro 2020; `pffft.h`: Pommier 2013 (+ UCAR quoted); `pffft.c`: Pommier 2013,
  Ayguen 2020 (+ UCAR); `pffft_priv_impl.h`: Pommier 2013, Ayguen 2020, Mambro 2020 (+ UCAR);
  `pf_altivec_float.h`, `pf_float.h`, `pf_neon_float.h`, `pf_sse1_float.h`: Pommier 2013;
  `pf_scalar_float.h`: Pommier 2013, Ayguen 2020; `pf_wasm_float.h`: Pommier 2013, Marton Danoczy 2026;
  `pf_helium_float.h`: Márton Danóczy 2026; `pf_rvv_float.h`: Michael Neuling 2026;
  `pf_fma_x86.h`: Pommier 2013, hayguen@web.de 2024; `pffft_common.c`: none stated.
- Obligations when **distributing a binary** that contains the native backend: reproduce the notices of
  [`THIRD-PARTY-NOTICES.md`](../THIRD-PARTY-NOTICES.md). Distributing only `rtconv-simd` (no `crates/`) carries
  none of them.
- Excluded by the work order and by policy: GPL/LGPL code (FFTW, VOLK) and ML runtimes.

## Audit findings that the safe wrapper relies on

Read from the vendored `v1.3.2` source; each claim is reproducible with the command shown.

| Finding | Evidence | Where it is used |
| :--- | :--- | :--- |
| No file-scope mutable state | `git grep -nE '^\s*(static\|extern)\s+[^()]*(=\|;)\s*$'` over `pffft_priv_impl.h`, `pffft_common.c`, `pffft.c`, excluding `const`/`inline`, prints nothing | `Send`/`Sync` of `Setup` |
| A setup is written only by `pffft_new_setup` | every `s->field = ...` is in that function; transform and convolve functions take `const SETUP_STRUCT *` and contain no cast that drops `const` | same |
| Upstream states the setup is shareable | `pffft.h`: "can be shared by many threads as it contains only read-only data" | same |
| Allocation only in setup | `malloc`/`free` at `pffft_new_setup`/`pffft_destroy_setup`, `Valigned_malloc`; the only other allocation is `VLA_ARRAY_ON_STACK` when `work == NULL` | the wrapper never passes `NULL`, see below |
| `work == NULL` uses the stack | `FUNC_TRANSFORM_INTERNAL`: `stack_allocate = (scratch == 0 ? Ncvec*2 : 1)` | `Setup::transform` takes a mandatory aligned `work`; `RealFft` owns its own |
| `assert(VALIGNED(...))` is real | `FUNC_TRANSFORM_INTERNAL` asserts `finput` and `foutput`; `zreorder` and the spectral products assert theirs; **`scratch` is not asserted** | validation of all buffers in safe Rust; negative tests |
| `f32` alignment is 16 bytes | `VALIGNED`: `& 0xF` for SSE, RVV and the 4-lane scalar fallback; `& 0x3` for NEON, WASM, Helium | `REQUIRED_ALIGN_BYTES = 16` |
| ISA is chosen at compile time | `pf_sse1_float.h` / `pf_fma_x86.h` select on `__x86_64__`/`_M_X64` (FMA only with `__FMA__` or MSVC `/arch:AVX2`); `pf_neon_float.h` selects `NEON` on `__aarch64__` with explicit `vfmaq_f32`/`vfmsq_f32` intrinsics (baseline ARMv8.0-A FMA: 121 `fmla` + 62 `fmls` confirmed by `objdump`); `fmv.h` is C++-only | `build.rs` passes no ISA flag (baseline of the target) and `-mno-fma` on x86 gcc/clang; `build_flags.rs` refuses fast-math/contraction and x86 FMA flags |
| Layout and scale | `pffft.h`: ordered real = `N/2` interleaved complex, DC in `re[0]`, Nyquist in `im[0]`; transforms are not normalized | `Layout`, `Direction::Backward` docs, `1/N` |
| `zconvolve_accumulate` multiplies DC and Nyquist as real values | `FUNC_ZCONVOLVE_ACCUMULATE`: `abr0 + ar0*br0*scaling`, `abi0 + ai0*bi0*scaling` | differential test against the `f64` reference |
| Valid real sizes | `pffft_is_valid_size`: `N = 32 * 2^a * 3^b * 5^c` for the 4-lane code | `Setup::new_real` |

## Build adaptations (outside the vendored files)

`crates/rtconv-kernels-native-sys/build.rs` compiles nothing unless the crate's `pffft` feature is on (it is,
through `rtconv-kernels-native/native-kernels`), so `cargo build/test --workspace` needs no C compiler. When on,
it compiles `pffft.c` and `pffft_common.c` with:
`PFFFT_STATIC_DEFINE` (pffft.h's own switch for a static library; without it MSVC rejects the definitions),
`NDEBUG` unless the profile is debug or feature `c-asserts` is on, `-ffp-contract=off` or `/fp:precise`, no ISA
flag (but `-mno-fma` on x86 gcc and clang), warnings off for third-party code. It then checks the final argument
list (`CFLAGS`, and `CL`/`_CL_` for `cl`, included) with `build_flags.rs` and fails on fast-math flags, on any
contraction (`-ffp-contract` other than `off`, `/fp:contract`, `-ffp-model`) and on flags that turn FMA on
again. Why FMA: with `__FMA__` defined (or `/arch:AVX2` in `cl`) pffft switches to explicit `_mm_fmadd_ps`
intrinsics, which `-ffp-contract=off` does not stop; `cc` also maps `RUSTFLAGS=-C target-feature=+fma` to `-mfma`,
which `-mno-fma` overrides. `-C target-cpu` is not mapped. The rule is unit-tested without a C compiler
(`crates/rtconv-kernels-native-sys/tests/build_flags.rs`). It protects against an accidental configuration only:
response files, flags inside `CC`, `-Xclang`, `CCC_OVERRIDE_OPTIONS` and unlisted flags get through (see
[`NATIVE_KERNELS.md`](NATIVE_KERNELS.md), "Limits of that rule").

## Updating the pin

1. Clone upstream, check out the new tag, read its diff against the pinned one (for `src/` and `include/`).
2. Copy the same 14 paths with `git cat-file blob <tag>:<path>`; add or drop files only with a reason.
3. Regenerate the table above (path, blob id, SHA-256, size), update the pin, license groups and holders.
4. `python3 scripts/verify-vendored.py`, `scripts/regen-bindings.sh --check`, then the native tests and benchmarks.

## Verification record

State: 2026-12-01, branch `feat/native-kernels-pffft` on top of `main` `e679f1d`. The table was run locally on the
tree that fixes the findings of the independent review (F1 to F4, see below); it was first run on `dd88569`. Hosted
CI of the pull request passed (all 16 checks) on `dd88569` (`reuse lint` included, without compiling the native
crates), on `79afff5`, which added the `native` job of `.github/workflows/ci.yml`, and on `13c5cf2`, which fixed F1
to F4. Two independent reviews by a separate AI session ended in CONDITIONAL_PASS (on `dd88569` and on `13c5cf2`);
what they left open is listed in the pull request, and is not a human review.
Behaviour of the backend: [`NATIVE_KERNELS.md`](NATIVE_KERNELS.md).

Environments: **Windows 11**, `x86_64-pc-windows-msvc`, rustc 1.100.1, MSVC `cl` 14.44 (Build Tools 2022);
**WSL2 Ubuntu 24.04**, `x86_64`, gcc 13.3, clang 18.1.3, rustc 1.99.1 (stable), 1.89.0 (MSRV), 1.101.0-nightly
(2026-10-23). Both hosts compile and run pffft's `SSE1` path (4 lanes; `simd_arch()` reports it): the CPU
also has AVX2 and FMA, but the C library is built for the baseline of the target and pffft's `f32` code has no
wider path.

| Check | Result |
| :--- | :--- |
| `python scripts/verify-vendored.py` | 14 files byte-identical to the table |
| `scripts/regen-bindings.sh --check` (bindgen-cli 0.73.2, clang 18.1.3) | `bindings.rs` up to date |
| Default workspace build with **no usable C compiler** (`CC` pointing nowhere), wrapper depending on `rtconv-simd` | 211 tests pass (Windows and Linux); with `--features native-kernels` it fails with `ToolNotFound` (the gate works) |
| `cargo test` in the root, as in the Phase 0 baseline | 189 passed, 0 failed, same as before the change; no native crate built |
| `cargo test --workspace` (Windows MSVC) | 211 passed, 0 failed, no C compiled (202 plus 9 flag-rule tests) |
| `cargo test --workspace --features native-kernels` | Windows MSVC: 240 passed, 0 failed. Linux gcc 13.3: 242 passed, 0 failed (two more: the Unix-only abort test) |
| Wrapper and `-sys` tests, MSVC release profile (`NDEBUG`, C asserts off) | 51 passed (42 wrapper, 9 flag rule) |
| Wrapper tests, Linux gcc 13.3 and clang 18.1.3 | pass, including `raw_misaligned_call_dies_on_the_c_assert` (the child dies of SIGABRT on `VALIGNED`) |
| AddressSanitizer + LeakSanitizer, C and Rust (nightly `-Zsanitizer=address`, C by clang) | 44 tests pass, no report; the C library has 32 `__asan_` references (control build: 0). `no_c_alloc` is skipped there (`NOT_TESTED`: the sanitizer owns the allocator) |
| UBSan in trap mode, clang 18 (`-fsanitize=undefined -fsanitize-trap=undefined`) | 44 tests and `no_c_alloc` pass, no trap; 5,400 `ud1` traps in the library (control: 0) |
| UBSan in trap mode, gcc 13 (`-fsanitize-undefined-trap-on-error`) | 44 tests and `no_c_alloc` pass, no trap; 3,832 `ud2` traps in the library (control: 0) |
| MSRV 1.89.0 | `cargo check --workspace` with `native-kernels` passes; wrapper and `-sys` tests pass with it (53, and `no_c_alloc`); the flag-rule tests alone (9) pass without a C compiler |
| `cargo clippy -D warnings` (Linux): workspace, all targets (benchmark included), with and without `native-kernels`, and the two commands of `ci.yml` unchanged; `cargo doc -D warnings` of the wrapper both ways | clean |
| `cargo fmt --all -- --check` | clean |
| `cargo check --lib --no-default-features` (host) and `cargo build --release --lib` for `thumbv6m-none-eabi`, `riscv32imac-unknown-none-elf`, `riscv32imafc-unknown-none-elf`, `aarch64-unknown-none`, with and without default features | all pass |
| Allocations while processing (`tests/no_c_alloc.rs`, Linux glibc, C `malloc` and Rust) | 0 allocations and 0 frees for every engine x scalar / Rust SIMD / native, filter exchange, reset and raw calls; the counters were first shown to see pffft's own setup |
| Sensitivity (temporary mutations, files restored byte for byte) | inverse left unscaled: contract test and all 5 end-to-end engine tests fail; a C-only `malloc` added to the native forward transform: `no_c_alloc` fails (66 allocations); `supports_staged_fft` not forwarded by `AnyFft`: its test fails |
| End to end (`tests/convolution_e2e.rs`) | 11 scenarios x 4 choices: 132.0 dB SNR or better; native at most 0.2 dB below scalar |
| F1: C flags the review showed to get through (gcc 13.3 and clang 18, FMA instructions counted with `objdump -d`; control: the previous `build.rs`) | previous script: `RUSTFLAGS=-C target-feature=+avx2,+fma` 193 (gcc) and 196 (clang), `CFLAGS="-mfma -ffp-contract=fast"` 261 and 200, `-fassociative-math` accepted. Now `-mfma -ffp-contract=fast`, `-fassociative-math`, `-freciprocal-math`, `-ffast-math`, `-Ofast`, `-mavx512f` fail the build; `RUSTFLAGS=+avx2,+fma`, `CFLAGS=-march=haswell` and `-mavx2` build with 0 FMA instructions; the baseline is unchanged (0 FMA, 0 `ymm`) |
| F1 on `cl` (Windows MSVC) | `_CL_=/fp:fast`, `_CL_=/arch:AVX2`, `CL=/arch:AVX2`, `CFLAGS=/arch:AVX2`, `/fp:contract`, `/fp:fast` fail the build; a harmless `_CL_=/W3` builds |
| F3: directory called `geofast` (standalone copy of the crate) | the previous script refused every build there; the new one builds |
| F2: each of the 5 `check` calls of `Setup::reorder` and `Setup::zconvolve_accumulate` removed in turn (temporary mutation, file restored byte for byte) | 5 of 5 caught by `reorder_and_the_spectral_product_check_every_buffer_on_its_own` (1 by a failed assertion, 4 by the test process dying, not examined further: the debug build keeps pffft's alignment asserts) |
| `hardware/*` crates | each still resolves its manifest (`cargo metadata`) outside the workspace |
| `unsafe` | 0 in `rtconv-simd/src` (`forbid(unsafe_code)` unchanged); 11 sites in the wrapper sources, each with `SAFETY:`; in the benchmark, one raw call to measure the FFI boundary; in tests: the allocator hook of `no_c_alloc.rs`, the deliberate misaligned call of `negative.rs` and the pre-existing `tests/no_alloc_rt.rs` |
| `scripts/agentic_guard.py --base main` (the classifier CI runs, over the added lines of `main...HEAD`) | 0 errors; 10 review flags (`Ok(())` ending the checked calls of `setup.rs` and `fft_backend.rs`, not stubs) |

Measured error of the native transforms against an `f64` reference, next to the two Rust backends
(`cargo test -p rtconv-kernels-native --features native-kernels --test differential -- --nocapture`):

- **x86-64 (`SSE1`)**: native SNR 132.8 dB or better over 110 cases, at worst 3.3 dB below the scalar Rust backend
  and up to 4.6 dB above it.
- **AArch64/NEON (`DEVICE_VERIFIED`, Moto G53 5G)**: native SNR 133.3 dB or better, at worst 3.1 dB below the
  scalar Rust backend (`fwd n=128 impulse_mid`) and up to 3.9 dB above it (`fwd n=256 tone`).

The tests assert 120 dB and 6 dB.

### AArch64 / NEON verification record (2026-12-02)

Device: **Motorola Moto G53 5G (`penang`)**, Snapdragon 480+ (`SM4350-AC` / `holi`, 6× Kryo 460 Silver `0x805`
1.90 GHz + 2× Kryo 460 Gold `0x804` 2.21 GHz), Android 14, kernel `5.4.295-moto`. Cross-compiled on WSL2 Ubuntu
24.04 (`rustc 1.99.1`, `aarch64-linux-gnu-gcc 13.3.0`) as static-PIE `aarch64-unknown-linux-gnu` (`+crt-static`)
for real-device execution under `/data/local/tmp/rtconv-neon/` (removed after runs), and as dynamic glibc
`aarch64-unknown-linux-gnu` for `no_c_alloc` under `qemu-aarch64 -L /usr/aarch64-linux-gnu`. Native ARM64 CI
(`ubuntu-24.04-arm`) added to `.github/workflows/ci.yml` (`native` job matrix).

| Check | Evidence level | Result |
| :--- | :--- | :--- |
| `pffft.c` AArch64 codegen (`-O2 -ffp-contract=off`, `objdump -d`) | `HOST_TESTED` | `VARCH = "NEON"`, 4 lanes, `121 fmla` + `62 fmls` (183 explicit NEON FMA instructions from `pf_neon_float.h`) |
| `rtconv-simd` release tests (`fft_backends_suite`, `time_distributed_fft`, `cross_backend_equivalence`, `fixed_q31_hybrid`, `no_alloc_rt`) | `DEVICE_VERIFIED` | All pass on Moto G53 (`4 + 7 + 1 + 12` tests + `no_alloc_rt` PASS with `simd_active=true`) |
| `rtconv-kernels-native` debug tests (`backend_contract`, `differential`, `convolution_e2e`) | `DEVICE_VERIFIED` | All pass on Moto G53 (`8 + 12 + 5` tests; `simd_arch() == "NEON"`, `simd_lanes() == 4`; `differential` ≥ 133.3 dB; `convolution_e2e` ≥ 132.1 dB, native ≥ 132.7 dB, worst -0.3 dB vs scalar) |
| `rtconv-kernels-native` debug `negative` (`C_ASSERTS_ENABLED=true`) | `DEVICE_VERIFIED` | 11/12 pass on Moto G53, including `raw_misaligned_call_dies_on_the_c_assert` (`SIGABRT` on NEON `& 0x3` `VALIGNED` via +1 byte offset); `library_source_never_passes_a_null_pointer` reads host source tree (passes on host / ARM64 CI) |
| `rtconv-kernels-native` `no_c_alloc` (dynamic glibc `aarch64-unknown-linux-gnu`) | `QEMU_VERIFIED` | `no_c_alloc: PASS` under `qemu-aarch64` (0 allocations and 0 frees across `Scalar`, `RustSimd`, `Native` and raw calls; sensitivity probe saw 2 C allocs/2 frees in `pffft_new_setup`/`destroy`); also runs natively on `ubuntu-24.04-arm` in CI |
| Benchmarks (`native_bench` 5 BIG + 1 LITTLE; `fft_backends_bench --features std` BIG + LITTLE) | `DEVICE_VERIFIED` | Recorded in [`native-kernels-bench-aarch64-moto-g53-2026-12-02.txt`](native-kernels-bench-aarch64-moto-g53-2026-12-02.txt) and summarized in [`NATIVE_KERNELS.md`](NATIVE_KERNELS.md#aarch64--neon-real-silicon-moto-g53-5g-post-pr-55) |

### `espressif/esp-dsp v1.8.2` verification record (2026-12-03)

| Check | Evidence level | Result |
| :--- | :--- | :--- |
| `python3 scripts/verify-vendored.py` | `HOST_TESTED` | 35 files (`14` `pffft` + `21` `esp-dsp`) byte-identical to `docs/PROVENANCE.md` and `LICENSES/` |
| `scripts/regen-esp-dsp-bindings.sh --check` (`bindgen-cli 0.73.2`, `clang 18.1.3`) | `HOST_TESTED` | `crates/rtconv-kernels-esp-dsp-sys/src/bindings.rs` up to date |
| `CC=/nonexistent cargo test -p rtconv-kernels-esp-dsp-sys` & `cargo check -p rtconv-kernels-esp-dsp` | `HOST_TESTED` | 3/3 `build_flags` tests pass with no C compiler; `esp-dsp-pie` cleanly refused on `x86_64` |
| `rtconv-kernels-esp-dsp` (`esp-dsp-ansi`): `differential` (`N64..=N16384`), negative/alignment (4/8/12 B offsets), 5 end-to-end engines, `dotprod_f32` exact heap boundaries | `HOST_TESTED` | 5/5 pass (forward SNR `136.9–143.1 dB`, round-trip `133.8–138.6 dB` against `f64` oracle); wired into CI `native` job |
| UBSan trap mode (`gcc` `-fsanitize-undefined-trap-on-error` & `clang` `-fsanitize-trap=undefined`) | `HOST_TESTED` | 5/5 pass with 0 traps (caught and fixed 8-byte `fc32_t` union alignment via 16-byte aligned tables + `scratch_len_f32 = N + 3`) |
| AddressSanitizer + LeakSanitizer (`nightly` `-Zsanitizer=address` + `clang` `-fsanitize=address`) | `HOST_TESTED` | 5/5 pass with 0 leaks/OOB reads (`47` `__asan_` symbols in `libesp_dsp_rtconv_ansi.a`, proving zero over-read in `dotprod_f32` and `EspDspFft`) |
| MSRV 1.89.0 (`rtconv-kernels-esp-dsp-sys` C-free + `rtconv-kernels-esp-dsp --features esp-dsp-ansi`) | `HOST_TESTED` | 3/3 + 5/5 pass |
| `#![no_std]` (`thumbv6m`, `riscv32imac`, `riscv32imafc`, `aarch64-unknown-none`) + ESP32-C6 Flash guard (`hardware/esp32c6`) | `CROSS_COMPILE_ONLY` | `#![no_std]` clean; ESP32-C6 `.text + .rodata = 81,118 B` (budget `81,196 B`, zero FPU/soft-float) |
| ESP32-P4 rev v1.3 ELF & on-device run (`hardware/esp32p4-idf`, `esp-dsp-pie`, ESP-IDF v6.1, `riscv32-esp-elf-gcc 15.2.0`, MAC `e8:f6:0a:e4:1d:bf`, `359,951 kHz`, ELF SHA-256 `21bc330d...`) | `DEVICE_VERIFIED` | Clean link (`Tag_RISCV_arch` `...xesploop1p0_xespv2p2`); `objdump -d` confirms `esp.lp.setup` + RV32F FMA (`0` `esp.v*`). On-device run (`RTCONV\|SUMMARY\|run=1 errors=0 RESULT=PASS`, [`measurements/2026-12-03-run3-esp-dsp-arp4/`](../hardware/esp32p4-idf/measurements/2026-12-03-run3-esp-dsp-arp4/README.md)): all 8 sizes (`N = 64..=8192`, both R2 and R4 ASM) `spec_rel_ppm = 0`, `spec_snr = 135.2–142.7 dB`, `rt_snr = 134.8–138.6 dB`; `Hybrid(64)` `0 ppm`; `dotprod_f32` `nan_guard=PASS` (`12/12`, `max_diff_e9 = 59`) and **`1.64×–1.82×` faster** than Rust scalar (`6.06` vs `11.03 cycles/MAC` at `len = 1024`); PR #55 `SimdFixedFftBackend` remains `1.07×–1.92×` faster than `EspDspFft` on `f32` FFT |

**Not verified (`NOT_VERIFIED`)**: any target other than `x86_64` (Windows MSVC, Linux) and `aarch64` Linux/NEON
(**RVV 1.0**, ARMv7, Helium, WASM, AltiVec, i686, macOS: the vendored headers support them, this repository has
not built or run them); MSVC AddressSanitizer, Rust-side UBSan, ThreadSanitizer, Miri; the abort test on Windows
(Unix-only: the CRT's `abort` may open a dialog); the allocation proof outside Linux/glibc, and for the
non-uniform tail-spreading and hybrid modes beyond the configurations listed in the test; callback timing inside
a real audio host. Performance: [`NATIVE_KERNELS.md`](NATIVE_KERNELS.md#benchmarks).
