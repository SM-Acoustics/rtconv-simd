<!--
SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
SPDX-License-Identifier: MPL-2.0
-->

# Third-party notices

`rtconv-simd` (the crate published from the repository root) contains no third-party code. The
optional native backends (`crates/rtconv-kernels-native-sys` for `pffft`, and
`crates/rtconv-kernels-esp-dsp-sys` for `espressif/esp-dsp`) compile the following components when
their opt-in features are enabled. **A binary that includes either component must reproduce its
notices in its documentation.**

## pffft v1.3.2

- Source: <https://github.com/marton78/pffft>, tag `v1.3.2`, commit `74d3570c5f291814454447888ae6bcc4d986b4e3`.
- Files and exact bytes: [`docs/PROVENANCE.md`](docs/PROVENANCE.md). No local patches.
- Copyright: Dario Mambro (2020), Hayati Ayguen (2019, 2020), Julien Pommier (2013), the University
  Corporation for Atmospheric Research (2004, FFTPACK), Márton Danóczy (2026), Michael Neuling (2026),
  hayguen@web.de (2024). Per-file holders are listed in `docs/PROVENANCE.md`.
- Based on FFTPACK version 4 by Dr Paul Swarztrauber (NCAR, 1985); the FFTPACK version 5 license applies to it.

### License text of `LICENSE.txt` and of every vendored file except the next one (`LicenseRef-pffft-FFTPACK-UCAR`)

```text
Copyright (c) 2020  Dario Mambro ( dario.mambro@gmail.com )
Copyright (c) 2019  Hayati Ayguen ( h_ayguen@web.de )
Copyright (c) 2013  Julien Pommier ( pommier@modartt.com )

Copyright (c) 2004 the University Corporation for Atmospheric
Research ("UCAR"). All rights reserved. Developed by NCAR's
Computational and Information Systems Laboratory, UCAR,
www.cisl.ucar.edu.

Redistribution and use of the Software in source and binary forms,
with or without modification, is permitted provided that the
following conditions are met:

- Neither the names of NCAR's Computational and Information Systems
Laboratory, the University Corporation for Atmospheric Research,
nor the names of its sponsors or contributors may be used to
endorse or promote products derived from this Software without
specific prior written permission.  

- Redistributions of source code must retain the above copyright
notices, this list of conditions, and the disclaimer below.

- Redistributions in binary form must reproduce the above copyright
notice, this list of conditions, and the disclaimer below in the
documentation and/or other materials provided with the
distribution.

THIS SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND,
EXPRESS OR IMPLIED, INCLUDING, BUT NOT LIMITED TO THE WARRANTIES OF
MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND
NONINFRINGEMENT. IN NO EVENT SHALL THE CONTRIBUTORS OR COPYRIGHT
HOLDERS BE LIABLE FOR ANY CLAIM, INDIRECT, INCIDENTAL, SPECIAL,
EXEMPLARY, OR CONSEQUENTIAL DAMAGES OR OTHER LIABILITY, WHETHER IN AN
ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN
CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS WITH THE
SOFTWARE.
```

### License text of `src/simd/pf_fma_x86.h` (`LicenseRef-pffft-simd-fma-x86`)

```text
Copyright (c) 2024  hayguen@web.de
   Copyright (c) 2013  Julien Pommier ( pommier@modartt.com )

   Redistribution and use of the Software in source and binary forms,
   with or without modification, is permitted provided that the
   following conditions are met:

   - Neither the names of PFFFT, nor the names of its
   sponsors or contributors may be used to endorse or promote products
   derived from this Software without specific prior written permission.

   - Redistributions of source code must retain the above copyright
   notices, this list of conditions, and the disclaimer below.

   - Redistributions in binary form must reproduce the above copyright
   notice, this list of conditions, and the disclaimer below in the
   documentation and/or other materials provided with the distribution.

   THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS
   "AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT
   LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR
   A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT
   HOLDER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT,
   INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING,
   BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS
   OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED
   AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
   OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF
   THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH
   DAMAGE.
```

`src/pffft_common.c` has no header upstream and is covered by the first text.

---

## espressif/esp-dsp v1.8.2

- Source: <https://github.com/espressif/esp-dsp>, tag `v1.8.2`, commit `a53a0756833c045311ea1d79a2badf495cdfde4c`.
- Files and exact bytes: [`docs/PROVENANCE.md`](docs/PROVENANCE.md). No local patches.
- Copyright: `2018-2024 Espressif Systems (Shanghai) PTE LTD`.
- License: `Apache-2.0` (verbatim text in [`LICENSES/Apache-2.0.txt`](LICENSES/Apache-2.0.txt) and `crates/rtconv-kernels-esp-dsp-sys/vendor/esp-dsp/LICENSE`).
- `modules/common/include/dsp_types.h`, `modules/dotprod/include/dsps_dotprod_platform.h`,
  `modules/fft/include/dsps_fft2r_platform.h`, and `modules/fft/include/dsps_fft4r_platform.h`
  carry no license header upstream and are covered by the upstream `LICENSE` (`Apache-2.0`).
