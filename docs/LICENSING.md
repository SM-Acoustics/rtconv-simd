<!--
SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics) and contributors
SPDX-License-Identifier: MPL-2.0
-->

# Licensing history and rights-holder record

This page records what the repository's license was and is, who wrote what according to git, the
notices that must travel with older code, and what has not been confirmed. It is a record of facts
and of the basis for a decision, **not legal advice**; the maintainers decide, and the open items at
the end need their confirmation (SM-ENG-005 asks for rights-holder review of license changes).

## Current license

`MPL-2.0` (Mozilla Public License 2.0, [`LICENSE`](../LICENSE), [`LICENSES/MPL-2.0.txt`](../LICENSES/MPL-2.0.txt)).
Every tracked file has an SPDX header or an entry in [`REUSE.toml`](../REUSE.toml); `reuse lint` checks it.
The MPL is a file-level copyleft: a file under it stays under it when distributed, modified or not,
and modified files must be published; files of other authors that only use the crate are not
affected. Distribution, not use, triggers the obligations (running a modified file as an internal
tool or behind a network service does not). The files carry no "Incompatible With Secondary
Licenses" notice, so MPL-covered code may be combined into a larger work under the GPL or AGPL (MPL-2.0 §3.3).

## History

| Period | Reference | License | Evidence |
| :--- | :--- | :--- | :--- |
| 2026-11-22 to 2026-11-24 | the commits whose `Cargo.toml` declared `0.1.0` (the merge of PR #1, 2026-11-22) and `0.2.0` (2026-11-24); local tags in the maintainer's clone only, never pushed | `MIT OR Apache-2.0`, "Copyright (c) 2026 rtconv_simd Contributors" | `Cargo.toml` at those commits; `LICENSE-MIT` and `LICENSE-APACHE` before the commit "chore(license): transition rtconv-simd 0.2.0+ to GPL-3.0-or-later" (2026-11-25) |
| 2026-11-25 to 2026-11-29 | `main` only | `GPL-3.0-or-later` | the commit "chore(license): transition rtconv-simd 0.2.0+ to GPL-3.0-or-later"; **no tag and no crates.io release** was made under it (the crate was never published) |
| from the merge of PR #42 | `main` | `MPL-2.0` | `LICENSE`, `Cargo.toml` |

**Public record.** The repository has been public since 2026-11-22 (no forks or stars at the time of writing). No tag, GitHub release or crates.io package was ever published: the tags `v0.1.0` and `v0.2.0` existed only in the maintainer's clone.

**Version numbers and history.** The crate was never published, so the numbers `0.1.0` and `0.2.0` of the git history were pre-publication milestones. The first crates.io release will be `0.1.0`, under `MPL-2.0`. On 2026-11-30 the history of `main` was rewritten for one reason only: the placeholder author identity of 31 commits was replaced by the maintainer's GitHub noreply identity. Every tree is identical (checked commit by commit), the other authors and all dates are untouched, and no tag was involved. `docs/HISTORY-REWRITE.md` maps every old commit hash to its new one, so provenance records that quote an old hash stay traceable.

Anyone who cloned the public repository while it was `MIT OR Apache-2.0` keeps that grant for what they received; this change does not and cannot withdraw it, and anyone who took a snapshot of `main` while it was GPL has that snapshot under the GPL.

## Who wrote what (from git, as of the merge of PR #41, before the header commit)

| Author as recorded | Commits on `main` | Surviving lines (`git blame`, tracked `.rs`, `.md`, `.toml`, `.yml`, `.py`, `.sh`) | Active between |
| :--- | ---: | ---: | :--- |
| `Salatiel` (one person, recorded under two e-mail identities) | 71 | 17,445 | 2026-11-22 to 2026-11-29 |
| `Claude` (AI-assisted commits made in the maintainer's Claude Code sessions) | 14 | 11,555 | 2026-11-23 and 2026-11-28 |
| `AdhonisBR` | 6 | 9,437 | 2026-11-24 only |
| `SalatielBM22` | 1 | 157 | 2026-11-22 |
| `dependabot[bot]` | 1 | 7 | 2026-11-23 |

Recent commits made with Claude carry a `Co-Authored-By` trailer. The identity and role of each
author, and who holds the copyright in each author's work, are **not recorded in the repository**;
the table says who made the commits, not who owns the result.

## Basis for the change

1. **Code written up to 2026-11-24 (including all of `AdhonisBR`'s commits)** was offered under
   `MIT OR Apache-2.0`. Both licenses allow the code to be combined into a work under other terms,
   provided the notices below are kept. They are kept.
2. **Code written from 2026-11-25** was committed by `Salatiel` and `Claude` only, in the
   maintainer's own sessions; the maintainer relicenses their own contributions. No third-party
   human contribution exists after the GPL transition.
3. The older notices must travel with substantial portions of the older code. The `MIT` license
   text and the `Apache-2.0` notice of the first two releases follow.

### Preserved notice: MIT License (the pre-publication milestones 0.1.0 and 0.2.0)

```text
MIT License

Copyright (c) 2026 rtconv_simd Contributors

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

### Preserved notice: Apache License 2.0 (the pre-publication milestones 0.1.0 and 0.2.0)

```text
Apache License, Version 2.0

Copyright (c) 2026 rtconv_simd Contributors

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
```

(The Apache file in the first two releases was this notice, not the full license text; the full
text is at the URL above.)

## Rights holders, as declared by the maintainer

- The maintainer, **Salatiel Mangabeira Barbosa** (GitHub `SalatielBM22`), who leads SM Acoustics, holds
  the copyright in his own work. SM Acoustics is a trade and organization name, not a registered
  legal entity (no CNPJ/corporate entity yet), so copyright notices name the individual rights holder:
  `Salatiel Mangabeira Barbosa (SM Acoustics)` (existing files from the initial SPDX rollout retain
  `and contributors` to reflect historical commits up to 2026-11-24; new files carry
  `Salatiel Mangabeira Barbosa (SM Acoustics)` under [`CLA.md`](../CLA.md)).
- A contributor (GitHub `AdhonisBR`) committed on 2026-11-24, while the repository was
  `MIT OR Apache-2.0`. That permissive grant covers those commits (allowing reuse and combination
  into works under other licenses, including `MPL-2.0`, `AGPL-3.0-or-later`, or commercial terms,
  provided the notices above are preserved); the confirmation below makes `MPL-2.0` explicit.

### Contributor confirmation (posted by the contributor on the pull request of this change)

> I confirm that the commits I authored in `SM-Acoustics/rtconv-simd` (`git log --author=AdhonisBR`,
> all dated 2026-11-24) were contributed under the repository's license at that time,
> `MIT OR Apache-2.0`, that I had the right to contribute them, and that I agree they may be
> distributed as part of the project under `MPL-2.0` as well.

Status: **confirmed** on 2026-11-30, by a comment from the `AdhonisBR` account itself with exactly this text: <https://github.com/SM-Acoustics/rtconv-simd/pull/42#issuecomment-7265199083>.

## Contributor License and Assignment Agreement (CLA)

- **Replaced DCO with [`CLA.md`](../CLA.md).** The earlier DCO-only policy (`DCO`, `scripts/check_dco.py`)
  was removed before any post-MPL external contributions were merged. External contributions are now
  governed by [`CLA.md`](../CLA.md) (`CONTRIBUTING.md` section 7), which combines a gratuitous copyright
  assignment with a fallback broad, irrevocable license grant to **Salatiel Mangabeira Barbosa (SM Acoustics)**.
- This preserves the Rights Holder's freedom to relicense the codebase or incorporate it into larger
  products under any license (including `AGPL-3.0-or-later`, dual-licensing, or proprietary/commercial terms),
  while granting contributors a license back to use their own contributions.

## Not settled

- **Copyright in AI-assisted work.** About a quarter to a third of the surviving lines were
  committed by `Claude` under the maintainer's direction, and other contributions were made with AI
  assistance too. The tool provider's terms assign the output to the user only to the extent the
  provider has any rights ("if any"); whether and in whom copyright subsists in such output is
  unsettled and depends on the jurisdiction and on the human contribution. The `MPL-2.0` grant
  covers whatever rights exist; enforcing it against copiers of purely generated parts is
  uncertain. Take advice before relying on copyright in those files.
- **No indemnity.** The provider gives no indemnity for the outputs under the terms the maintainer
  uses; the algorithms come from the publications cited in the documentation and no third-party
  code was knowingly copied, but that cannot be guaranteed for generated code.
- **Independent legal review** (SM-ENG-005) has not been done. It is advisable before the first
  crates.io release, at least for the points above and for reviewing [`CLA.md`](../CLA.md) under
  applicable Brazilian copyright law (Lei nº 9.610/1998) and international licensing practice.
