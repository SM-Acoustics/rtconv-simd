#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics) and contributors
# SPDX-License-Identifier: MPL-2.0

"""Check that the commits of a pull request carry a Developer Certificate of Origin sign-off.

A commit passes when its message has a line `Signed-off-by: Name <email>` whose email is the
commit author's (case-insensitive). Merge commits and bot authors are exempt, and so are commits
authored before ENFORCED_FROM (the policy starts there; older history is covered by
docs/LICENSING.md). The GitHub noreply address is accepted; the name is not validated.

Python 3 stdlib only. Run: python3 scripts/check_dco.py --base <commit>   (or --self-test)
"""
from __future__ import annotations

import argparse
import re
import subprocess
import sys
from datetime import datetime

# shortcut: a date cutoff can be dodged by back-dating a commit; reviewers see author dates in the
# PR, and a baseline commit can replace the date once the history is settled.
ENFORCED_FROM = "2026-11-30T00:00:00-03:00"
SIGNOFF = re.compile(r"^Signed-off-by:\s+(?P<name>[^<>\n]+?)\s+<(?P<email>[^<>\s]+@[^<>\s]+)>\s*$", re.M | re.I)
SEP_FIELD, SEP_COMMIT = "\x1f", "\x1e"


def exempt(name: str, email: str, authored: str, enforced_from: str) -> str | None:
    """Why a commit needs no sign-off, or None when it does."""
    if name.endswith("[bot]") or email.lower().endswith("[bot]@users.noreply.github.com"):
        return "bot author"
    if datetime.fromisoformat(authored) < datetime.fromisoformat(enforced_from):
        return "authored before the policy"
    return None


def problem(name: str, email: str, authored: str, message: str, enforced_from: str) -> str | None:
    """A message describing what is wrong with this commit, or None when it passes."""
    if exempt(name, email, authored, enforced_from):
        return None
    signers = [m.group("email").lower() for m in SIGNOFF.finditer(message)]
    if not signers:
        return "no Signed-off-by line"
    if email.lower() not in signers:
        return f"no Signed-off-by with the author's email <{email}>"
    return None


def commits(base: str) -> list[tuple[str, str, str, str, str, str]]:
    fmt = SEP_FIELD.join(["%H", "%an", "%ae", "%aI", "%s", "%B"]) + SEP_COMMIT
    out = subprocess.check_output(["git", "log", "--no-merges", f"--format={fmt}", f"{base}..HEAD"], text=True)
    return [tuple(rec.strip("\n").split(SEP_FIELD, 5)) for rec in out.split(SEP_COMMIT) if rec.strip()]


def self_test() -> int:
    ef = "2026-11-30T00:00:00-03:00"
    new, old = "2026-12-01T10:00:00-03:00", "2026-11-29T10:00:00-03:00"
    cases = [
        ("signed", ("A", "a@x.io", new, "msg\n\nSigned-off-by: A <a@x.io>\n"), None),
        ("email case", ("A", "A@X.io", new, "msg\n\nSigned-off-by: A <a@x.IO>\n"), None),
        ("missing", ("A", "a@x.io", new, "msg\n"), "no Signed-off-by line"),
        ("other email", ("A", "a@x.io", new, "msg\n\nSigned-off-by: B <b@x.io>\n"), "no Signed-off-by with"),
        ("co-signed", ("A", "a@x.io", new, "m\n\nSigned-off-by: B <b@x.io>\nSigned-off-by: A <a@x.io>\n"), None),
        ("bot", ("dependabot[bot]", "1+dependabot[bot]@users.noreply.github.com", new, "bump\n"), None),
        ("before policy", ("A", "a@x.io", old, "msg\n"), None),
        ("noreply accepted", ("A", "1+a@users.noreply.github.com", new, "m\n\nSigned-off-by: A <1+a@users.noreply.github.com>\n"), None),
        ("not a trailer", ("A", "a@x.io", new, "Signed-off-by: nobody\n"), "no Signed-off-by line"),
    ]
    bad = 0
    for label, (n, e, d, m), want in cases:
        got = problem(n, e, d, m, ef)
        ok = (got is None) if want is None else (got is not None and got.startswith(want))
        print(f"{'PASS' if ok else 'FAIL'}  {label}: {got}")
        bad += not ok
    print(f"check_dco self-test: {len(cases) - bad} PASS, {bad} FAIL")
    return 1 if bad else 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--base", help="commit or ref the pull request is based on")
    ap.add_argument("--enforced-from", default=ENFORCED_FROM, help="ISO date: older commits are exempt")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        return self_test()
    if not args.base:
        ap.error("--base is required")
    checked, failed = 0, []
    for sha, name, email, authored, subject, message in commits(args.base):
        why = problem(name, email, authored, message, args.enforced_from)
        checked += exempt(name, email, authored, args.enforced_from) is None
        if why:
            failed.append(f"  {sha[:9]} {subject[:60]}: {why}")
    print(f"check_dco: {checked} commit(s) checked, {len(failed)} without a valid sign-off")
    if failed:
        print("\n".join(failed))
        print("Fix: `git commit --amend -s` for the last commit, or `git rebase --signoff <base>` for several.")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
