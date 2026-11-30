// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics) and contributors
// SPDX-License-Identifier: MPL-2.0

//! Source-level guard for the panic-freedom claim of `docs/REALTIME_CONTRACT.md`: library code
//! outside the unit-test modules contains no `unwrap()`, `expect(`, `panic!`, `unreachable!`,
//! `todo!` or `unimplemented!`. The assertion macros are not covered here: what remains in the
//! library is `debug_assert!` (compiled out of release builds), compile-time `const` assertions,
//! and `assert!` inside `const fn` evaluated on the built-in cost-model presets (a compile error,
//! not a run-time panic). Indexing and slicing are covered by the typed length checks at every
//! entry point and by `tests/absurd_use_cases.rs`, not by this scan.

use std::fs;
use std::path::{Path, PathBuf};

fn rust_files(dir: &Path, out: &mut Vec<PathBuf>) {
    for entry in fs::read_dir(dir).unwrap() {
        let path = entry.unwrap().path();
        if path.is_dir() {
            rust_files(&path, out);
        } else if path.extension().is_some_and(|e| e == "rs") {
            out.push(path);
        }
    }
}

#[test]
fn library_code_has_no_panicking_shortcuts() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
    let mut files = Vec::new();
    rust_files(&root, &mut files);
    assert!(files.len() > 40, "found {} source files", files.len());
    let forbidden = [
        ".unwrap()",
        ".expect(",
        "panic!",
        "unreachable!",
        "todo!",
        "unimplemented!",
    ];
    let mut offences = Vec::new();
    for file in &files {
        let text = fs::read_to_string(file).unwrap();
        for (n, line) in text.lines().enumerate() {
            let t = line.trim_start();
            // Everything from the first `#[cfg(test)]` (or `#[cfg(all(test, ...))]`) on is a
            // unit-test module.
            if t.starts_with("#[cfg(") && t.contains("test") && !t.contains("not(test)") {
                break;
            }
            if t.starts_with("//") {
                continue;
            }
            if let Some(f) = forbidden.iter().find(|f| line.contains(**f)) {
                offences.push(format!("{}:{}: `{f}`: {t}", file.display(), n + 1));
            }
        }
    }
    assert!(
        offences.is_empty(),
        "panicking shortcuts in library code:\n{}",
        offences.join("\n")
    );
}
