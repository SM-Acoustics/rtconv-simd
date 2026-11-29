#!/usr/bin/env bash
# SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics) and contributors
# SPDX-License-Identifier: MPL-2.0

# WSL helper for the ESP32-P4 calibration firmware: builds it, makes the application image with
# espflash, writes it at 0x10000 (the factory app partition of the default layout: nvs 0x9000,
# phy_init 0xf000, factory 0x10000) with the Windows espflash (the board's COM port lives on
# Windows) and captures the console until the first RTCONV|SUMMARY line.
#
# It does NOT back up the flash. Do that first (the whole 32 MiB, at 921600 baud, then compare the
# file's MD5 with `espflash checksum-md5`), and restore with `espflash write-bin 0x0 <backup>`.
#
# Needs: the ESP-IDF v6.1 environment (`source ~/.espressif/tools/activate_idf_v6.1.sh`, then
# `export PATH="$IDF_PATH/tools:$PATH"` because the EIM install puts a shim of idf.py in PATH and
# esp-idf-sys compares it with $IDF_PATH), the `nightly-2026-09-10` toolchain with rust-src, and
# `ldproxy`.
# Usage: flash-run.sh <output-dir>   (ESPFLASH_PORT=COM3, RUN_SECONDS=120 by default)
set -euo pipefail
out="$(realpath -m "${1:?usage: flash-run.sh <output-dir>}")"
secs="${RUN_SECONDS:-120}"
port="${ESPFLASH_PORT:-COM3}"
here="$(cd "$(dirname "$0")" && pwd)"
espflash="${ESPFLASH:-espflash.exe}"
win_dir="${WIN_TMP:?set WIN_TMP to a WSL path of a Windows temp directory}"
win_path="${WIN_TMP_WINDOWS:?set WIN_TMP_WINDOWS to the same directory as a Windows path}"

mkdir -p "$out"
(cd "$here" && cargo build --release)
elf="$here/target/riscv32imafc-esp-espidf/release/rtconv-esp32p4-idf"
cp "$elf" "$win_dir/fw-p4.elf"
sha256sum "$win_dir/fw-p4.elf" | tee "$out/fw.sha256"
# The image header carries the chip revisions the build supports (0.0 to 1.99 with
# CONFIG_ESP32P4_SELECTS_REV_LESS_V3): no patching is needed.
"$espflash" save-image --chip esp32p4 --flash-size 32mb "$win_path\\fw-p4.elf" "$win_path\\app-p4.bin" >/dev/null
"$espflash" write-bin --port "$port" -B 921600 0x10000 "$win_path\\app-p4.bin"
taskkill.exe /F /IM espflash.exe >/dev/null 2>&1 || true
("$espflash" monitor --non-interactive --chip esp32p4 --port "$port" >"$out/run.log" 2>&1 &)
for ((i = 0; i < secs; i++)); do
  tr -d '\r' <"$out/run.log" | grep -q 'RTCONV|SUMMARY' && break
  sleep 1
done
taskkill.exe /F /IM espflash.exe >/dev/null 2>&1 || true
tr -d '\r' <"$out/run.log" | grep 'RTCONV|' | awk '/RTCONV\|BEGIN/{c++} c==1{print} /RTCONV\|SUMMARY/ && c==1{exit}' >"$out/report.txt" || true
cat "$out/report.txt"
grep -q 'RTCONV|SUMMARY' "$out/report.txt" || { echo "== no SUMMARY line, see $out/run.log"; exit 1; }
