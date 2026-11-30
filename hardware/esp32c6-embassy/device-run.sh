#!/usr/bin/env bash
# SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics) and contributors
# SPDX-License-Identifier: MPL-2.0

# Backs up the whole flash of a connected ESP32-C6, verifies the backup, then flashes and runs
# the rtconv-simd on-device verification firmware (esp-hal + embassy, pure Rust) and saves the
# report. Runs on the machine the board is plugged into (Linux, macOS, or Git Bash on Windows).
#
# Requirements: rustup target riscv32imac-unknown-none-elf, espflash >= 4 (`cargo install
# espflash --locked`). Optional: ESPFLASH_PORT=/dev/ttyACM0 (or COM5) when several ports exist;
# RUN_SECONDS (default 120) bounds the monitor; ESPFLASH_BAUD (default 921600) the transfer.
#
# Safety: aborts before writing anything if the chip is not an ESP32-C6, if Secure Boot or
# Flash Encryption is enabled (an unsigned image would not boot, and an encrypted backup could
# not be restored as plain data), or if the backup cannot be verified against an MD5 computed
# by the chip itself. Backups stay in device-runs/ (git-ignored: they may hold Wi-Fi
# credentials or other NVS data of the previous firmware). Restore with the command printed at
# the end.
set -euo pipefail
cd "$(dirname "$0")"

run_seconds="${RUN_SECONDS:-120}"
# Transfer speed after the flasher stub is loaded (ignored by the native USB-Serial-JTAG port;
# lower it, e.g. ESPFLASH_BAUD=460800, if a USB-UART bridge drops data).
export ESPFLASH_BAUD="${ESPFLASH_BAUD:-921600}"
chip=(--chip esp32c6)
conn=(--non-interactive)
elf=target/riscv32imac-unknown-none-elf/release/rtconv-esp32c6-embassy

die() {
  echo "ERROR: $*" >&2
  exit 1
}

command -v espflash >/dev/null || die "espflash not found: cargo install espflash --locked"
ver="$(espflash --version | awk '{print $2}')"
[[ "${ver%%.*}" -ge 4 ]] || die "espflash $ver found, version 4 or newer required"

out="device-runs/$(date +%Y%m%d-%H%M%S)"
mkdir -p "$out"
echo "== Output directory: $out"

# 1. Identify the board and its security state (read-only).
espflash board-info "${conn[@]}" "${chip[@]}" | tee "$out/board-info.txt"
grep -qi "^Chip type:.*esp32-\?c6" "$out/board-info.txt" || die "connected chip is not an ESP32-C6"
grep -q "Secure Boot: Disabled" "$out/board-info.txt" || die "Secure Boot is not reported disabled"
grep -q "Flash Encryption: Disabled" "$out/board-info.txt" ||
  die "Flash Encryption is not reported disabled"
size_label="$(sed -n 's/^Flash size:[[:space:]]*\([0-9]*\)\([KM]B\).*/\1 \2/p' "$out/board-info.txt")"
read -r size_num size_unit <<<"$size_label"
case "$size_unit" in
  MB) flash_bytes=$((size_num * 1024 * 1024)) ;;
  KB) flash_bytes=$((size_num * 1024)) ;;
  *) die "could not parse the flash size from board-info" ;;
esac
printf -v flash_hex '0x%x' "$flash_bytes"
echo "== Flash size: $size_num $size_unit ($flash_hex bytes)"

# 2. Back up the whole flash and verify it against the chip's own MD5 of the same region.
backup="$out/flash-backup.bin"
espflash read-flash "${conn[@]}" "${chip[@]}" 0x0 "$flash_hex" "$backup"
actual_bytes="$(wc -c <"$backup" | tr -d ' ')"
[[ "$actual_bytes" -eq "$flash_bytes" ]] || die "backup has $actual_bytes bytes, expected $flash_bytes"
device_md5="$(espflash checksum-md5 "${conn[@]}" "${chip[@]}" 0x0 "$flash_hex" |
  grep -o '0x[0-9a-fA-F]\{32\}' | tail -1 | cut -c3- | tr 'A-F' 'a-f')"
if command -v md5sum >/dev/null; then
  local_md5="$(md5sum "$backup" | awk '{print $1}')"
else
  local_md5="$(md5 -q "$backup")"
fi
echo "== MD5 device: $device_md5"
echo "== MD5 backup: $local_md5"
[[ -n "$device_md5" && "$device_md5" == "$local_md5" ]] ||
  die "backup does not match the flash contents; nothing was written"
echo "$local_md5  flash-backup.bin" >"$out/flash-backup.md5"
echo "== Backup verified: $backup"

# 3. Build the firmware.
cargo build --release

# 4. Flash, run and capture the report (stops at the first SUMMARY line or after run_seconds).
log="$out/run.log"
espflash flash "${conn[@]}" "${chip[@]}" --monitor "$elf" >"$log" 2>&1 &
pid=$!
for ((i = 0; i < run_seconds; i++)); do
  grep -q "RTCONV|SUMMARY" "$log" && break
  kill -0 "$pid" 2>/dev/null || break
  sleep 1
done
kill "$pid" 2>/dev/null || true
wait "$pid" 2>/dev/null || true
case "$(uname -s)" in
  MINGW* | MSYS* | CYGWIN*) taskkill //F //IM espflash.exe >/dev/null 2>&1 || true ;;
esac

grep "RTCONV|" "$log" | tee "$out/report.txt" || true
echo
echo "== Restore the previous firmware with:"
echo "   espflash write-bin --chip esp32c6 0x0 $backup"
if grep -q "RTCONV|SUMMARY|.*RESULT=PASS" "$log"; then
  echo "== RESULT: PASS ($out/report.txt)"
else
  echo "== RESULT: FAIL or incomplete, see $log"
  exit 1
fi
