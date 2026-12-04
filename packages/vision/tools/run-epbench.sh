#!/usr/bin/env bash
set -euo pipefail

apk=${1:-"$HOME/Downloads/epbench-arm64.apk"}
[ -f "$apk" ] || { echo "APK not found: $apk" >&2; exit 1; }

adb wait-for-device
adb install -r "$apk"
adb shell am force-stop com.epbench
adb logcat -c
adb shell am start -n com.epbench/.MainActivity >/dev/null

echo "waiting for DONE (up to 15 minutes)..."
for _ in $(seq 1 450); do
  if adb shell cat /sdcard/Android/data/com.epbench/files/epbench.txt 2>/dev/null | grep -q DONE; then
    break
  fi
  sleep 2
done

echo "---- report ----"
adb shell cat /sdcard/Android/data/com.epbench/files/epbench.txt
