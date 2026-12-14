#!/bin/bash
# Run worker.jl over seeds START through END. On a crash, record the seed and restart.
# Usage: drive.sh START END OUT [BACKEND]
here="$(cd "$(dirname "$0")" && pwd)"
s=$1; e=$2; out=$3; backend=${4:-cfg}
while [ "$s" -le "$e" ]; do
  julia +${JULIA_CHANNEL:-1.12} --project="$here/.." "$here/worker.jl" "$s" $((e - s + 1)) "$out" "$backend" >> "$out.log" 2>&1
  rc=$?
  cur=$(cat "$out.cur"); rm -f "$out.cur"
  [ $rc -eq 0 ] && break
  printf '%s\t-\t-\t-\tcrash\texit %s\n' "$cur" "$rc" >> "$out"
  s=$((cur + 1))
done
