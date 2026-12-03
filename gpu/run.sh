#!/bin/bash
set -euo pipefail
RPF="${1:?usage: run.sh <shaders.rpf> <workdir>}"
WD="${2:?usage: run.sh <shaders.rpf> <workdir>}"
HERE="$(cd "$(dirname "$0")" && pwd)"
KIT="$(cd "$HERE/../.." && pwd)"
DLLS="$KIT/graphics/build"
PREFIX="${PARITY_PREFIX:-$WD/pfx}"
control() {
  set +e
  "$@" 2>&1 | tail -6
  local rc=${PIPESTATUS[0]}
  set -e
  echo "control rc=${rc}: $*"
}
mkdir -p "$WD/so" "$WD/logs" "$WD/run"
python3 "$HERE/parity_run.py" prepare "$RPF" --dir "$WD/d" --count "${COUNT:-260}" --stage VS --path-prefix "Z:"
python3 "$HERE/parity_run.py" prepare "$RPF" --dir "$WD/ps" --count "${PSCOUNT:-11200}" --stage PS --path-prefix "Z:"
python3 "$HERE/parity_run.py" probe --dir "$WD/pr" --path-prefix "Z:"
python3 "$HERE/parity_run.py" probe-math --dir "$WD/pm" --path-prefix "Z:"
cat "$WD/d/jobs.txt" "$WD/ps/jobs.txt" "$WD/pr/jobs.txt" > "$WD/jobs.txt"
cp "$HERE/parity_gpu.exe" "$DLLS/d3d12.dll" "$DLLS/d3d12core.dll" "$WD/run/"
cp "$DLLS/run"/libvkd3d-*.dll "$WD/run/" 2>/dev/null || true
if [ ! -d "$PREFIX" ]; then
  WINEPREFIX="$PREFIX" WINEDEBUG=-all wineboot -u >/dev/null 2>&1
fi
cd "$WD/run"
WINEPREFIX="$PREFIX" WINEDEBUG=-all WINEDLLPATH="$WD/run" \
  timeout 120 wine ./parity_gpu.exe --jobs "Z:$WD/jobs.txt" --indices "Z:$WD/d/indices.bin" \
  --mem "Z:$WD/d/mem.bin" --out-dir "Z:$WD/so" > "$WD/logs/gpu.log" 2>&1 || true
grep -E '^(pgpu|.*warn:vkd3d-proton:vkd3d_validate)' "$WD/logs/gpu.log" | tail -20 || true
for d in d ps pr; do mkdir -p "$WD/$d/so"; cp "$WD/so"/*.bin "$WD/$d/so/" 2>/dev/null || true; done
python3 "$HERE/parity_run.py" probe-math-compare --dir "$WD/pm" > "$WD/logs/pm-compare.json"
WINEPREFIX="$PREFIX" WINEDEBUG=-all WINEDLLPATH="$WD/run" \
  timeout 120 wine ./parity_gpu.exe --jobs "Z:$WD/pm/jobs.txt" --indices "Z:$WD/pm/indices.bin" \
  --mem "Z:$WD/d/mem.bin" --out-dir "Z:$WD/pm/so" > "$WD/logs/gpu-math.log" 2>&1 || true
grep -E '^pgpu' "$WD/logs/gpu-math.log" | tail -5 || true
python3 "$HERE/parity_run.py" probe-math-compare --dir "$WD/pm" > "$WD/logs/pm-compare.json"
cp "$WD/pm/ulp_table.json" "$HERE/ulp_table.json"
export ULP_TABLE="$HERE/ulp_table.json"
GATE_RC=0
gate() {
  set +e
  "$@"
  local rc=$?
  set -e
  echo "gate rc=${rc}: $*"
  if [ "$rc" -gt "$GATE_RC" ]; then GATE_RC=$rc; fi
}
gate python3 "$HERE/parity_run.py" compare "$RPF" --dir "$WD/d"
gate python3 "$HERE/parity_run.py" compare "$RPF" --dir "$WD/ps"
control python3 "$HERE/parity_run.py" compare "$RPF" --dir "$WD/d" --mem-offset 4
control python3 "$HERE/parity_run.py" compare "$RPF" --dir "$WD/ps" --mem-offset 4
python3 "$HERE/parity_run.py" probe-compare --dir "$WD/pr" | grep -E '"variant"|emulation_matches_flush|raw_matches_preserve'
control python3 "$HERE/parity_run.py" compare "$RPF" --dir "$WD/ps" --nudge 1 --force-budget 1
control python3 "$HERE/parity_run.py" compare "$RPF" --dir "$WD/ps" --nudge 2 --force-budget 1
control python3 "$HERE/parity_run.py" compare "$RPF" --dir "$WD/d" --nudge 1
exit "$GATE_RC"
