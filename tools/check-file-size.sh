#!/usr/bin/env bash
set -uo pipefail
cd "$(dirname "$0")/.."
root=$PWD
target=1000
hard=2000
allow=.filesize-allow
paths=()
while [ $# -gt 0 ]; do
  case "$1" in
    --allow) allow=$2; shift 2 ;;
    --target) target=$2; shift 2 ;;
    --hard) hard=$2; shift 2 ;;
    *) paths+=("$1"); shift ;;
  esac
done
if [ ${#paths[@]} -eq 0 ]; then
  mapfile -t paths < <(git ls-files)
fi
allowed=()
if [ -n "$allow" ] && [ -f "$allow" ]; then
  while IFS= read -r entry; do
    case "$entry" in ''|'#'*) continue ;; esac
    case "$entry" in /*) allowed+=("$entry") ;; *) allowed+=("$root/$entry") ;; esac
  done < "$allow"
fi
is_allowed() {
  local real=$1 a
  for a in "${allowed[@]:-}"; do
    [ -n "$a" ] || continue
    if [ "${a%/}" != "$a" ]; then
      case "$real" in "${a%/}"/*) return 0 ;; esac
    elif [ "$a" = "$real" ]; then
      return 0
    fi
  done
  return 1
}
fail=0
status=0
for f in "${paths[@]}"; do
  [ -f "$f" ] || continue
  case "$f" in */.git/*|.git/*) continue ;; esac
  grep -Iq . "$f" 2>/dev/null || continue
  n=$(wc -l < "$f")
  real=$(realpath "$f")
  if [ "$n" -gt "$hard" ] && ! is_allowed "$real"; then
    echo "FAIL $n lines (> $hard, not in allow list): $f"
    fail=1
  elif [ "$n" -gt "$target" ]; then
    if is_allowed "$real"; then
      echo "ALLOW $n lines (> $target): $f"
    else
      echo "WARN $n lines (> $target target, hard $hard): $f"
    fi
  fi
done
if [ "$fail" -eq 1 ]; then status=1; fi
exit "$status"
