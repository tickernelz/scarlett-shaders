#!/usr/bin/env bash
set -uo pipefail
root=${1:-.}
if ! git -C "$root" rev-parse --git-dir >/dev/null 2>&1; then
  echo "not a git work tree: $root" >&2
  exit 2
fi
hits=$(git -C "$root" grep -inE 'zha[-_]?[0-9]{3,}' || true)
if [ -n "$hits" ]; then
  printf '%s\n' "$hits"
  exit 1
fi
exit 0
