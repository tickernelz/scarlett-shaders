#!/usr/bin/env bash
set -euo pipefail
repo=${CENSUS_REPO:?set CENSUS_REPO to a clone of scarlett-shaders used only by this job}
rpf=${RPF_PATH:?set RPF_PATH to shaders.rpf}
ref=${CENSUS_REF:-origin/main}
branch=${CENSUS_BRANCH:-coverage}
read -r -a runner <<< "${CENSUS_RUNNER:-}"
read -r -a extra <<< "${CENSUS_ARGS:-}"
cd "$repo"
git fetch -q origin
target=$(git rev-parse "$ref")
have=0
if git rev-parse -q --verify "origin/$branch" >/dev/null; then
  have=1
  if git show "origin/$branch:history.jsonl" 2>/dev/null | grep -q "\"main\": \"$target\""; then
    echo "census: $target already measured on $branch"
    exit 0
  fi
fi
work=$(mktemp -d)
cleanup() {
  git worktree remove --force "$work/src" 2>/dev/null || true
  git worktree remove --force "$work/out" 2>/dev/null || true
  rm -rf "$work"
}
trap cleanup EXIT
git worktree add -q --detach "$work/src" "$target"
if [ "$have" = 1 ]; then
  git worktree add -q --detach "$work/out" "origin/$branch"
else
  git worktree add -q --detach "$work/out" "$target"
  git -C "$work/out" switch -q --orphan "$branch"
fi
"${runner[@]}" python3 "$work/src/blocker_census.py" "$rpf" --docs "$work/out" \
  --history "$work/out/history.jsonl" --workdir "$work/tmp" "${extra[@]}"
git -C "$work/out" add coverage.json coverage.md history.jsonl
git -C "$work/out" commit -q -m "docs(census): measure ${target:0:12}"
git -C "$work/out" push -q origin "HEAD:refs/heads/$branch"
echo "census: $target pushed to $branch"
