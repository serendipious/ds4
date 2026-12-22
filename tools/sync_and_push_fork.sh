#!/usr/bin/env bash
set -euo pipefail

BRANCH="$(git rev-parse --abbrev-ref HEAD)"
echo "[sync] Fetching upstream origin/main..."
git fetch origin main:refs/remotes/origin/main

NEW_COMMITS="$(git log --oneline "${BRANCH}..origin/main" || true)"
if [[ -n "$NEW_COMMITS" ]]; then
    echo "[sync] New upstream commits found on origin/main:"
    echo "$NEW_COMMITS"
    echo "[sync] Reverse-merging origin/main into ${BRANCH}..."
    git merge --no-edit origin/main
else
    echo "[sync] Up to date with origin/main."
fi

echo "[sync] Pushing ${BRANCH} to fork..."
git push -u fork "${BRANCH}"
echo "[sync] Done."
