#!/bin/sh
# Build and test Operator against this working tree of LLM.
#
# Usage: scripts/check-operator.sh [path-to-an-Operator-checkout]
#
# With no argument, a clone is kept in .build/operator-check (git-ignored) and
# refreshed from GitHub on each run. A checkout you pass in is copied there
# instead, so it is never modified. Nothing in this repository changes.
set -eu

root=$(cd "$(dirname "$0")/.." && pwd)
work="$root/.build/operator-check"
clone="$work/Operator"
mkdir -p "$work"

if [ $# -gt 0 ]; then
    # An empty argument would copy the whole disk.
    [ -d "${1:+$1/}" ] || { echo "Not a folder: '$1'" >&2; exit 1; }
    mkdir -p "$clone"
    rsync -a --delete --exclude .build --exclude .git --exclude Packages "$1/" "$clone/"
else
    if [ -d "$clone/.git" ]; then
        git -C "$clone" fetch --quiet --depth 1 origin main
        git -C "$clone" reset --quiet --hard FETCH_HEAD
        # Files left by a checkout that was copied here earlier.
        git -C "$clone" clean --quiet -ffd --exclude=/.build --exclude=/Packages
    else
        rm -rf "$clone"
        git clone --quiet --depth 1 https://github.com/bensyverson/Operator "$clone"
    fi
fi

cd "$clone"
# Point the LLM dependency at this working tree instead of GitHub's main.
if [ ! -e Packages/LLM ]; then
    swift package edit LLM --path "$root"
fi
echo "Testing Operator against $root"
swift test --quiet
