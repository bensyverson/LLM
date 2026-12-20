#!/bin/sh
# Build LLM on Linux and run its tests, using Apple's `container` (no Docker needed).
#
# Usage: scripts/test-linux.sh [arguments for `swift test`]
#   SWIFT_IMAGE=swift:6.3   the image to use
#
# For the live tests, set LLM_LIVE_TESTS=1 and export the keys, as on macOS. They are passed in by name.
#
# Install it once with `brew install container`, then `container system start`.
# Sources are copied to .build/linux-check (git-ignored), where the Linux build is kept
# too, so this can run beside a macOS build and later runs are quick.
set -eu

root=$(cd "$(dirname "$0")/.." && pwd)
work="$root/.build/linux-check"
mkdir -p "$work"
rsync -a --delete --exclude .build --exclude .git --exclude .claude --exclude .env --exclude Package.resolved "$root/" "$work/"

container system status >/dev/null 2>&1 || container system start --enable-kernel-install
live=""
if [ "${LLM_LIVE_TESTS:-}" = 1 ]; then
    live="--env LLM_LIVE_TESTS --env OPENAI_API_KEY --env ANTHROPIC_API_KEY --env OPENROUTER_API_KEY --env MISTRAL_API_KEY"
fi

# $live is unquoted on purpose: it holds several arguments.
container run --rm --cpus 8 --memory 12g $live \
    --volume "$work:/work" --workdir /work \
    "${SWIFT_IMAGE:-swift:6.3}" swift test "$@"
