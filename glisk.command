#!/usr/bin/env bash
# Double-click in Finder to run this checkout; close the window or press Ctrl+C to stop.
cd "$(dirname "$0")" || exit
# Finder starts with a bare PATH: add where brew and uv's installer put things
export PATH="$PATH:/opt/homebrew/bin:/usr/local/bin:$HOME/.local/bin"
command -v uv >/dev/null || { echo "uv is not installed: https://docs.astral.sh/uv/getting-started/installation/" >&2; exit 1; }
exec uv run glisk "$@"
