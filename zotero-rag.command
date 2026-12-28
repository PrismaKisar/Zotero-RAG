#!/usr/bin/env bash
# Double-click in Finder, or run from a terminal: GROBID in Docker + native web app.
# Native app => uses MPS/unified memory on Apple Silicon (Docker can't reach the GPU).
#
# Usage: ./zotero-rag.command [run|stop]
#   run    (default) sync the Python env, start GROBID and the app, open the browser
#   stop   stop the app and GROBID
set -euo pipefail
cd "$(dirname "$0")"

# Finder starts with a bare PATH: add where brew, Docker and uv's installer put things
export PATH="$PATH:/opt/homebrew/bin:/usr/local/bin:$HOME/.local/bin"

APP_URL="http://localhost:8501"
APP_PID_FILE=".app.pid"
LOG_DIR="logs"
APP_LOG="$LOG_DIR/app.log"

fail() { echo "✗ $*" >&2; exit 1; }

# The PID file outlives a reboot and PIDs are reused: check the process is ours
app_running() {
  [ -f "$APP_PID_FILE" ] || return 1
  case "$(ps -p "$(cat "$APP_PID_FILE")" -o command= 2>/dev/null)" in
    *zotero_rag.app.server*) return 0 ;;
    *) return 1 ;;
  esac
}

open_page() { uv run python -m webbrowser "$APP_URL" >/dev/null; }

require() { command -v "$1" >/dev/null || fail "$2 is not installed. Get it from $3, then run this again."; }

start_docker() {
  docker info >/dev/null 2>&1 && return
  echo "▶ Starting Docker…"
  open -a Docker 2>/dev/null || fail "Docker is not running. Start it, then run this again."
  for _ in $(seq 1 60); do
    docker info >/dev/null 2>&1 && return
    sleep 2
  done
  fail "Docker did not start. Open it, check it is running, then run this again."
}

cmd="${1:-run}"
case "$cmd" in
  run)
    require uv uv https://docs.astral.sh/uv/getting-started/installation/
    if app_running; then
      echo "App already running on $APP_URL"
      open_page
      exit 0
    fi
    require docker Docker https://www.docker.com/products/docker-desktop/
    start_docker

    echo "▶ Syncing the Python environment (the first time downloads a few GB)…"
    uv sync

    # Not waited for: the page shows when GROBID is ready (slow boot, emulated on ARM)
    echo "▶ Starting GROBID…"
    docker compose up -d grobid

    mkdir -p "$LOG_DIR"
    echo "▶ Launching the app…"
    nohup uv run uvicorn zotero_rag.app.server:app --port 8501 \
      >"$APP_LOG" 2>&1 &
    echo $! > "$APP_PID_FILE"

    for _ in $(seq 1 120); do
      if curl -sf -o /dev/null "$APP_URL"; then
        open_page
        echo "▶ App on $APP_URL (logs: $APP_LOG). Stop with: ./zotero-rag.command stop"
        exit 0
      fi
      app_running || fail "The app stopped while starting: see $APP_LOG"
      sleep 1
    done
    fail "The app is not answering on $APP_URL: see $APP_LOG"
    ;;
  stop)
    if app_running; then
      echo "▶ Stopping the app…"
      kill "$(cat "$APP_PID_FILE")"
    fi
    rm -f "$APP_PID_FILE"
    echo "▶ Stopping GROBID…"
    docker compose stop grobid
    ;;
  *)
    fail "Usage: ./zotero-rag.command [run|stop]"
    ;;
esac
