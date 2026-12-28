"""Regression guard: the two ways to start the app start what it needs and nothing else.

`docker compose up` must not pull the benchmarks' services, and the launcher,
run here on stand-ins for uv, Docker and curl, must not touch processes that are
not its own.
"""

import os
import shutil
import subprocess
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
LAUNCHER = "zotero-rag.command"

STUB = """#!/bin/bash
echo "$(basename "$0") $*" >> "$CALLS"
case "$*" in *zotero_rag.app.server*) sleep 20 ;; esac
"""


@pytest.fixture
def launch(tmp_path):
    """Run a copy of the launcher; returns its result and the commands it called."""
    shutil.copy(ROOT / LAUNCHER, tmp_path)
    stubs, calls = tmp_path / "bin", tmp_path / "calls"
    stubs.mkdir()
    for name in ("uv", "docker", "curl"):
        (stubs / name).write_text(STUB)
        (stubs / name).chmod(0o755)

    def run(*args):
        calls.write_text("")
        result = subprocess.run([str(tmp_path / LAUNCHER), *args], capture_output=True, text=True,
                                timeout=15, stdin=subprocess.DEVNULL,
                                env={**os.environ, "PATH": f"{stubs}:/usr/bin:/bin", "CALLS": str(calls)})
        return result, calls.read_text()

    yield run
    run("stop")


def test_compose_starts_only_the_app_and_grobid_by_default():
    services = yaml.safe_load((ROOT / "docker-compose.yml").read_text())["services"]
    assert {name for name, service in services.items() if not service.get("profiles")} == {"app", "grobid"}


def test_launcher_starts_grobid_and_the_app_then_opens_the_page(launch):
    result, calls = launch()
    assert result.returncode == 0, result.stderr
    assert "docker compose up -d grobid\n" in calls
    assert "uv run uvicorn zotero_rag.app.server:app --port 8501" in calls
    assert "uv run python -m webbrowser http://localhost:8501" in calls


def test_a_second_launch_only_opens_the_page(launch):
    launch()
    result, calls = launch()
    assert "already running" in result.stdout
    assert calls == "uv run python -m webbrowser http://localhost:8501\n"


def test_stop_ends_the_app_and_only_grobid(launch, tmp_path):
    launch()
    pid = (tmp_path / ".app.pid").read_text().strip()
    _, calls = launch("stop")
    assert calls == "docker compose stop grobid\n"
    assert not (tmp_path / ".app.pid").exists()
    assert "zotero_rag" not in subprocess.run(["ps", "-p", pid, "-o", "command="],
                                              capture_output=True, text=True).stdout


def test_a_stale_pid_now_used_by_another_process_is_not_killed(launch, tmp_path):
    other = subprocess.Popen(["sleep", "20"])
    try:
        (tmp_path / ".app.pid").write_text(str(other.pid))
        launch("stop")
        assert other.poll() is None
    finally:
        other.kill()
        other.wait()
