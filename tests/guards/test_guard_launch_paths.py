"""Regression guard: every way to start the app starts what it needs and nothing else."""

import os
import subprocess
import tomllib
from importlib.metadata import EntryPoint
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]


def test_compose_starts_only_the_app_and_grobid_by_default():
    services = yaml.safe_load((ROOT / "docker-compose.yml").read_text())["services"]
    assert {name for name, service in services.items() if not service.get("profiles")} == {"app", "grobid"}


def test_the_installed_command_exists():
    [(name, target)] = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]["scripts"].items()
    assert callable(EntryPoint(name, target, "console_scripts").load())


def test_the_double_click_launcher_runs_that_command(tmp_path):
    uv = tmp_path / "uv"
    uv.write_text('#!/bin/sh\necho "$PWD $*"\n')
    uv.chmod(0o755)
    [name] = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]["scripts"]
    result = subprocess.run([str(ROOT / "glisk.command")], capture_output=True, text=True, check=True, cwd=tmp_path,
                            env={**os.environ, "PATH": f"{tmp_path}:/usr/bin:/bin"})
    assert result.stdout == f"{ROOT} run {name}\n"
