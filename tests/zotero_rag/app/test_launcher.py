"""The `glisk` command, with stand-ins for Java, the GROBID download and the models."""

import contextlib
import hashlib
import os
import signal
import socket
import subprocess
import sys
import tarfile
import threading
import time
import types
import urllib.request

import pytest

from zotero_rag.app import launcher, model_cache, server


@pytest.fixture
def archive(tmp_path, monkeypatch):
    """A tiny GROBID archive served from disk, with the launcher expecting it."""
    source = tmp_path / "source" / launcher.GROBID
    source.mkdir(parents=True)
    (source / "grobid.args").write_text("args")
    path = tmp_path / "grobid.tar.xz"
    with tarfile.open(path, "w:xz") as tar:
        tar.add(source, launcher.GROBID)
    monkeypatch.setattr(launcher, "GROBID_ARCHIVE", path.as_uri())
    monkeypatch.setattr(launcher, "GROBID_SHA256", hashlib.sha256(path.read_bytes()).hexdigest())
    return path


def test_grobid_is_downloaded_once(archive, tmp_path):
    home = launcher.install_grobid(tmp_path / "data")
    assert (home / "grobid.args").read_text() == "args"
    archive.unlink()
    assert launcher.install_grobid(tmp_path / "data") == home


def test_a_damaged_download_is_refused_and_leaves_nothing(archive, tmp_path, monkeypatch):
    monkeypatch.setattr(launcher, "GROBID_SHA256", "0" * 64)
    with pytest.raises(SystemExit, match="damaged"):
        launcher.install_grobid(tmp_path / "data")
    assert not list((tmp_path / "data").iterdir())


def test_a_grobid_already_answering_is_used(tmp_path, monkeypatch):
    monkeypatch.setattr(launcher, "grobid_is_alive", lambda url: True)
    monkeypatch.setattr(launcher, "install_grobid", lambda folder: pytest.fail("not needed"))
    assert launcher.start_grobid(tmp_path) is None


@pytest.mark.skipif(sys.platform != "darwin", reason="the data folder has a space only there")
def test_grobid_is_kept_where_the_path_has_no_space():
    """Its model loader cuts the path at the first space, and takes the whole service down."""
    assert " " in server.data_dir()
    assert " " not in str(launcher.GROBID_FOLDER)


@pytest.fixture
def launch(archive, tmp_path, monkeypatch):
    """run() with a sleeping process as Java; returns that process and the pages opened."""
    java = tmp_path / "java"
    java.write_text("#!/bin/sh\nexec sleep 30\n")
    java.chmod(0o755)
    started, opened = [], []

    def popen(*args, **kwargs):
        started.append(subprocess.Popen(*args, **kwargs))
        return started[-1]

    monkeypatch.setattr(launcher, "subprocess", types.SimpleNamespace(Popen=popen))
    monkeypatch.setattr(launcher.jdk4py, "JAVA", java)
    monkeypatch.setattr(launcher, "GROBID_FOLDER", tmp_path / "cache")
    monkeypatch.setattr(launcher, "grobid_is_alive", lambda url: False)
    monkeypatch.setattr(model_cache, "downloaded", list)
    monkeypatch.setattr(launcher, "open_page_when_ready", lambda: None)
    monkeypatch.setattr(launcher, "app_is_running", lambda: False)
    monkeypatch.setattr(launcher, "newer_release", lambda: None)
    monkeypatch.setattr(launcher.signal, "signal", lambda *args: None)
    monkeypatch.setattr(launcher.os, "_exit", lambda code: None)
    monkeypatch.setattr(launcher.atexit, "_run_exitfuncs", lambda: None)
    monkeypatch.setattr(launcher.webbrowser, "open", opened.append)
    monkeypatch.setitem(server.state, "config", server.Config(output_base_dir=str(tmp_path / "data")))
    return started, opened


@pytest.mark.skipif(sys.platform == "win32", reason="GROBID does not run natively there")
@pytest.mark.parametrize("ending", [None, KeyboardInterrupt, SystemExit])
def test_grobid_stops_with_the_app_however_it_ends(launch, monkeypatch, ending):
    started, _ = launch

    def serve():
        assert started[0].poll() is None
        if ending:
            raise ending

    monkeypatch.setattr(launcher, "serve", serve)
    try:
        launcher.run()
    except SystemExit:
        pass
    assert started[0].poll() is not None


STOPPING_APP = """
import contextlib, io, sys, time
from zotero_rag.app import launcher, server

launcher.PORT = int(sys.argv[1])
launcher.app_is_running = lambda: False
launcher.newer_release = lambda: None
launcher.open_page_when_ready = lambda: None
launcher.start_grobid = lambda logs: None
launcher.model_cache.downloaded = list

@server.app.get("/api/test/{work}")
def work(work: str):
    with contextlib.redirect_stdout(io.StringIO()), server.SAVING if work == "saving" else server.LOCK:
        launcher.tell("working")
        time.sleep(3 if work == "saving" else 60)
        launcher.tell("work done")

server.app.router.routes.insert(0, server.app.router.routes.pop())
launcher.run()
"""


@pytest.mark.skipif(sys.platform == "win32", reason="sends POSIX signals")
@pytest.mark.parametrize("work,signals,finished", [
    ("loading", ["SIGINT"], False), ("loading", ["SIGTERM"], False), ("loading", ["SIGHUP"], False),
    ("saving", ["SIGINT"], True), ("saving", ["SIGINT", "SIGINT"], False)])
def test_stopping_waits_only_for_what_is_being_saved(tmp_path, work, signals, finished):
    with socket.socket() as free:
        free.bind(("127.0.0.1", 0))
        port = free.getsockname()[1]
    app = subprocess.Popen([sys.executable, "-c", STOPPING_APP, str(port)], stdout=subprocess.PIPE, text=True,
                           env={**os.environ, "OUTPUT_DIR": str(tmp_path)})
    deadline = threading.Timer(40, app.kill)  # a line that never comes fails the test instead of blocking it
    deadline.start()
    try:
        def ask():
            with contextlib.suppress(OSError):
                urllib.request.urlopen(f"http://127.0.0.1:{port}/api/test/{work}")

        def wait_for(text):
            while text not in (line := app.stdout.readline()):
                assert line, f"ended before saying {text!r}"

        wait_for("Starting on")
        while app.poll() is None:
            with contextlib.suppress(OSError), socket.create_connection(("127.0.0.1", port)):
                break
            time.sleep(0.05)
        threading.Thread(target=ask, daemon=True).start()
        wait_for("working")
        app.send_signal(getattr(signal, signals[0]))
        for name in signals[1:]:
            wait_for("Finishing what is being saved")
            app.send_signal(getattr(signal, name))
        out, _ = app.communicate(timeout=20)
    finally:
        deadline.cancel()
        app.kill()
    assert app.returncode == 0
    assert ("work done" in out) is finished
    assert len(signals) > 1 or "Stopping" in out


@pytest.mark.skipif(sys.platform == "win32", reason="GROBID does not run natively there")
@pytest.mark.parametrize("role,shown", [("Search", False), ("Ranking", True)])
def test_the_terms_are_shown_until_the_search_model_is_here(launch, monkeypatch, capsys, role, shown):
    monkeypatch.setattr(model_cache, "downloaded", lambda: [{"name": "org/m", "role": role, "size": 1}])
    monkeypatch.setattr(launcher, "serve", lambda: None)
    launcher.run()
    assert ("ai.google.dev/gemma/terms" in capsys.readouterr().out) is shown


@pytest.mark.skipif(sys.platform == "win32", reason="GROBID does not run natively there")
def test_a_grobid_download_cut_short_says_so(launch, monkeypatch):
    def cut(source, target):
        raise ConnectionResetError("connection reset")

    monkeypatch.setattr(launcher.shutil, "copyfileobj", cut)
    with pytest.raises(SystemExit, match="GROBID could not be downloaded: connection reset"):
        launcher.run()
    assert not list(launcher.GROBID_FOLDER.iterdir())


def test_a_second_start_only_opens_the_page(launch, monkeypatch):
    started, opened = launch
    monkeypatch.setattr(launcher, "app_is_running", lambda: True)
    monkeypatch.setattr(launcher, "serve", lambda: pytest.fail("already running"))
    launcher.run()
    assert (started, opened) == ([], [launcher.APP_URL])


@pytest.mark.parametrize("answer,ours", [({"grobid": False}, True), ({"other": 1}, False), ([], False), (3, False)])
def test_another_program_on_the_port_is_not_the_app(monkeypatch, answer, ours):
    monkeypatch.setattr(launcher.requests, "get", lambda *a, **k: types.SimpleNamespace(json=lambda: answer))
    assert launcher.app_is_running() is ours


@pytest.fixture
def github(monkeypatch):
    """This is version 0.9.0; returns a function setting what GitHub answers."""
    monkeypatch.delenv("GLISK_NO_UPDATE_CHECK", raising=False)
    monkeypatch.setattr(launcher, "version", lambda name: "0.9.0")

    def answers(answer):
        monkeypatch.setattr(launcher.requests, "get", lambda *a, **k: types.SimpleNamespace(json=lambda: answer))

    return answers


@pytest.mark.parametrize("answer,newer", [
    ({"tag_name": "v0.10.0"}, "0.10.0"), ({"tag_name": "v0.9.0"}, None), ({"tag_name": "v0.8.5"}, None),
    ({"tag_name": "grobid-0.9.0"}, None), ({"tag_name": None}, None), ({"message": "rate limit"}, None), ([], None)])
def test_only_a_newer_release_is_reported(github, answer, newer):
    github(answer)
    assert launcher.newer_release() == newer


def test_offline_there_is_no_update_and_no_error(github, monkeypatch):
    def offline(*args, **kwargs):
        raise launcher.requests.ConnectionError

    monkeypatch.setattr(launcher.requests, "get", offline)
    assert launcher.newer_release() is None


def test_the_update_check_can_be_turned_off(github, monkeypatch):
    monkeypatch.setenv("GLISK_NO_UPDATE_CHECK", "1")
    monkeypatch.setattr(launcher.requests, "get", lambda *a, **k: pytest.fail("must not ask"))
    assert launcher.newer_release() is None


@pytest.mark.parametrize("clone,command", [(True, "git pull"), (False, "uv tool upgrade glisk")])
@pytest.mark.parametrize("terminal,no_color,green", [(True, "", True), (True, "1", False), (False, "", False)])
def test_the_update_notice(github, monkeypatch, tmp_path, capsys, clone, command, terminal, no_color, green):
    github({"tag_name": "v0.10.0"})
    monkeypatch.setattr(launcher, "__file__", str(tmp_path / "zotero_rag" / "app" / "launcher.py"))
    if clone:
        (tmp_path / ".git").mkdir()
    monkeypatch.setattr(launcher.sys.stdout, "isatty", lambda: terminal, raising=False)
    monkeypatch.setenv("NO_COLOR", no_color)
    launcher.print_update_notice()
    out = capsys.readouterr().out
    assert "Glisk 0.10.0 is available (you have 0.9.0)" in out and f"run: {command}" in out
    assert ("\033[1;32m" in out) is green


@pytest.mark.skipif(sys.platform == "win32", reason="GROBID does not run natively there")
def test_the_update_notice_comes_before_the_app_starts(launch, monkeypatch, capsys):
    monkeypatch.setattr(launcher, "newer_release", lambda: "99.0.0")
    monkeypatch.setattr(launcher, "serve", lambda: None)
    launcher.run()
    out = capsys.readouterr().out
    assert out.index("99.0.0 is available") < out.index("Starting on")


@pytest.fixture
def glisk(monkeypatch):
    """Runs the command with one model on disk, in a terminal, app stopped; returns the removals made."""
    removals = []
    monkeypatch.setattr(launcher, "app_is_running", lambda: False)
    monkeypatch.setattr(launcher, "run", lambda: pytest.fail("the app must not start"))
    monkeypatch.setattr(launcher.sys, "stdin", types.SimpleNamespace(isatty=lambda: True))
    monkeypatch.setattr("builtins.input", lambda prompt: pytest.fail("must not ask"))
    monkeypatch.setattr(model_cache, "downloaded", lambda: [{"name": "org/m", "role": "Search", "size": 2e9}])
    monkeypatch.setattr(model_cache, "remove", lambda: removals.append(1) or 2e9)

    def command(*args):
        monkeypatch.setattr(launcher.sys, "argv", ["glisk", *args])
        launcher.main()
        return removals

    return command


def test_glisk_alone_starts_the_app(glisk, monkeypatch):
    started = []
    monkeypatch.setattr(launcher, "run", lambda: started.append(1))
    glisk()
    assert started


def test_models_only_lists(glisk, capsys):
    assert not glisk("models")
    out = capsys.readouterr().out
    assert "2.0 GB" in out and "org/m" in out and "glisk models remove" in out


@pytest.mark.parametrize("reply,removed", [("y", True), ("", False), ("n", False)])
def test_models_are_removed_only_when_confirmed(glisk, monkeypatch, reply, removed):
    monkeypatch.setattr("builtins.input", lambda prompt: reply)
    assert bool(glisk("models", "remove")) is removed


@pytest.mark.parametrize("args", [("models",), ("models", "remove")])
def test_with_nothing_downloaded_there_is_nothing_to_remove(glisk, monkeypatch, capsys, args):
    monkeypatch.setattr(model_cache, "downloaded", list)
    assert not glisk(*args)
    out = capsys.readouterr().out
    assert "No models" in out and "glisk models remove" not in out


@pytest.mark.parametrize("running,terminal,message", [(True, True, "is running"), (False, False, "in a terminal")])
def test_removal_is_refused_while_running_or_without_a_terminal(glisk, monkeypatch, running, terminal, message):
    monkeypatch.setattr(launcher, "app_is_running", lambda: running)
    monkeypatch.setattr(launcher.sys, "stdin", types.SimpleNamespace(isatty=lambda: terminal))
    monkeypatch.setattr(model_cache, "remove", lambda: pytest.fail("must not remove"))
    with pytest.raises(SystemExit, match=message):
        glisk("models", "remove")
