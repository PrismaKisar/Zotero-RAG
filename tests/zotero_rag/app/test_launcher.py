"""The `glisk` command, with stand-ins for Java, the GROBID download and Hugging Face."""

import hashlib
import subprocess
import sys
import tarfile
import types

import pytest
from huggingface_hub.errors import GatedRepoError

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
    monkeypatch.setattr(launcher, "ensure_model_access", lambda: None)
    monkeypatch.setattr(launcher, "open_page_when_ready", lambda: None)
    monkeypatch.setattr(launcher, "app_is_running", lambda: False)
    monkeypatch.setattr(launcher.signal, "signal", lambda *args: None)
    monkeypatch.setattr(launcher.webbrowser, "open", opened.append)
    monkeypatch.setitem(server.state, "config", server.Config(output_base_dir=str(tmp_path / "data")))
    return started, opened


@pytest.mark.skipif(sys.platform == "win32", reason="GROBID does not run natively there")
@pytest.mark.parametrize("ending", [None, KeyboardInterrupt, SystemExit])
def test_grobid_stops_with_the_app_however_it_ends(launch, monkeypatch, ending):
    started, _ = launch

    def serve(*args, **kwargs):
        assert started[0].poll() is None
        if ending:
            raise ending

    monkeypatch.setattr(launcher.uvicorn, "run", serve)
    try:
        launcher.run()
    except SystemExit:
        pass
    assert started[0].poll() is not None


def test_a_second_start_only_opens_the_page(launch, monkeypatch):
    started, opened = launch
    monkeypatch.setattr(launcher, "app_is_running", lambda: True)
    monkeypatch.setattr(launcher.uvicorn, "run", lambda *args, **kwargs: pytest.fail("already running"))
    launcher.run()
    assert (started, opened) == ([], [launcher.APP_URL])


@pytest.mark.parametrize("answer,ours", [({"grobid": False}, True), ({"other": 1}, False), ([], False), (3, False)])
def test_another_program_on_the_port_is_not_the_app(monkeypatch, answer, ours):
    monkeypatch.setattr(launcher.requests, "get", lambda *a, **k: types.SimpleNamespace(json=lambda: answer))
    assert launcher.app_is_running() is ours


def test_the_licence_is_asked_for_until_the_model_is_reachable(monkeypatch, capsys):
    attempts = []

    def auth_check(name):
        attempts.append(name)
        if len(attempts) < 3:
            raise GatedRepoError("gated", response=types.SimpleNamespace(headers={}, request=None))

    logins = iter([ValueError("bad token"), None])

    def login():
        if error := next(logins):
            raise error

    monkeypatch.setattr(launcher, "try_to_load_from_cache", lambda *args: None)
    monkeypatch.setattr(launcher, "auth_check", auth_check)
    monkeypatch.setattr(launcher, "login", login)
    monkeypatch.setattr(launcher.sys, "stdin", types.SimpleNamespace(isatty=lambda: True))
    launcher.ensure_model_access()
    assert len(attempts) == 3
    assert "bad token" in capsys.readouterr().out


def test_a_model_already_here_needs_no_network(monkeypatch):
    monkeypatch.setattr(launcher, "try_to_load_from_cache", lambda *args: "/cache/config.json")
    monkeypatch.setattr(launcher, "auth_check", lambda name: pytest.fail("offline"))
    launcher.ensure_model_access()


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
