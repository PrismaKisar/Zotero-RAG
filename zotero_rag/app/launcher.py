"""The `glisk` command: GROBID and the web app together, without Docker.

    glisk                  start both and open the page; Ctrl+C stops both
    glisk models           list the downloaded models and their size
    glisk models remove    delete them, after asking

GROBID is a Java service. Java comes from the jdk4py package; GROBID itself has no
official download to run, so it is built once and attached to a release of this
repository, the same version and models as the Docker image. A GROBID already
answering at GROBID_URL, in Docker for instance, is used as it is.
"""

import argparse
import hashlib
import shutil
import signal
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
import urllib.request
import webbrowser
from pathlib import Path

import jdk4py
import platformdirs
import requests
import uvicorn
from huggingface_hub import auth_check, login, try_to_load_from_cache
from huggingface_hub.errors import GatedRepoError, HfHubHTTPError

from zotero_rag.app import model_cache, server
from zotero_rag.ingest.pdf_processor import grobid_is_alive
from zotero_rag.retrieval.embedding_manager import DEFAULT_DENSE_MODEL

PORT = 8501
APP_URL = f"http://localhost:{PORT}"
GROBID = "grobid-0.9.0"
GROBID_ARCHIVE = f"https://github.com/PrismaKisar/Zotero-RAG/releases/download/{GROBID}/{GROBID}-crf-2.tar.xz"
GROBID_SHA256 = "c086b0ef145e192c02e89723243530bcbc0721f209625c62620d71dc13a12a93"
# Not the data folder: GROBID dies on a path with a space, as in macOS's "Application Support".
GROBID_FOLDER = Path(platformdirs.user_cache_dir("glisk", appauthor=False))


def app_is_running() -> bool:
    """Whether what answers on the port is this app, not some other program."""
    try:
        return "grobid" in requests.get(f"{APP_URL}/api/status", timeout=10).json()
    except (requests.RequestException, ValueError, TypeError):
        return False


def ensure_model_access() -> None:
    """The search model is behind a licence: guide the user through it, once."""
    page = f"https://huggingface.co/{DEFAULT_DENSE_MODEL}"
    while not try_to_load_from_cache(DEFAULT_DENSE_MODEL, "config.json"):
        try:
            return auth_check(DEFAULT_DENSE_MODEL)
        except GatedRepoError:
            print(f"\nThe search model asks for a free Hugging Face account, one time only:\n"
                  f"  1. sign in and accept the licence on {page}\n"
                  f"  2. create a token of type Read on https://huggingface.co/settings/tokens\n"
                  f"  3. paste it here (it stays hidden)\n")
            if not sys.stdin.isatty():
                sys.exit("Run this command in a terminal to enter the token.")
            try:
                login()
            except (ValueError, HfHubHTTPError) as error:
                print(f"That token was not accepted: {error}")


def install_grobid(folder: Path) -> Path:
    """GROBID's folder inside ``folder``, downloaded and checked the first time."""
    home = folder / GROBID
    if home.exists():
        return home
    folder.mkdir(parents=True, exist_ok=True)
    # Unpacked aside and moved into place whole: an interrupted download leaves no half GROBID.
    with tempfile.TemporaryDirectory(dir=folder) as scratch:
        archive = Path(scratch, "archive")
        with urllib.request.urlopen(GROBID_ARCHIVE) as response, archive.open("wb") as file:
            print(f"Downloading GROBID, which reads the PDFs ({int(response.headers['Content-Length']) >> 20} MB)…",
                  flush=True)
            shutil.copyfileobj(response, file)
        with archive.open("rb") as file:
            if hashlib.file_digest(file, "sha256").hexdigest() != GROBID_SHA256:
                sys.exit("The GROBID download is damaged: run the command again.")
        with tarfile.open(archive) as tar:
            tar.extractall(scratch, filter="data")
        Path(scratch, GROBID).rename(home)
    return home


def start_grobid(logs: Path) -> subprocess.Popen | None:
    """GROBID's process, or None if one is already answering or this system cannot run it.

    Not waited for: the page shows when it is ready.
    """
    if grobid_is_alive(server.state["config"].grobid_url):
        return None
    if sys.platform == "win32":
        print("GROBID does not run natively on Windows. To add PDFs, start it in Docker:\n"
              "  docker run --rm -p 8070:8070 grobid/grobid:0.9.0-crf")
        return None
    home = install_grobid(GROBID_FOLDER)
    logs.mkdir(parents=True, exist_ok=True)
    with (logs / "grobid.log").open("wb") as log:
        return subprocess.Popen([jdk4py.JAVA, "@grobid.args"], cwd=home, stdout=log, stderr=log)


def open_page_when_ready() -> None:
    for _ in range(60):
        if app_is_running():
            webbrowser.open(APP_URL)
            return
        time.sleep(0.5)


def run() -> None:
    if app_is_running():
        print(f"Already running on {APP_URL}")
        webbrowser.open(APP_URL)
        return
    ensure_model_access()
    # uvicorn hands SIGTERM back once it has shut down; as an exit, it reaches the finally below.
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))
    grobid = start_grobid(Path(server.state["config"].output_base_dir, "logs"))
    try:
        threading.Thread(target=open_page_when_ready, daemon=True).start()
        print(f"Starting on {APP_URL}. Press Ctrl+C to stop.", flush=True)
        uvicorn.run(server.app, port=PORT, log_level="warning")
    except KeyboardInterrupt:
        pass
    finally:
        if grobid:
            grobid.terminate()
            grobid.wait()


def list_models() -> bool:
    """Print the downloaded models and their sizes; whether there are any."""
    models = model_cache.downloaded()
    if not models:
        print("No models on this computer. Glisk downloads them when needed.")
        return False
    for model in models:
        print(f"{model['size'] / 1e9:5.1f} GB  {model['role']:<8} {model['name']}")
    print(f"{sum(model['size'] for model in models) / 1e9:5.1f} GB  in total")
    return True


def remove_models() -> None:
    if app_is_running():
        sys.exit(f"Glisk is running: stop it first, or remove the models from its page, under Library ({APP_URL}).")
    if not list_models():
        return
    if not sys.stdin.isatty():
        sys.exit("Nothing removed: run this command in a terminal to confirm.")
    print("\nYour papers and chats are not touched. Glisk downloads the models again at the next start.\n"
          "Other programs using these same models will have to download them again too.")
    if input("Remove these models? [y/N] ").strip().lower() == "y":
        print(f"Freed {model_cache.remove() / 1e9:.1f} GB.")
    else:
        print("Nothing removed.")


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="glisk", formatter_class=argparse.RawDescriptionHelpFormatter,
        usage="glisk [-h] [models [remove]]",
        description="Ask questions of your own papers.\n\n"
                    "  glisk                 start the app and open the page; Ctrl+C stops it\n"
                    "  glisk models          list the downloaded models and their size\n"
                    "  glisk models remove   delete them, after asking",
        epilog=f"Your papers and chats are in {server.data_dir()}")
    parser.add_argument("command", nargs="?", choices=["models"], help=argparse.SUPPRESS)
    parser.add_argument("action", nargs="?", choices=["remove"], help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.action:
        remove_models()
    elif args.command:
        if list_models():
            print("To delete them: glisk models remove")
    else:
        run()
