"""
server.py - HTTP API and web page for Zotero RAG System

Serves ``web/index.html`` and the JSON API it calls. The long operations (ask,
index) stream newline-delimited JSON: progress events, then one ``done`` or
``error`` event.

Run with: uv run glisk
"""

import functools
import io
import json
import logging
import os
import queue
import sqlite3
import threading
import uuid
from contextlib import asynccontextmanager, nullcontext
from dataclasses import asdict, fields, replace
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Annotated

import platformdirs
from fastapi import FastAPI, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from zotero_rag.answering.highlighter import answers_by_pdf, boxes, highlight_pdf
from zotero_rag.answering.passage_image import passage_png
from zotero_rag.app import model_cache
from zotero_rag.app.chat_store import ChatStore
from zotero_rag.app.chat_title import chat_title
from zotero_rag.ingest import arxiv, europepmc
from zotero_rag.ingest.online import Paper, SourceDown, SourceError
from zotero_rag.ingest.pdf_processor import TEI_CACHE, cached_tei, grobid_is_alive
from zotero_rag.ingest.pdf_utils import sanitize_filename
from zotero_rag.ingest.zotero_db import ZoteroDatabase, file_state, not_indexed
from zotero_rag.models import (
    Answer,
    PathSource,
    PDFIngestItem,
    Reference,
    UploadSource,
    UpsertResult,
    from_stored,
    ingest_items_from_upload,
)
from zotero_rag.pipeline import ZoteroRAG

ZOTERO_DIR = os.environ.get("ZOTERO_DATA_DIR")  # None: look in the usual places
WEB = Path(__file__).resolve().parent / "web"


def data_dir() -> str:
    """OUTPUT_DIR if set, else this user's data folder on macOS, Linux or Windows.

    Chats, the PDF and TEI caches and the highlighted PDFs live there, outside
    any checkout, as an installed app keeps them.
    """
    return os.environ.get("OUTPUT_DIR") or platformdirs.user_data_dir("Zotero RAG", appauthor=False)


class Config(BaseModel):
    """Where the services are, from the environment: the page has no settings."""
    grobid_url: str = os.environ.get("GROBID_URL", "http://localhost:8070")
    qdrant_url: str | None = os.environ.get("QDRANT_URL")  # None: embedded, in the data folder
    output_base_dir: str = data_dir()


class Chat(BaseModel):
    title: str
    items: list[dict]  # the page's own records: under test is that they come back as sent


class Question(BaseModel):
    question: str = Field(min_length=1)
    titles: list[str] = []  # the PDFs to search; empty: the whole library


class Titles(BaseModel):
    titles: list[str]


class ZoteroPapers(BaseModel):
    ids: list[Annotated[str, Field(pattern=r"^(library|groups/\d+)/\w+$")]] = Field(min_length=1)


class ArxivPapers(BaseModel):
    ids: list[str] = Field(min_length=1, max_length=10)


class EuropePmcPapers(BaseModel):
    ids: list[Annotated[str, Field(pattern="^PMC[0-9]{1,12}$")]] = Field(min_length=1, max_length=10)


class PaperSearch(BaseModel):
    text: str = Field(max_length=300)  # a topic, a DOI, a link or, with by_author, a name
    by_author: bool = False


class Highlight(BaseModel):
    run: str
    answers: list[int] = Field(min_length=1)
    color: str = Field(pattern="^#[0-9a-fA-F]{6}$")


# ponytail: one user, one pipeline, one lock; the pipeline is not thread-safe.
LOCK = threading.Lock()
SAVING = threading.Lock()  # held while the library changes; taken after LOCK, never before
STOPPING = threading.Event()  # no paper is started any more
COUNTING = threading.Lock()  # one comparison with Zotero at a time: the next finds the files already hashed
FAILED: dict[tuple, str] = {}  # why each file from Zotero could not be added, until it changes or the server stops
state = {"config": Config(), "rag": None}


def rag() -> ZoteroRAG:
    """The pipeline for the current config, built on first use."""
    if state["rag"] is None:
        state["rag"] = ZoteroRAG(**state["config"].model_dump())
    return state["rag"]


def store() -> ChatStore:
    return _store(Path(state["config"].output_base_dir) / "zotero_rag.db")


@functools.cache
def _store(path: Path) -> ChatStore:
    """One store per database file, its schema checked once."""
    return ChatStore(path)


def save_run(run: str, answers: list[Answer]) -> None:
    store().save_run(run, [asdict(a) for a in answers])


def load_run(run: str) -> list[Answer]:
    return [from_stored(Answer, {**a, "color": tuple(a["color"])}) for a in store().run(run) or []]


def highlighted_dir() -> Path:
    return Path(state["config"].output_base_dir) / "highlighted_results"


def highlighted_path(answer: Answer) -> Path:
    """Where the answer's paper is highlighted; the hash tells apart papers sharing a title."""
    return highlighted_dir() / f"{sanitize_filename(answer.title)}_{answer.pdf_hash[:8]}_highlighted.pdf"


def collection_paths(collections: list[dict]) -> dict[int, str]:
    """The collection's id in Zotero -> its name after those it is in."""
    by_id = {c["id"]: c for c in collections}

    def path(c):
        parent = by_id.get(c["parent_id"])
        return f"{path(parent)} / {c['name']}" if parent else c["name"]

    return {c["id"]: path(c) for c in collections}


def answer_json(index: int, answer, reference: Reference) -> dict:
    # The answer's own page: its paragraph may start on the one before.
    cited = boxes(answer.sentence_coords)
    page = (cited[0][0] if cited else answer.page_number) + 1
    return {
        "id": index, "text": answer.text, "context": answer.context,
        "start": answer.start_char, "end": answer.end_char,
        "title": answer.title, "page": page,
        "cite": reference.cite(), "curated": reference.curated,
        "zotero": reference.zotero_link(page),
        "section": answer.section or "body", "has_pdf": bool(answer.pdf_path),
        "scores": {"retrieval": answer.retrieval_score,
                   "rerank": answer.rerank_score, "qa": answer.score},
    }


def scope_hashes(titles: list[str], indexed: list[dict]) -> list[str] | None:
    """The pdf_hash of each title to search, None for the whole library.

    Searching the question's own paper is where retrieval stops losing the
    answer (benchmark/studies/hierarchical_retrieval.py), so the page lets the
    user name it. A title no longer indexed is an error, not a silent widening.
    """
    if not titles:
        return None
    by_title = {item["title"]: item["pdf_hash"] for item in indexed}
    missing = [t for t in titles if t not in by_title]
    if missing:
        raise ValueError("No longer in the library: " + ", ".join(missing))
    return [by_title[t] for t in titles]


def not_added(title: str, reason: str) -> str:
    return f"Not added: “{title}”: {reason.rstrip('.')}."


def pdfs(count: int) -> str:
    return f"{count} PDF{'' if count == 1 else 's'}"


def index_report(upserted: UpsertResult) -> list[dict]:
    """What indexing did, as ``{level, text}`` notices."""
    report = []
    if upserted.processed_pdfs:
        report.append({"level": "success", "text": f"Added {pdfs(upserted.processed_pdfs)}."})
    if upserted.already_indexed:
        report.append({"level": "info",
                       "text": f"{pdfs(len(upserted.already_indexed))} already in the library."})
    if upserted.title_overrides:
        report.append({"level": "info",
                       "text": f"{pdfs(len(upserted.title_overrides))} kept the existing title."})
    if upserted.duplicate_titles:
        report.append({"level": "warning",
                       "text": "Title already in use: " + ", ".join(upserted.duplicate_titles)})
    report += [{"level": "warning", "text": not_added(f["title"], f["error"])}
               for f in upserted.failed_pdfs]
    return report or [{"level": "info", "text": "Nothing new to add."}]


def stream(work, lock=LOCK) -> StreamingResponse:
    """Run ``work(progress)`` under ``lock`` in a thread, streaming its events as NDJSON.

    ``progress(stage, current, total, message)`` emits a progress event; the
    return value becomes the ``done`` event, an exception the ``error`` one.
    """
    events = queue.Queue()

    def progress(stage, current, total, message):
        events.put({"type": "progress", "stage": stage, "message": message,
                    "fraction": current / total if total else 0.0})

    def run():
        try:
            with lock:
                events.put({"type": "done", "result": work(progress)})
        except Exception as e:  # noqa: BLE001 - API boundary: report to the page, never crash
            events.put({"type": "error", "message": str(e)})

    def lines():
        while True:
            event = events.get()
            yield json.dumps(event) + "\n"
            if event["type"] != "progress":
                return

    threading.Thread(target=run, daemon=True).start()
    return StreamingResponse(lines(), media_type="application/x-ndjson")


def require_grobid() -> None:
    if not grobid_is_alive(state["config"].grobid_url):
        raise ConnectionError("GROBID is not running: PDFs can be added once it is ready.")


def of_many(progress, done: int, count: int, title: str):
    """``progress`` for one paper of ``count``: its share of the bar, and which paper it is."""
    def paper_progress(stage, current, size, message):
        progress(stage, done + (current / size if size else 0), count,
                 f"Paper {done + 1} of {count}: {title}" if count > 1 else message)
    return paper_progress


def index_item(item: PDFIngestItem, progress, total: UpsertResult) -> None:
    """Index one paper and add the outcome to ``total``, a failure too: the others go on.

    A service that is down is raised instead (ConnectionError): every paper would fail.
    So is Glisk stopping.
    """
    with SAVING:
        if STOPPING.is_set():
            raise ConnectionError("Glisk is stopping.")
        _index_item(item, progress, total)


def _index_item(item: PDFIngestItem, progress, total: UpsertResult) -> None:
    state_before = file_state(item.source.path) if isinstance(item.source, PathSource) else None  # from Zotero
    try:
        ingested = rag().ingest_pdfs([item])
        result = (rag().upsert_pdfs(ingested.ingested_pdfs, progress)
                  if ingested.ingested_pdfs else UpsertResult(failed_pdfs=ingested.failed_pdfs))
    except ConnectionError:
        raise
    except Exception as e:
        logging.getLogger(__name__).exception("Indexing '%s' failed", item.title)
        result = UpsertResult(failed_pdfs=[{"title": item.title, "error": str(e)}])
    if result.failed_pdfs:
        require_grobid()  # the pipeline reports GROBID going down as this paper's failure
        if state_before:
            FAILED[state_before] = result.failed_pdfs[0]["error"].rstrip(".")
    else:
        FAILED.pop(state_before, None)
    for f in fields(total):
        setattr(total, f.name, getattr(total, f.name) + getattr(result, f.name))


def index_items(items: list[PDFIngestItem], progress) -> UpsertResult:
    """Index the papers one at a time, so that one failing leaves the others saved."""
    total = UpsertResult()
    for done, item in enumerate(items):
        index_item(item, of_many(progress, done, len(items), item.title), total)
    return total


def index(items):
    """Stream the indexing of ``items()``, read only once the pipeline is free."""
    return stream(lambda progress: index_report(index_items(items(), progress)))


LOG_HANDLERS = ("zotero-rag-file", "zotero-rag-console")


def configure_logging(folder: Path) -> None:
    """The app's log in its data folder (up to 10 MB, then one previous
    generation); the terminal gets only warnings and errors. Replaces the terminal
    handlers already there: ours from an earlier start, and the one the GROBID
    client adds when imported, which shows everything."""
    folder.mkdir(parents=True, exist_ok=True)
    root = logging.getLogger()
    for old in [h for h in root.handlers if h.get_name() in LOG_HANDLERS or type(h) is logging.StreamHandler]:
        root.removeHandler(old)
        old.close()
    file = RotatingFileHandler(folder / "app.log", maxBytes=10_000_000, backupCount=1,
                               encoding="utf-8")
    console = logging.StreamHandler()
    console.setLevel(logging.WARNING)
    for name, handler in zip(LOG_HANDLERS, (file, console), strict=True):
        handler.set_name(name)
        handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
        root.addHandler(handler)
    root.setLevel(logging.INFO)


@asynccontextmanager
async def lifespan(app: FastAPI):
    # At startup, not at import: importing the module (the tests do) writes no log.
    configure_logging(Path(state["config"].output_base_dir) / "logs")
    yield
    if state["rag"] is not None:  # releases the embedded index's lock
        state["rag"].qdrant_manager.close()


app = FastAPI(title="Glisk", docs_url="/api/docs", openapi_url="/api/openapi.json",
              lifespan=lifespan)


@app.exception_handler(Exception)
async def unavailable(request, error):
    """Services down or the pipeline failing: a message the page can show, the traceback in the log."""
    logging.getLogger(__name__).error("%s %s failed", request.method, request.url.path, exc_info=error)
    return JSONResponse({"detail": str(error)}, status_code=503)


@app.get("/api/status")
def status() -> dict[str, bool]:
    """Whether PDFs can be parsed. No lock and no pipeline: it answers while the models load."""
    return {"grobid": grobid_is_alive(state["config"].grobid_url)}


@app.get("/api/models")
def models() -> list[dict]:
    """The downloaded models and their size. No lock: it answers while they load."""
    return model_cache.downloaded()


@app.delete("/api/models")
def remove_models() -> dict[str, int]:
    with LOCK, SAVING:  # not while they are being downloaded
        return {"freed": model_cache.remove()}


@app.get("/api/library")
def library():
    with LOCK:
        pdfs = rag().get_indexed_pdfs()
        consistent = rag().consistency_check(pdfs)
    return {"titles": sorted(item["title"] for item in pdfs), "consistent": consistent}


@app.post("/api/library/remove")
def remove(body: Titles):
    with LOCK, SAVING:
        return [{"level": "success", "text": f"Removed {title}."} if rag().delete_pdf_by_title(title)
                else {"level": "error", "text": f"Could not remove {title}."} for title in body.titles]


@app.delete("/api/library")
def clear():
    with LOCK, SAVING:
        cleared = rag().clear_index()
    return [{"level": "success", "text": "Library cleared."} if cleared
            else {"level": "error", "text": "Could not clear the library."}]


def read_zotero() -> tuple[list[dict], list[tuple[PDFIngestItem, set[int]]], int]:
    """See ``ZoteroDatabase.read``."""
    try:
        database = ZoteroDatabase(ZOTERO_DIR)
    except (ValueError, FileNotFoundError):
        raise HTTPException(404, "Zotero was not found on this computer.") from None
    try:
        return database.read()
    except (sqlite3.Error, OSError, ValueError):
        logging.getLogger(__name__).exception("Reading Zotero failed")
        raise HTTPException(503, "Could not read Zotero. Try again in a moment.") from None


def zotero_id(item: PDFIngestItem) -> str:
    return f"{item.reference.zotero_library}/{item.reference.zotero_key}"


def to_add(items: list[PDFIngestItem], indexed: list[dict]) -> list[tuple[PDFIngestItem, str | None]]:
    """The papers not indexed, newest first; at the end those that failed before, with the reason."""
    reasons = {zotero_id(item): FAILED.get(file_state(item.source.path)) for item in items}
    failed = lambda item: reasons[zotero_id(item)] is not None
    # Failed ones last here too: of two PDFs of a paper, the one that can be read.
    new = not_indexed(sorted(items, key=failed), indexed)
    new.reverse()
    return [(item, reasons[zotero_id(item)]) for item in sorted(new, key=failed)]


@app.get("/api/zotero/papers")
def zotero_papers() -> dict:
    """The papers in Zotero that are not indexed, and the ids of the others; how many PDFs it has here and how many only elsewhere;
    whether any indexed paper is from Zotero."""
    collections, papers, absent = read_zotero()
    paths = collection_paths(collections)
    member_of = {zotero_id(item): sorted(paths[i] for i in ids) for item, ids in papers}
    with LOCK:  # not while the files are read
        indexed = rag().get_indexed_pdfs()
    with COUNTING:
        listed = to_add([item for item, _ in papers], indexed)
    return {"in_use": any(paper["zotero_key"] for paper in indexed), "pdfs": len(papers), "absent": absent,
            "added": sorted(member_of.keys() - {zotero_id(item) for item, _ in listed}),
            "papers": [{"id": zotero_id(item), "title": item.title, "cite": item.reference.cite(),
                        "authors": item.reference.authors, "collections": member_of[zotero_id(item)], "failed": reason}
                       for item, reason in listed]}


@app.post("/api/index/zotero")
def index_zotero(body: ZoteroPapers):
    """Index the chosen papers. One no longer in Zotero, or indexed meanwhile, is skipped."""
    _, papers, _ = read_zotero()
    wanted = set(body.ids)
    return index(lambda: [item for item, _ in to_add([item for item, _ in papers], rag().get_indexed_pdfs())
                          if zotero_id(item) in wanted])


@app.post("/api/index/upload")
async def index_upload(files: list[UploadFile]):
    # Read now: the request's files are closed before the stream runs.
    uploads = []
    for file in files:
        upload = io.BytesIO(await file.read())
        upload.name = os.path.basename(file.filename or "upload.pdf")
        uploads.append(upload)
    return index(lambda: ingest_items_from_upload(uploads))


def in_library(listed: str, title: str) -> dict:
    """The notice for a paper already indexed, naming the title it is listed under."""
    return {"level": "info", "text": f"Already in your library: “{title}”." if listed == title
            else f"Already in your library as “{listed}”."}


def found(paper: Paper, paper_id: str) -> dict:
    """A search result for the page."""
    return {"id": paper_id, "title": paper.title, "cite": paper.reference.cite(), "abstract": paper.abstract}


@app.post("/api/arxiv/search")
def search_arxiv(body: PaperSearch) -> dict:
    """The papers that match. No lock: it answers while the pipeline works."""
    total, papers = arxiv.search(body.text, body.by_author)
    return {"total": total, "papers": [found(p, p.reference.arxiv_id) for p in papers]}


@app.post("/api/europepmc/search")
def search_europepmc(body: PaperSearch) -> dict:
    """The open papers that match, as for arXiv."""
    total, papers = europepmc.search(body.text, body.by_author)
    return {"total": total, "papers": [found(p, p.reference.pmcid) for p in papers]}


@app.post("/api/index/arxiv")
def index_arxiv(body: ArxivPapers):
    ids = list(dict.fromkeys(arxiv.arxiv_id(text) for text in body.ids))
    if None in ids:
        raise HTTPException(422, "This is not an arXiv paper.")
    return index_online(ids, arxiv, "arxiv_id", "arXiv has no paper {}.")


@app.post("/api/index/europepmc")
def index_europepmc(body: EuropePmcPapers):
    return index_online(list(dict.fromkeys(body.ids)), europepmc, "pmcid", "Europe PMC has no open paper {}.")


def index_online(ids: list[str], source, id_field: str, missing: str):
    """Download papers from arXiv or Europe PMC and index them under its title, authors and year.

    ``source`` is its module, ``id_field`` where a ``Reference`` keeps its ids,
    ``missing`` what to say of an id it does not have.
    The pipeline is locked only to index: questions are answered during the downloads.
    Once the source refuses or stops answering, the papers left are named and not asked for.
    """
    bare = arxiv.unversioned  # the others' ids have no version, and stay as they are

    def work(progress):
        with LOCK:
            indexed = rag().get_indexed_pdfs()
        titles = {listed["title"] for listed in indexed}
        by_id = {bare(listed[id_field]): listed["title"] for listed in indexed if listed[id_field]}
        known = [by_id[bare(i)] for i in ids if bare(i) in by_id]
        wanted = [i for i in ids if bare(i) not in by_id]
        papers = []
        if wanted:
            require_grobid()  # before a download that would be lost
            papers = source.lookup(wanted)

        total, failed, down, untried = UpsertResult(), [], False, []
        for done, (paper_id, paper) in enumerate(zip(wanted, papers, strict=True)):
            if paper is None:
                failed.append(missing.format(paper_id))
                continue
            if paper.title in titles:
                known.append(paper.title)
                continue
            if down:
                untried.append(f"“{paper.title}”")
                continue
            paper_progress = of_many(progress, done, len(wanted), paper.title)
            paper_progress("download", 0, 1, paper.title)
            try:
                pdf = UploadSource(io.BytesIO(source.download(getattr(paper.reference, id_field))))
            except SourceError as e:
                failed.append(not_added(paper.title, str(e)))
                down = isinstance(e, SourceDown)
                continue
            with LOCK:
                index_item(PDFIngestItem(paper.title, pdf, paper.reference), paper_progress, total)

        failed += [not_added(f["title"], f["error"]) for f in total.failed_pdfs]
        if untried:
            failed.append(f"Not tried: {', '.join(untried)}.")
        if failed and len(ids) == 1:
            raise RuntimeError(failed[0])
        notices = [in_library(title, title) for title in known]
        notices += [in_library(p["indexed_title"], p["input_title"]) for p in total.already_indexed]
        if total.processed_pdfs or total.duplicate_titles:
            notices = index_report(replace(total, already_indexed=[], failed_pdfs=[])) + notices
        return notices + [{"level": "warning", "text": text} for text in failed]
    return stream(work, nullcontext())


@app.post("/api/ask")
def ask(body: Question):
    def work(progress):
        answers = rag().answer_question(
            question=body.question.strip(),
            rerank_callback=lambda *a: progress("rerank", *a),
            progress_callback=lambda *a: progress("read", *a),
            pdf_hashes=scope_hashes(body.titles, rag().get_indexed_pdfs()))
        run = uuid.uuid4().hex
        save_run(run, answers)
        references = {h: rag().reference(h) for h in {a.pdf_hash for a in answers}}
        return {"run": run, "title": chat_title(body.question), "answers": [
            answer_json(i, a, references[a.pdf_hash]) for i, a in enumerate(answers)]}
    return stream(work)


def run_answers(run: str, indices: list[int]) -> list:
    """The answers of ``run`` at ``indices``; 404 if the server no longer has them."""
    answers = load_run(run)
    if not all(0 <= i < len(answers) for i in indices):
        raise HTTPException(404, "This answer is no longer available: ask again.")
    return [answers[i] for i in indices]


@app.get("/api/answers/{run}/{index}/{title:path}")
def answer_pdf(run: str, index: int, title: str):
    """The answer's paper, with its highlights if it has any. The title only names the browser tab."""
    [answer] = run_answers(run, [index])
    path = highlighted_path(answer)
    if not path.is_file():
        path = answer.pdf_path
    if not path or not os.path.isfile(path):
        raise HTTPException(404, "The PDF of this answer is no longer available.")
    # no-cache: the same address serves a new file after each highlighting.
    return FileResponse(path, media_type="application/pdf", headers={"Cache-Control": "no-cache"})


@app.get("/api/passages/{run}/{index}")
def passage(run: str, index: int):
    """The answer's passage as an image of the PDF. Without LOCK: it must not wait for a question."""
    [answer] = run_answers(run, [index])
    tei = cached_tei(os.path.join(state["config"].output_base_dir, TEI_CACHE), answer.pdf_hash)
    png = passage_png(answer.pdf_path, answer.sentence_coords, tei)
    if png is None:
        raise HTTPException(404, "This passage has no page image.")
    return Response(png, media_type="image/png")


@app.post("/api/highlight")
def highlight(body: Highlight):
    """Highlight the chosen answers, one PDF per paper."""
    rgb = tuple(int(body.color[i:i + 2], 16) / 255 for i in (1, 3, 5))
    by_pdf = answers_by_pdf(replace(a, color=rgb) for a in run_answers(body.run, body.answers))

    highlighted_dir().mkdir(parents=True, exist_ok=True)
    files, failed = [], []
    for group in by_pdf.values():
        path = highlighted_path(group[0])
        if highlight_pdf(group, str(path)):
            files.append(path.name)
        else:
            failed.append(group[0].title)
    return {"files": files, "failed": failed}


@app.get("/api/highlighted/{name}")
def highlighted(name: str):
    path = highlighted_dir() / name
    if name != Path(name).name or not path.is_file():
        raise HTTPException(404, "No such file")
    return FileResponse(path, media_type="application/pdf", filename=name)


@app.get("/api/chats")
def chats() -> list[dict]:
    return store().chats()


@app.put("/api/chats/{chat_id}")
def save_chat(chat_id: str, chat: Chat):
    store().save_chat(chat_id, chat.title, chat.items)


@app.delete("/api/chats/{chat_id}")
def delete_chat(chat_id: str):
    store().delete_chat(chat_id)


@app.get("/")
def page() -> FileResponse:
    # no-cache: after an upgrade the browser would go on showing the old page.
    return FileResponse(WEB / "index.html", headers={"Cache-Control": "no-cache"})


app.mount("/", StaticFiles(directory=WEB, html=True), name="web")
