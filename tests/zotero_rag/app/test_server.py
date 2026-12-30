"""The HTTP API, run in-process on a stand-in pipeline."""

import json
import sqlite3
import threading
import time
import types
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from typing import ClassVar

import pymupdf
import pytest
from fastapi.testclient import TestClient


class FakeRAG:
    """Stands in for ZoteroRAG, which pulls in torch: under test is the API, not the pipeline."""

    answers: ClassVar[list] = []
    references: ClassVar[dict] = {}
    outcomes: ClassVar[dict] = {}  # title -> what indexing it gives: a result, or an exception to raise

    def __init__(self, **config):
        self.titles = ["Paper"]
        self.arxiv_ids = {}  # title -> arXiv id
        self.pmcids = {}  # title -> PubMed Central id
        self.zotero_keys = {}  # title -> Zotero key
        self.items = []  # what was given to index

    def get_indexed_pdfs(self):
        return [{"title": t, "pdf_hash": t, "arxiv_id": self.arxiv_ids.get(t), "pmcid": self.pmcids.get(t),
                 "zotero_key": self.zotero_keys.get(t)} for t in self.titles]

    def reference(self, pdf_hash):
        return FakeRAG.references.get(pdf_hash, Reference([], None))

    def consistency_check(self, pdfs):
        return True

    def delete_pdf_by_title(self, title):
        if title not in self.titles:
            return False
        self.titles.remove(title)
        return True

    def answer_question(self, question, progress_callback=None, rerank_callback=None,
                        pdf_hashes=None):
        rerank_callback(1, 2, "half")
        self.pdf_hashes = pdf_hashes
        return FakeRAG.answers

    def ingest_pdfs(self, items):
        self.items += items
        return IngestResult(ingested_pdfs=items)

    def upsert_pdfs(self, target_pdfs, progress_callback=None):
        progress_callback("encoding", 1, 2, "half")
        outcome = FakeRAG.outcomes.get(target_pdfs[0].title, UpsertResult(processed_pdfs=1, indexed_chunks=7))
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


from zotero_rag.app import server
from zotero_rag.ingest import zotero_db
from zotero_rag.ingest.online import Paper, SourceDown, SourceError
from zotero_rag.models import (
    Answer,
    IngestResult,
    PathSource,
    PDFIngestItem,
    Reference,
    UpsertResult,
)


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(server, "ZoteroRAG", FakeRAG)
    monkeypatch.setattr(server, "grobid_is_alive", lambda url: True)
    server.state.update(config=server.Config(output_base_dir=str(tmp_path)), rag=None)
    yield TestClient(server.app, raise_server_exceptions=False)
    FakeRAG.answers, FakeRAG.references, FakeRAG.outcomes = [], {}, {}


RUN = "0" * 32


def events(response):
    return [json.loads(line) for line in response.text.splitlines()]


def pdf(tmp_path):
    doc = pymupdf.open()
    doc.new_page()
    path = str(tmp_path / "paper.pdf")
    doc.save(path)
    return path


def test_the_page_and_its_icons_are_served(client):
    page = client.get("/")
    assert "<title>Glisk</title>" in page.text
    assert page.headers["cache-control"] == "no-cache"  # an upgrade shows at once
    for path in ("/favicon.ico", "/brand/logo.svg", "/brand/apple-touch-icon.png"):
        assert client.get(path).status_code == 200, path


def test_a_collection_is_named_with_those_it_is_in():
    assert server.collection_paths([{"id": 1, "name": "ML", "parent_id": None},
                                    {"id": 2, "name": "NLP", "parent_id": 1},
                                    {"id": 3, "name": "QA", "parent_id": 2}]) == {1: "ML", 2: "ML / NLP", 3: "ML / NLP / QA"}


def test_models_are_listed_and_removed_without_the_pipeline(client, monkeypatch):
    model = {"name": "m", "role": "Search", "size": 5}
    monkeypatch.setattr(server.model_cache, "downloaded", lambda: [model])
    monkeypatch.setattr(server.model_cache, "remove", lambda: 5)
    assert client.get("/api/models").json() == [model]
    assert client.delete("/api/models").json() == {"freed": 5}
    assert server.state["rag"] is None


@pytest.mark.parametrize("alive", [True, False])
def test_status_reports_grobid_without_waiting_for_the_pipeline(client, monkeypatch, alive):
    asked = []
    monkeypatch.setattr(server, "grobid_is_alive", lambda url: asked.append(url) or alive)
    with server.LOCK:  # held while the models load
        assert client.get("/api/status").json() == {"grobid": alive}
    assert asked == [server.state["config"].grobid_url]
    assert server.state["rag"] is None


def test_library_lists_titles_and_removes_them(client):
    assert client.get("/api/library").json() == {"titles": ["Paper"], "consistent": True}
    report = client.post("/api/library/remove", json={"titles": ["Paper", "Ghost"]}).json()
    assert [r["level"] for r in report] == ["success", "error"]
    assert client.get("/api/library").json()["titles"] == []


def test_ask_streams_progress_then_the_answers(client, tmp_path):
    FakeRAG.answers = [Answer(text="42", context="it is 42", page_number=2, title="Paper",
                              start_char=6, end_char=8, pdf_path=pdf(tmp_path), pdf_hash="a")]
    stream = events(client.post("/api/ask", json={"question": "what?"}))

    assert stream[0] == {"type": "progress", "stage": "rerank", "message": "half", "fraction": 0.5}
    run, [answer] = stream[-1]["result"]["run"], stream[-1]["result"]["answers"]
    assert stream[-1]["type"] == "done"
    assert stream[-1]["result"]["title"] == "What"
    assert (answer["text"], answer["page"], answer["start"], answer["has_pdf"]) == ("42", 3, 6, True)
    assert client.get(f"/api/answers/{run}/0/Paper").headers["content-type"] == "application/pdf"
    assert client.get(f"/api/answers/{run}/1/Paper").status_code == 404
    assert "no longer available" in client.get("/api/answers/gone/0/Paper").json()["detail"]


def test_ask_searches_the_whole_library_unless_titles_are_named(client):
    events(client.post("/api/ask", json={"question": "what?"}))
    assert server.state["rag"].pdf_hashes is None
    events(client.post("/api/ask", json={"question": "what?", "titles": ["Paper"]}))
    assert server.state["rag"].pdf_hashes == ["Paper"]


def test_asking_a_paper_no_longer_indexed_is_an_error_not_the_whole_library(client):
    stream = events(client.post("/api/ask", json={"question": "what?", "titles": ["Gone"]}))
    assert stream[-1] == {"type": "error", "message": "No longer in the library: Gone"}


def test_scope_hashes_maps_titles_in_the_order_named():
    indexed = [{"title": "A", "pdf_hash": "a"}, {"title": "B", "pdf_hash": "b"}]
    assert server.scope_hashes([], indexed) is None
    assert server.scope_hashes(["B", "A"], indexed) == ["b", "a"]


def test_a_failing_pipeline_streams_an_error(client, monkeypatch):
    def broken(*args, **kwargs):
        raise ConnectionError("Qdrant down")
    monkeypatch.setattr(FakeRAG, "answer_question", broken)

    assert events(client.post("/api/ask", json={"question": "what?"})) == \
        [{"type": "error", "message": "Qdrant down"}]


def test_services_down_answer_503_with_the_reason(client, monkeypatch):
    def broken(self):
        raise ConnectionError("Qdrant down")
    monkeypatch.setattr(FakeRAG, "get_indexed_pdfs", broken)

    response = client.get("/api/library")
    assert (response.status_code, response.json()) == (503, {"detail": "Qdrant down"})


def test_upload_indexes_the_files_and_reports(client):
    stream = events(client.post("/api/index/upload",
                                files=[("files", ("../a.pdf", b"%PDF-1", "application/pdf"))]))

    assert stream[0] == {"type": "progress", "stage": "encoding", "message": "half", "fraction": 0.5}
    assert stream[-1]["result"] == [{"level": "success", "text": "Added 1 PDF."}]
    [item] = server.state["rag"].items
    assert (item.title, item.source.uploaded_file.read()) == ("a", b"%PDF-1")


def upload(client, *names):
    return events(client.post("/api/index/upload", files=[("files", (f"{n}.pdf", b"%PDF-1")) for n in names]))


def test_one_paper_failing_leaves_the_others_indexed(client):
    FakeRAG.outcomes = {"b": RuntimeError("out of memory"), "c": UpsertResult(duplicate_titles=["c"])}
    stream = upload(client, "a", "b", "c", "d")

    assert [(e["message"], e["fraction"]) for e in stream[:-1]] == [
        ("Paper 1 of 4: a", 0.125), ("Paper 2 of 4: b", 0.375),
        ("Paper 3 of 4: c", 0.625), ("Paper 4 of 4: d", 0.875)]
    assert [(r["level"], r["text"]) for r in stream[-1]["result"]] == [
        ("success", "Added 2 PDFs."),
        ("warning", "Title already in use: c"),
        ("warning", "Not added: “b”: out of memory.")]


def test_a_service_going_down_stops_the_run(client):
    FakeRAG.outcomes = {"a": ConnectionError("Qdrant down")}
    assert upload(client, "a", "b")[-1] == {"type": "error", "message": "Qdrant down"}
    assert [item.title for item in server.state["rag"].items] == ["a"]


def test_no_paper_is_started_once_glisk_is_stopping(client, monkeypatch):
    monkeypatch.setattr(server, "STOPPING", threading.Event())
    client.get("/api/library")
    server.STOPPING.set()
    assert upload(client, "a", "b")[-1] == {"type": "error", "message": "Glisk is stopping."}
    assert not server.state["rag"].items


def test_grobid_going_down_stops_the_run(client, monkeypatch):
    """The pipeline reports it as the failure of one paper."""
    FakeRAG.outcomes = {"b": UpsertResult(failed_pdfs=[{"title": "b", "error": "GROBID service not reachable"}])}
    monkeypatch.setattr(server, "grobid_is_alive", lambda url: False)
    assert upload(client, "a", "b", "c")[-1] == {
        "type": "error", "message": "GROBID is not running: PDFs can be added once it is ready."}
    assert [item.title for item in server.state["rag"].items] == ["a", "b"]


@pytest.fixture
def zotero(monkeypatch, tmp_path):
    """A Zotero library with four papers, "a" the oldest; the first three in the collection "ML / NLP"."""
    papers = []
    for title in ("a", "b", "c", "d"):
        (tmp_path / title).write_text(title)
        papers.append((PDFIngestItem(title, PathSource(str(tmp_path / title)),
                                     Reference(["Lo", "Lee"], "2021", zotero_key=title.upper())), set() if title == "d" else {2}))
    collections = [{"id": 1, "name": "ML", "parent_id": None}, {"id": 2, "name": "NLP", "parent_id": 1}]
    fake = types.SimpleNamespace(papers=papers, read=lambda: (collections, papers, 14))
    monkeypatch.setattr(server, "ZoteroDatabase", lambda folder: fake)
    monkeypatch.setattr(server, "FAILED", {})
    return fake


def in_zotero(client):
    return [(paper["id"], paper["failed"]) for paper in client.get("/api/zotero/papers").json()["papers"]]


def add_from_zotero(client, *ids):
    return events(client.post("/api/index/zotero", json={"ids": ids}))


def unreadable(title):
    return UpsertResult(failed_pdfs=[{"title": title, "error": "its text could not be read"}])


def test_the_papers_missing_from_the_library_are_listed_newest_first(client, zotero):
    rag = server.rag()
    rag.titles = ["a", "b"]
    paper = {"cite": "Lo and Lee, 2021", "authors": ["Lo", "Lee"], "failed": None}
    assert client.get("/api/zotero/papers").json() == {"in_use": False, "pdfs": 4, "absent": 14, "added": ["library/A", "library/B"], "papers": [
        {"id": "library/D", "title": "d", "collections": []} | paper,
        {"id": "library/C", "title": "c", "collections": ["ML / NLP"]} | paper]}
    rag.titles, rag.zotero_keys = ["a", "b", "c", "d"], {"a": "A"}
    assert client.get("/api/zotero/papers").json() == {"in_use": True, "pdfs": 4, "absent": 14, "papers": [],
                                                        "added": ["library/A", "library/B", "library/C", "library/D"]}


def test_the_chosen_zotero_papers_alone_are_added(client, zotero):
    server.rag().titles = ["a"]
    stream = add_from_zotero(client, "library/B", "library/D", "library/A", "library/GONE")  # A is indexed already
    assert [e["message"] for e in stream[:-1]] == ["Paper 1 of 2: d", "Paper 2 of 2: b"]
    assert texts(stream) == [("success", "Added 2 PDFs.")]
    assert texts(add_from_zotero(client, "library/A", "library/GONE")) == [("info", "Nothing new to add.")]


@pytest.mark.parametrize("ids", [[], ["B"], ["library/../B"], ["groups/x/B"], ["users/B"], "library/B"])
def test_something_else_than_zotero_papers_is_refused(client, zotero, ids):
    assert client.post("/api/index/zotero", json={"ids": ids}).status_code == 422


def test_a_zotero_paper_that_failed_is_listed_last_with_the_reason_until_added(client, zotero):
    FakeRAG.outcomes = {"c": unreadable("c")}
    server.rag().titles = ["a"]
    assert texts(add_from_zotero(client, "library/C", "library/B")) == [
        ("success", "Added 1 PDF."), ("warning", "Not added: “c”: its text could not be read.")]
    assert in_zotero(client) == [("library/D", None), ("library/B", None), ("library/C", "its text could not be read")]
    FakeRAG.outcomes = {}
    assert texts(add_from_zotero(client, "library/C")) == [("success", "Added 1 PDF.")]
    assert in_zotero(client) == [("library/D", None), ("library/C", None), ("library/B", None)]  # the stand-in lists nothing new


def test_a_failed_zotero_pdf_is_new_again_once_replaced(client, zotero, tmp_path):
    FakeRAG.outcomes = {"d": unreadable("d")}
    add_from_zotero(client, "library/D")
    assert in_zotero(client)[-1] == ("library/D", "its text could not be read")
    (tmp_path / "d").write_text("a readable one")
    assert in_zotero(client)[0] == ("library/D", None)


def test_the_readable_pdf_of_a_paper_takes_the_place_of_the_failed_one(client, zotero, tmp_path):
    FakeRAG.outcomes = {"d": unreadable("d")}
    add_from_zotero(client, "library/D")
    (tmp_path / "d2").write_text("d2")
    zotero.papers.append((PDFIngestItem("d", PathSource(str(tmp_path / "d2")), Reference([], None, zotero_key="D2")), set()))
    assert [i for i in in_zotero(client) if "/D" in i[0]] == [("library/D2", None)]


def test_a_service_going_down_is_not_a_failure_of_the_zotero_paper(client, zotero, monkeypatch):
    FakeRAG.outcomes = {"d": unreadable("d")}
    monkeypatch.setattr(server, "grobid_is_alive", lambda url: False)
    assert add_from_zotero(client, "library/D")[-1]["type"] == "error"
    assert in_zotero(client)[0] == ("library/D", None)


def test_zotero_is_compared_with_the_pipeline_free(client, zotero, monkeypatch):
    """Reading many files takes seconds: questions are answered meanwhile."""
    compare = server.not_indexed

    def compared(items, indexed):
        assert not server.LOCK.locked()
        return compare(items, indexed)
    monkeypatch.setattr(server, "not_indexed", compared)
    assert len(in_zotero(client)) == 4


def test_two_comparisons_at_once_read_each_file_once(client, zotero, monkeypatch):
    server.rag()
    read = []

    def slow_hash(path):
        read.append(path)
        time.sleep(0.02)
        return path
    monkeypatch.setattr(zotero_db, "compute_file_hash", slow_hash)
    with ThreadPoolExecutor() as pool:
        first, second = pool.map(lambda _: server.zotero_papers(), range(2))
    assert first == second
    assert sorted(read) == [item.source.path for item, _ in zotero.papers]


@pytest.mark.parametrize("error", [sqlite3.DatabaseError("malformed"), PermissionError(), FileNotFoundError()])
def test_a_zotero_that_cannot_be_read_is_not_taken_for_one_with_nothing_new(client, zotero, error):
    def damaged():
        raise error
    zotero.read = damaged
    for answer in (client.get("/api/zotero/papers"), client.post("/api/index/zotero", json={"ids": ["library/A"]})):
        assert (answer.status_code, answer.json()["detail"]) == (503, "Could not read Zotero. Try again in a moment.")


PAPERS = {"2005.11401v4": ("RAG", "Lewis", "2020"), "2105.03011v1": ("Qasper", "Dasigi", "2021"),
          "1706.03762v7": ("Attention", "Vaswani", "2017")}
RAG_ID, QASPER_ID, ATTENTION_ID = PAPERS


@pytest.fixture
def arxiv(monkeypatch):
    """arXiv with three papers; keeps the ids asked for, and a paper in ``broken`` has no PDF; one in ``refused`` is refused."""
    papers = {server.arxiv.unversioned(i): Paper(title, f"About {title}", Reference([author], year, arxiv_id=i))
              for i, (title, author, year) in PAPERS.items()}
    fake = types.SimpleNamespace(asked=[], downloaded=[], broken=set(), refused=set(), papers=papers)

    def lookup(ids):
        fake.asked.append(ids)
        return [papers.get(server.arxiv.unversioned(i)) for i in ids]

    def download(paper_id):
        assert not server.LOCK.locked()  # questions are answered meanwhile
        fake.downloaded.append(paper_id)
        if paper_id in fake.broken:
            raise SourceError("arXiv has no PDF for this paper.")
        if paper_id in fake.refused:
            raise SourceDown("arXiv is refusing requests for now.")
        return b"%PDF-1"

    monkeypatch.setattr(server.arxiv, "lookup", lookup)
    monkeypatch.setattr(server.arxiv, "download", download)
    return fake


def add_from_arxiv(client, *ids):
    return events(client.post("/api/index/arxiv", json={"ids": ids}))


def texts(stream):
    return [(notice["level"], notice["text"]) for notice in stream[-1]["result"]]


def test_an_arxiv_paper_is_downloaded_and_indexed_under_arxiv_s_metadata(client, arxiv):
    stream = add_from_arxiv(client, "2005.11401")
    assert [(e["stage"], e["message"]) for e in stream[:-1]] == [
        ("download", "RAG"), ("encoding", "half")]
    assert texts(stream) == [("success", "Added 1 PDF.")]
    assert (arxiv.asked, arxiv.downloaded) == ([["2005.11401"]], [RAG_ID])
    [item] = server.state["rag"].items
    assert (item.title, item.reference.cite()) == ("RAG", "Lewis, 2020")
    assert item.source.uploaded_file.read() == b"%PDF-1"


def test_several_arxiv_papers_are_looked_up_at_once_and_added_one_by_one(client, arxiv):
    stream = add_from_arxiv(client, *PAPERS)
    assert [(e["stage"], e["message"], round(e["fraction"], 2)) for e in stream[:-1]] == [
        ("download", "Paper 1 of 3: RAG", 0.0), ("encoding", "Paper 1 of 3: RAG", 0.17),
        ("download", "Paper 2 of 3: Qasper", 0.33), ("encoding", "Paper 2 of 3: Qasper", 0.5),
        ("download", "Paper 3 of 3: Attention", 0.67), ("encoding", "Paper 3 of 3: Attention", 0.83)]
    assert texts(stream) == [("success", "Added 3 PDFs.")]
    assert arxiv.asked == [list(PAPERS)]


def test_one_arxiv_paper_failing_is_named_and_the_others_are_added(client, arxiv):
    arxiv.broken = {RAG_ID}
    FakeRAG.outcomes = {"Qasper": UpsertResult(failed_pdfs=[{"title": "Qasper", "error": "its text could not be read"}])}
    assert texts(add_from_arxiv(client, *PAPERS, "2601.99999")) == [
        ("success", "Added 1 PDF."),
        ("warning", "Not added: “RAG”: arXiv has no PDF for this paper."),
        ("warning", "arXiv has no paper 2601.99999."),
        ("warning", "Not added: “Qasper”: its text could not be read.")]


def test_once_arxiv_refuses_the_papers_left_are_named_and_not_asked_for(client, arxiv):
    arxiv.refused = {QASPER_ID}
    assert texts(add_from_arxiv(client, *PAPERS, "2601.99999")) == [
        ("success", "Added 1 PDF."),
        ("warning", "Not added: “Qasper”: arXiv is refusing requests for now."),
        ("warning", "arXiv has no paper 2601.99999."),
        ("warning", "Not tried: “Attention”.")]
    assert arxiv.downloaded == [RAG_ID, QASPER_ID]


@pytest.mark.parametrize("ids", [
    [], [RAG_ID] * 11, [RAG_ID, "x"], ["https://evil.example/abs/2005.11401"], ["２００５.11401"],
    ["2005.11401&x=1"], ["../2005.11401"]])
def test_only_arxiv_ids_are_accepted(client, arxiv, ids):
    assert client.post("/api/index/arxiv", json={"ids": ids}).status_code == 422
    assert arxiv.asked == []


def test_an_arxiv_paper_already_indexed_is_not_downloaded(client, arxiv):
    rag = server.rag()
    rag.titles, rag.arxiv_ids = ["My file", "Qasper"], {"My file": RAG_ID}
    assert add_from_arxiv(client, "2005.11401v1") == [
        {"type": "done", "result": [{"level": "info", "text": "Already in your library: “My file”."}]}]
    assert arxiv.asked == []

    # Qasper was uploaded by hand: known by its title alone
    assert texts(add_from_arxiv(client, *PAPERS)) == [
        ("success", "Added 1 PDF."),
        ("info", "Already in your library: “My file”."), ("info", "Already in your library: “Qasper”.")]
    assert arxiv.downloaded == [ATTENTION_ID]


def test_an_arxiv_paper_uploaded_under_another_name_is_named_as_listed(client, arxiv):
    FakeRAG.outcomes = {"RAG": UpsertResult(already_indexed=[{"input_title": "RAG", "indexed_title": "2005.11401"}])}
    assert texts(add_from_arxiv(client, RAG_ID)) == [("info", "Already in your library as “2005.11401”.")]


def test_the_one_arxiv_paper_failing_is_an_error(client, arxiv):
    error = lambda paper_id: add_from_arxiv(client, paper_id)[-1]
    FakeRAG.outcomes = {"Qasper": UpsertResult(failed_pdfs=[{"title": "Qasper", "error": "its text could not be read"}])}
    arxiv.broken = {RAG_ID}
    assert error(QASPER_ID) == {"type": "error", "message": "Not added: “Qasper”: its text could not be read."}
    assert error(RAG_ID) == {"type": "error", "message": "Not added: “RAG”: arXiv has no PDF for this paper."}
    assert error("2601.99999") == {"type": "error", "message": "arXiv has no paper 2601.99999."}


def test_arxiv_is_not_contacted_while_grobid_is_down(client, arxiv, monkeypatch):
    monkeypatch.setattr(server, "grobid_is_alive", lambda url: False)
    assert "GROBID is not running" in add_from_arxiv(client, RAG_ID)[-1]["message"]
    assert arxiv.asked == []


def test_arxiv_is_searched_even_while_the_pipeline_works(client, arxiv, monkeypatch):
    monkeypatch.setattr(server.arxiv, "search", lambda text, by_author: (9318, [arxiv.papers["2005.11401"]]))
    with server.LOCK:
        assert client.post("/api/arxiv/search", json={"text": "retrieval"}).json() == {"total": 9318, "papers": [
            {"id": RAG_ID, "title": "RAG", "cite": "Lewis, 2020", "abstract": "About RAG"}]}


def test_a_failed_search_says_why(client, monkeypatch):
    def refused(text, by_author):
        raise SourceError("arXiv is refusing requests for now.")
    monkeypatch.setattr(server.arxiv, "search", refused)
    answer = client.post("/api/arxiv/search", json={"text": "retrieval"})
    assert (answer.status_code, answer.json()) == (503, {"detail": "arXiv is refusing requests for now."})


@pytest.fixture
def europepmc(monkeypatch):
    """Europe PMC with two papers; keeps the ids asked for."""
    papers = {i: Paper(title, f"About {title}", Reference(["Sato"], "2021", pmcid=i))
              for i, title in (("PMC1", "Sleep"), ("PMC2", "Memory"))}
    fake = types.SimpleNamespace(asked=[], downloaded=[], papers=papers)
    monkeypatch.setattr(server.europepmc, "lookup", lambda ids: fake.asked.append(ids) or [papers.get(i) for i in ids])
    monkeypatch.setattr(server.europepmc, "download", lambda i: fake.downloaded.append(i) or b"%PDF-1")
    monkeypatch.setattr(server.europepmc, "search", lambda text, by_author: (0, []) if by_author else (394, list(papers.values())))
    return fake


def test_europe_pmc_papers_are_found_and_added_under_its_metadata(client, europepmc):
    found = client.post("/api/europepmc/search", json={"text": "sleep"}).json()
    assert found["total"] == 394
    assert found["papers"][0] == {"id": "PMC1", "title": "Sleep", "cite": "Sato, 2021", "abstract": "About Sleep"}
    assert client.post("/api/europepmc/search", json={"text": "sleep", "by_author": True}).json()["total"] == 0
    stream = events(client.post("/api/index/europepmc", json={"ids": ["PMC1", "PMC2", "PMC1", "PMC3"]}))
    assert texts(stream) == [("success", "Added 2 PDFs."), ("warning", "Europe PMC has no open paper PMC3.")]
    assert (europepmc.asked, europepmc.downloaded) == ([["PMC1", "PMC2", "PMC3"]], ["PMC1", "PMC2"])
    assert [(item.title, item.reference.pmcid) for item in server.state["rag"].items] == [("Sleep", "PMC1"), ("Memory", "PMC2")]


def test_a_europe_pmc_paper_already_indexed_is_not_downloaded(client, europepmc):
    rag = server.rag()
    rag.titles, rag.pmcids = ["My file", "Memory"], {"My file": "PMC1"}
    assert texts(events(client.post("/api/index/europepmc", json={"ids": ["PMC1", "PMC2"]}))) == [
        ("info", "Already in your library: “My file”."), ("info", "Already in your library: “Memory”.")]
    assert europepmc.downloaded == []


@pytest.mark.parametrize("ids", [[], ["PMC1"] * 11, ["pmc1"], ["PMC1\n"], ["PMC١"], ["PMC1/../x"], ["PMC1 OR x"], ["1"]])
def test_only_pubmed_central_ids_are_accepted(client, europepmc, ids):
    assert client.post("/api/index/europepmc", json={"ids": ids}).status_code == 422
    assert europepmc.asked == []


def test_the_settings_are_not_exposed_to_the_page():
    """The system configures itself from the environment: no route changes it."""
    assert "/api/config" not in {route.path for route in server.app.routes}
    assert set(server.Config.model_fields) == {"grobid_url", "qdrant_url", "output_base_dir"}


def annotations(response):
    return sum(len(list(page.annots())) for page in pymupdf.open(stream=response.content))


def test_highlight_writes_one_pdf_per_paper_and_serves_it(client, tmp_path):
    source = pdf(tmp_path)
    answer = Answer(text="x", context="x", page_number=0, title="Paper",
                    sentence_coords=["1,10,10,50,10"], pdf_path=source, pdf_hash="a" * 64)
    server.save_run(RUN, [answer, answer, replace(answer, pdf_hash="b" * 64)])
    link = f"/api/answers/{RUN}/0/Paper"
    assert annotations(client.get(link)) == 0

    with server.LOCK:  # held for as long as a question takes
        result = client.post("/api/highlight",
                             json={"run": RUN, "answers": [0, 1], "color": "#ff0000"}).json()

    assert result == {"files": ["Paper_aaaaaaaa_highlighted.pdf"], "failed": []}
    assert answer.color == (1, 1, 0)
    assert client.get("/api/highlighted/Paper_aaaaaaaa_highlighted.pdf").status_code == 200
    assert annotations(client.get(link)) == 4  # a highlight and a note per answer
    assert client.get(link).headers["cache-control"] == "no-cache"
    assert client.get(f"/api/answers/{RUN}/0/Q%2FA: does it work%3F").status_code == 200  # any title fits the address
    assert annotations(client.get(f"/api/answers/{RUN}/2/Paper")) == 0  # another paper, same title
    assert client.get("/api/highlighted/..%2Fpaper.pdf").status_code == 404
    assert client.post("/api/highlight", json={"run": RUN, "answers": [5], "color": "#ff0000"}).status_code == 404

    Path(source).unlink()
    assert client.get(link).status_code == 200  # its highlighted copy is still there
    assert client.get(f"/api/answers/{RUN}/2/Paper").status_code == 404


def test_answers_outlive_a_restart_of_the_server(client, tmp_path):
    FakeRAG.answers = [Answer(text="42", context="it is 42", page_number=2, title="Paper",
                              sentence_coords=["1,10,10,50,10"], pdf_path=pdf(tmp_path), pdf_hash="a")]
    run = events(client.post("/api/ask", json={"question": "what?"}))[-1]["result"]["run"]

    server.state.update(rag=None)  # a restart keeps nothing in memory
    assert client.get(f"/api/answers/{run}/0/Paper").status_code == 200
    assert server.load_run(run) == FakeRAG.answers
    assert client.get("/api/answers/..%2F..%2Fx/0/Paper").status_code == 422


def test_a_passage_is_an_image_of_the_pdf_even_while_a_question_runs(client, tmp_path):
    path = pdf(tmp_path)
    server.save_run(RUN, [Answer(text="42", context="42", page_number=0, title="P", pdf_hash="a",
                                 pdf_path=path, sentence_coords=["1,10,10,50,10"]),
                          Answer(text="42", context="42", page_number=0, title="P", pdf_hash="a",
                                 pdf_path=str(tmp_path / "removed.pdf"), sentence_coords=["1,10,10,50,10"]),
                          Answer(text="42", context="42", page_number=0, title="P", pdf_hash="a",
                                 pdf_path=path)])
    with server.LOCK:  # held for as long as a question takes
        image = client.get(f"/api/passages/{RUN}/0")
    assert (image.status_code, image.headers["content-type"]) == (200, "image/png")
    for index in (1, 2, 3):  # PDF gone, no coordinates, no such answer
        assert client.get(f"/api/passages/{RUN}/{index}").status_code == 404, index


def test_the_page_named_is_the_answer_s_not_the_start_of_its_paragraph():
    answer = Answer(text="42", context="it is 42", page_number=2, title="P")
    page = lambda a: server.answer_json(0, a, Reference([], None))["page"]
    assert page(answer) == 3
    assert page(replace(answer, sentence_coords=["4,10,10,50,10"])) == 4


def test_chats_are_saved_listed_newest_first_and_deleted(client):
    first = {"title": "First", "items": [{"kind": "ask", "question": "q", "run": RUN, "answers": []}]}
    assert client.put("/api/chats/aaa", json=first).status_code == 200
    assert client.put("/api/chats/bbb", json={"title": "Second", "items": []}).status_code == 200
    assert client.put("/api/chats/aaa", json=first | {"title": "First, renamed"}).status_code == 200

    chats = client.get("/api/chats").json()
    assert [(c["id"], c["title"]) for c in chats] == [("aaa", "First, renamed"), ("bbb", "Second")]
    assert chats[0]["items"] == first["items"]

    assert client.delete("/api/chats/aaa").status_code == 200
    assert [c["id"] for c in client.get("/api/chats").json()] == ["bbb"]


def test_the_data_lives_in_the_users_data_folder_unless_told_otherwise(monkeypatch):
    import platformdirs

    monkeypatch.delenv("OUTPUT_DIR", raising=False)
    assert server.data_dir() == platformdirs.user_data_dir("Zotero RAG", appauthor=False)
    monkeypatch.setenv("OUTPUT_DIR", "/srv/zotero-rag")
    assert server.data_dir() == "/srv/zotero-rag"


def test_answers_cite_their_paper_and_open_it_in_zotero(client, tmp_path):
    FakeRAG.answers = [Answer(text="a", context="a", page_number=2, title="Zotero paper", pdf_hash="z"),
                       Answer(text="b", context="b", page_number=0, title="Uploaded", pdf_hash="u"),
                       Answer(text="c", context="c", page_number=0, title="Old", pdf_hash="old"),
                       Answer(text="d", context="d", page_number=0, title="arXiv paper", pdf_hash="x")]
    FakeRAG.references = {"z": Reference(["Dasigi", "Lo", "Beltagy"], "2021", zotero_key="KEY"),
                          "u": Reference(["Lewis"], "2020"),
                          "x": Reference(["Vaswani"], "2017", arxiv_id="1706.03762v7")}
    answers = events(client.post("/api/ask", json={"question": "q"}))[-1]["result"]["answers"]

    assert [(a["cite"], a["curated"], a["zotero"]) for a in answers] == [
        ("Dasigi et al., 2021", True, "zotero://open-pdf/library/items/KEY?page=3"),
        ("Lewis, 2020", False, None),
        ("", False, None),
        ("Vaswani, 2017", True, None)]


def test_the_log_rotates_in_the_data_folder_and_only_warnings_reach_the_terminal(tmp_path, capsys):
    import logging
    from logging.handlers import RotatingFileHandler

    root = logging.getLogger()
    root.addHandler(logging.StreamHandler())  # as the GROBID client does when imported
    server.configure_logging(tmp_path / "logs")
    server.configure_logging(tmp_path / "logs")  # a second start in the same process
    ours = [h for h in root.handlers if h.get_name() in server.LOG_HANDLERS]
    try:
        assert sorted(h.get_name() for h in ours) == sorted(server.LOG_HANDLERS)
        [file] = [h for h in ours if isinstance(h, RotatingFileHandler)]
        logging.getLogger("pipeline").info("indexed 3 PDFs")
        logging.getLogger("pipeline").warning("GROBID is slow")
        file.flush()
        log, terminal = (tmp_path / "logs" / "app.log").read_text(), capsys.readouterr().err
        assert "indexed 3 PDFs" in log and "GROBID is slow" in log
        assert "indexed 3 PDFs" not in terminal and terminal.count("GROBID is slow") == 1
        assert (file.maxBytes, file.backupCount) == (10_000_000, 1)
    finally:
        for handler in ours:
            root.removeHandler(handler)
            handler.close()


def test_a_computer_without_zotero_is_told_so(client, monkeypatch):
    def missing(folder):
        raise ValueError("no folder")

    monkeypatch.setattr(server, "ZoteroDatabase", missing)
    for answer in (client.get("/api/zotero/papers"), client.post("/api/index/zotero", json={"ids": ["library/A"]})):
        assert (answer.status_code, answer.json()["detail"]) == (404, "Zotero was not found on this computer.")
