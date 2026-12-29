"""arXiv, against a local server that plays its part: nothing here reaches the network."""

import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from zotero_rag.ingest import arxiv
from zotero_rag.models import Reference

ENTRY = """<entry><id>http://arxiv.org/abs/2005.11401v4</id>
<title>Retrieval-Augmented Generation for
  Knowledge-Intensive   NLP Tasks</title>
<updated>2021-04-12T15:42:18Z</updated><published>2020-05-22T21:34:34Z</published>
<author><name>Patrick Lewis</name></author><author><name>Laurens van der  Maaten</name></author></entry>"""


def feed(entry=""):
    return f'<?xml version="1.0"?><feed xmlns="http://www.w3.org/2005/Atom">{entry}</feed>'.encode()


@pytest.fixture
def server(monkeypatch):
    """Answers every request with ``reply``: status, body, extra headers; or, if ``trickle`` has
    headers, with those and a body that comes a byte at a time. Keeps the requests it got."""
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            http.requests.append((self.path, dict(self.headers), time.monotonic()))
            if http.trickle is not None:
                return self.trickle(http.trickle)
            status, body, headers = http.reply
            self.send_response(status)
            for name, value in ({"Content-Length": len(body)} | headers).items():
                self.send_header(name, str(value))
            self.end_headers()
            self.wfile.write(body)
            if "Content-Length" in headers:  # more was promised than sent
                self.wfile.flush()
                http.stalled.wait(5)

        def trickle(self, headers):
            self.send_response(200)
            for name, value in headers.items():
                self.send_header(name, str(value))
            self.end_headers()
            self.wfile.write(b"%PDF-")
            for _ in range(100):  # a byte every 0.05 s, for 5 s
                if http.stalled.wait(0.05):
                    return
                try:
                    self.wfile.write(b"x")
                except OSError:
                    return

        def log_message(self, *args):
            pass

    http = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    http.requests, http.reply, http.trickle, http.stalled = [], (200, feed(ENTRY), {}), None, threading.Event()
    threading.Thread(target=http.serve_forever, args=(0.01,), daemon=True).start()
    address = f"http://127.0.0.1:{http.server_port}"
    monkeypatch.setattr(arxiv, "API", f"{address}/api/query")
    monkeypatch.setattr(arxiv, "PDF", f"{address}/pdf/")
    monkeypatch.setattr(arxiv, "PAUSE", 0)
    yield http
    http.stalled.set()
    http.shutdown()
    http.server_close()


@pytest.mark.parametrize("text, expected", [
    ("https://arxiv.org/abs/2005.11401", "2005.11401"),
    ("http://www.arxiv.org/pdf/2005.11401v1", "2005.11401v1"),
    ("https://arxiv.org/pdf/2005.11401v4.pdf", "2005.11401v4"),
    ("https://export.arxiv.org/abs/2005.11401/", "2005.11401"),
    ("arxiv.org/abs/2005.11401?context=cs#comments", "2005.11401"),
    ("https://arxiv.org/html/2411.18583v1", "2411.18583v1"),
    ("https://doi.org/10.48550/arXiv.2005.11401", "2005.11401"),
    ("arXiv:2005.11401", "2005.11401"),
    ("arXiv: 2005.11401", "2005.11401"),
    ("  2005.11401\n", "2005.11401"),
    ("0704.0001", "0704.0001"),
    ("hep-th/9901001", "hep-th/9901001"),
    ("https://arxiv.org/abs/math.GT/0309136v2", "math/0309136v2"),
])
def test_an_id_is_read_from_every_form_of_link(text, expected):
    assert arxiv.arxiv_id(text) == expected


@pytest.mark.parametrize("text", [
    "", "2005.114", "https://arxiv.org/list/cs.CL/recent", "https://evil.example/arxiv.org/abs/2005.11401",
    "https://arxiv.org.evil.example/abs/2005.11401", "https://arxiv.org@evil.example/abs/2005.11401",
    "https://evil.example/?u=arxiv.org/abs/2005.11401", "https://arxiv.org/abs/../../x", "2005.11401&x=1",
    "file:///etc/passwd", "What does arxiv.org/abs/2005.11401 say about memory?", "2005.11401\n1706.03762",
    "２００５.11401",
])
def test_anything_else_is_not_a_link_to_a_paper(text):
    assert arxiv.arxiv_id(text) is None


@pytest.mark.parametrize("name, expected", [
    ("Patrick Lewis", "Lewis"), ("Laurens van der Maaten", "van der Maaten"), ("Plato", "Plato"),
    ("Ludwig von  Mises Jr.", "von Mises"), ("H1 Collaboration", "H1 Collaboration"), ("", ""),
])
def test_the_surname_keeps_its_particles(name, expected):
    assert arxiv.surname(name) == expected


def test_metadata_has_the_first_version_s_year_and_one_line_of_title(server):
    assert arxiv.metadata("2005.11401") == (
        "Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks",
        Reference(["Lewis", "van der Maaten"], "2020", arxiv_id="2005.11401v4"))
    [(path, headers, _)] = server.requests
    assert path == "/api/query?id_list=2005.11401"
    assert headers["User-Agent"] == "Glisk"
    assert set(headers) == {"Host", "User-Agent", "Accept-Encoding", "Accept", "Connection"}


@pytest.mark.parametrize("paper_id", ["2005.11401v1", "hep-th/9901001"])
def test_the_pdf_is_the_version_named(server, paper_id):
    server.reply = (200, b"%PDF-1.5 paper", {})
    assert arxiv.download(paper_id, "RAG") == b"%PDF-1.5 paper"
    assert [path for path, *_ in server.requests] == [f"/pdf/{paper_id}"]


BUSY = "refusing requests"


@pytest.mark.parametrize("reply, message", [
    ((200, feed(), {}), "no paper 2005.11401. Check the link"),
    ((200, feed(ENTRY.replace("2005.11401", "1706.03762")), {}), "no paper"),
    ((400, feed(), {}), "no paper"),
    ((429, b"", {}), BUSY),
    ((503, b"", {}), BUSY),
    ((500, b"", {}), "error \\(500\\)"),
    ((301, b"", {"Location": "https://evil.example/"}), "error \\(301\\)"),
    ((200, b"<html>", {}), "cannot be read"),
    ((200, b"<!DOCTYPE feed>" + feed(ENTRY).split(b"?>")[1], {}), "cannot be read"),
])
def test_no_metadata_is_an_error_that_says_why(server, reply, message):
    server.reply = reply
    with pytest.raises(arxiv.ArxivError, match=message):
        arxiv.metadata("2005.11401")
    assert len(server.requests) == 1  # no retry, no redirect followed


INCOMPLETE = "did not send a complete PDF for “RAG”"


@pytest.mark.parametrize("reply, message", [
    ((404, b"<html>", {}), "no PDF for “RAG”"),
    ((429, b"", {}), BUSY),
    ((200, b"<html>", {}), INCOMPLETE),
    ((200, b"%PDF-1.5 cut", {"Content-Length": 1000}), INCOMPLETE),
])
def test_no_pdf_is_an_error_that_says_why(server, reply, message, monkeypatch):
    monkeypatch.setattr(arxiv, "TIMEOUT", (1, 0.2))
    server.reply = reply
    with pytest.raises(arxiv.ArxivError, match=message):
        arxiv.download("2005.11401v4", "RAG")
    assert len(server.requests) == 1


def test_a_pdf_too_large_is_given_up(server, monkeypatch):
    server.reply = (200, b"%PDF-" + b"x" * 5000, {})
    monkeypatch.setattr(arxiv, "MAX_MB", 0.001)
    with pytest.raises(arxiv.ArxivError, match="too much"):
        arxiv.download("2005.11401", "RAG")


@pytest.mark.parametrize("headers", [{"Content-Length": 1000}, {}])  # without: its end looks like a complete answer
def test_an_answer_that_trickles_in_is_given_up_on_time(server, monkeypatch, headers):
    server.trickle = headers
    monkeypatch.setattr(arxiv, "API_SECONDS", 0.5)
    monkeypatch.setattr(arxiv, "PDF_SECONDS", 0.5)
    for ask in (lambda: arxiv.metadata("2005.11401"), lambda: arxiv.download("2005.11401", "RAG")):
        started = time.monotonic()
        with pytest.raises(arxiv.ArxivError, match="took too long"):
            ask()
        assert time.monotonic() - started < 1


def test_offline_and_a_silent_arxiv_are_told_apart(server, monkeypatch):
    # A listening socket nobody serves accepts the connection and never answers.
    with ThreadingHTTPServer(("127.0.0.1", 0), BaseHTTPRequestHandler) as silent:
        monkeypatch.setattr(arxiv, "API", f"http://127.0.0.1:{silent.server_port}/")
        monkeypatch.setattr(arxiv, "TIMEOUT", (1, 0.2))
        with pytest.raises(arxiv.ArxivError, match="took too long"):
            arxiv.metadata("2005.11401")
    with pytest.raises(arxiv.ArxivError, match="Could not reach arXiv"):
        arxiv.metadata("2005.11401")


def test_requests_are_spaced_even_after_a_failure(server, monkeypatch):
    monkeypatch.setattr(arxiv, "PAUSE", 0.3)
    server.reply = (503, b"", {})
    for _ in range(3):
        with pytest.raises(arxiv.ArxivError):
            arxiv.metadata("2005.11401")
    first, second, third = [at for *_, at in server.requests]
    assert min(second - first, third - second) >= 0.3


def test_the_waits_respect_arxiv_s_terms_and_end_within_a_minute():
    assert arxiv.PAUSE >= 3
    assert arxiv.PAUSE + sum(arxiv.TIMEOUT) < 60
    assert arxiv.PAUSE + arxiv.TIMEOUT[0] + arxiv.API_SECONDS < 60
