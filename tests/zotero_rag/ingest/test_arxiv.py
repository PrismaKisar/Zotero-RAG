"""arXiv, against a local server that plays its part: nothing here reaches the network."""

import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlsplit

import pytest

from zotero_rag.ingest import arxiv
from zotero_rag.models import Reference

ENTRY = """<entry><id>http://arxiv.org/abs/2005.11401v4</id>
<title>Retrieval-Augmented Generation for
  Knowledge-Intensive   NLP Tasks</title>
<summary>  Large pre-trained language models
have been shown to store factual knowledge.</summary>
<updated>2021-04-12T15:42:18Z</updated><published>2020-05-22T21:34:34Z</published>
<author><name>Patrick Lewis</name></author><author><name>Laurens van der  Maaten</name></author></entry>"""


def feed(entries="", total=None):
    total = entries.count("<entry>") if total is None else total
    return (f'<?xml version="1.0"?><feed xmlns="http://www.w3.org/2005/Atom" '
            f'xmlns:o="http://a9.com/-/spec/opensearch/1.1/"><o:totalResults>{total}</o:totalResults>'
            f'{entries}</feed>').encode()


def entries(*ids):
    return "".join(ENTRY.replace("2005.11401v4", paper_id) for paper_id in ids)


@pytest.fixture
def server(monkeypatch):
    """Answers every request with ``reply``: status, body, extra headers, or with the
    next of ``replies`` if there are any; if ``trickle`` has headers, with those and a body that
    comes a byte at a time. Keeps the requests it got."""
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            http.requests.append((self.path, dict(self.headers), time.monotonic()))
            if http.trickle is not None:
                return self.trickle(http.trickle)
            status, body, headers = http.replies.pop(0) if http.replies else http.reply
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
    http.requests, http.replies, http.reply = [], [], (200, feed(ENTRY), {})
    http.trickle, http.stalled = None, threading.Event()
    threading.Thread(target=http.serve_forever, args=(0.01,), daemon=True).start()
    address = f"http://127.0.0.1:{http.server_port}"
    monkeypatch.setattr(arxiv, "API", f"{address}/api/query")
    monkeypatch.setattr(arxiv, "PDF", f"{address}/pdf/")
    monkeypatch.setattr(arxiv, "PAUSE", 0)
    monkeypatch.setattr(arxiv, "_searched", {})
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


def test_a_paper_has_the_first_version_s_year_and_one_line_of_title(server):
    assert arxiv.lookup(["2005.11401"]) == [arxiv.Paper(
        "Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks",
        "Large pre-trained language models have been shown to store factual knowledge.",
        Reference(["Lewis", "van der Maaten"], "2020", arxiv_id="2005.11401v4"))]
    [(path, headers, _)] = server.requests
    assert path == "/api/query?id_list=2005.11401"
    assert headers["User-Agent"] == "Glisk"
    assert set(headers) == {"Host", "User-Agent", "Accept-Encoding", "Accept", "Connection"}


def test_several_papers_take_one_request_and_keep_their_order(server):
    server.reply = (200, feed(entries("2105.03011v2", "2005.11401v4")), {})
    found = arxiv.lookup(["2005.11401", "2601.99999", "2105.03011v1"])
    assert [paper and paper.reference.arxiv_id for paper in found] == ["2005.11401v4", None, "2105.03011v2"]
    assert len(server.requests) == 1


@pytest.mark.parametrize("paper_id", ["2005.11401v1", "hep-th/9901001"])
def test_the_pdf_is_the_version_named(server, paper_id):
    server.reply = (200, b"%PDF-1.5 paper", {})
    assert arxiv.download(paper_id) == b"%PDF-1.5 paper"
    assert [path for path, *_ in server.requests] == [f"/pdf/{paper_id}"]


@pytest.mark.parametrize("reply", [(200, feed(), {}), (200, feed(entries("1706.03762v7")), {}), (400, feed(), {})])
def test_a_paper_arxiv_does_not_have_is_none(server, reply):
    server.reply = reply
    assert arxiv.lookup(["2005.11401"]) == [None]


BUSY = "refusing requests"


@pytest.mark.parametrize("reply, message", [
    ((429, b"", {}), BUSY),
    ((503, b"", {}), BUSY),
    ((500, b"", {}), "error \\(500\\)"),
    ((301, b"", {"Location": "https://evil.example/"}), "error \\(301\\)"),
    ((200, b"<html>", {}), "cannot read"),
    ((200, b"<html/>", {}), "cannot read"),
    ((200, b"<!DOCTYPE feed>" + feed(ENTRY).split(b"?>")[1], {}), "cannot read"),
])
def test_no_metadata_is_an_error_that_says_why(server, reply, message):
    server.reply = reply
    with pytest.raises(arxiv.ArxivError, match=message):
        arxiv.lookup(["2005.11401"])
    assert len(server.requests) == 1  # no retry, no redirect followed


INCOMPLETE = "did not send a complete PDF"


@pytest.mark.parametrize("reply, message", [
    ((404, b"<html>", {}), "no PDF for this paper"),
    ((429, b"", {}), BUSY),
    ((200, b"<html>", {}), INCOMPLETE),
    ((200, b"%PDF-1.5 cut", {"Content-Length": 1000}), INCOMPLETE),
])
def test_no_pdf_is_an_error_that_says_why(server, reply, message, monkeypatch):
    monkeypatch.setattr(arxiv, "TIMEOUT", (1, 0.2))
    server.reply = reply
    with pytest.raises(arxiv.ArxivError, match=message) as error:
        arxiv.download("2005.11401v4")
    assert isinstance(error.value, arxiv.ArxivDown) == (message == BUSY)  # not worth asking for other papers
    assert len(server.requests) == 1


def test_a_pdf_too_large_is_given_up(server, monkeypatch):
    server.reply = (200, b"%PDF-" + b"x" * 5000, {})
    monkeypatch.setattr(arxiv, "MAX_MB", 0.001)
    with pytest.raises(arxiv.ArxivError, match="too much"):
        arxiv.download("2005.11401")


@pytest.mark.parametrize("headers", [{"Content-Length": 1000}, {}])  # without: its end looks like a complete answer
def test_an_answer_that_trickles_in_is_given_up_on_time(server, monkeypatch, headers):
    server.trickle = headers
    monkeypatch.setattr(arxiv, "API_SECONDS", 0.5)
    monkeypatch.setattr(arxiv, "PDF_SECONDS", 0.5)
    for ask in (lambda: arxiv.lookup(["2005.11401"]), lambda: arxiv.download("2005.11401")):
        started = time.monotonic()
        with pytest.raises(arxiv.ArxivDown, match="took too long"):
            ask()
        assert time.monotonic() - started < 1


def test_offline_and_a_silent_arxiv_are_told_apart(server, monkeypatch):
    # A listening socket nobody serves accepts the connection and never answers.
    with ThreadingHTTPServer(("127.0.0.1", 0), BaseHTTPRequestHandler) as silent:
        monkeypatch.setattr(arxiv, "API", f"http://127.0.0.1:{silent.server_port}/")
        monkeypatch.setattr(arxiv, "TIMEOUT", (1, 0.2))
        with pytest.raises(arxiv.ArxivDown, match="took too long"):
            arxiv.lookup(["2005.11401"])
    with pytest.raises(arxiv.ArxivDown, match="Could not reach arXiv"):
        arxiv.lookup(["2005.11401"])


def queries(server):
    return [parse_qs(urlsplit(path).query)["search_query"][0] for path, *_ in server.requests]


TEN = [f"2005.0000{i}v1" for i in range(10)]


def test_a_search_asks_for_the_topic_in_the_title(server):
    server.reply = (200, feed(entries(*TEN), total=9318), {})
    total, papers = arxiv.search("Retrieval-augmented  generation")
    assert (total, [paper.reference.arxiv_id for paper in papers]) == (9318, TEN)
    assert queries(server) == ['ti:"retrieval augmented generation"']
    assert "max_results=10" in server.requests[0][0]


def test_a_paper_found_by_a_search_is_not_looked_up_again(server):
    server.reply = (200, feed(entries(*TEN)), {})
    _, papers = arxiv.search("graphs")
    assert arxiv.lookup(TEN[:2]) == papers[:2]
    assert len(server.requests) == 1
    server.reply = (200, feed(entries("2105.03011v1")), {})
    assert [paper.reference.arxiv_id for paper in arxiv.lookup([TEN[0], "2105.03011"])] == [TEN[0], "2105.03011v1"]
    assert server.requests[1][0] == "/api/query?id_list=2105.03011"


def test_a_search_with_few_titles_is_completed_with_its_keywords(server):
    server.replies = [(200, feed(entries("2005.00003v1")), {}), (200, feed(entries(*TEN), total=535), {})]
    total, papers = arxiv.search("How to evaluate the retrieval of retrieval")
    assert queries(server) == ['ti:"how to evaluate the retrieval of retrieval"', "all:evaluate AND all:retrieval"]
    assert total == 535
    assert [paper.reference.arxiv_id for paper in papers] == ["2005.00003v1", *TEN[:3], *TEN[4:]]


@pytest.mark.parametrize("topic, expected", [
    ('graphs" OR all:x', ['ti:"graphs or all x"', "all:graphs AND all:x"]),
    ("(a:b) & NOT c", ['ti:"a b not c"', "all:b AND all:c"]),
    ("Schrödinger", ['ti:"schrödinger"', "all:schrödinger"]),
    ("Schro\u0308dinger", ['ti:"schrödinger"', "all:schrödinger"]),  # the accent apart, as in macOS file names
    ("to be or not to be", ['ti:"to be or not to be"']),
    ("  ?! ", []),
])
def test_nothing_typed_reaches_arxiv_s_syntax(server, topic, expected):
    server.reply = (200, feed(), {})
    assert arxiv.search(topic) == (0, [])
    assert queries(server) == expected


@pytest.mark.parametrize("reply, message", [
    ((503, b"", {}), BUSY), ((400, feed(), {}), "cannot read"), ((200, b"<html/>", {}), "cannot read"),
    ((200, feed(total=9318), {}), "cannot read"),
])
def test_an_outage_is_not_a_search_without_results(server, reply, message):
    server.reply = reply
    with pytest.raises(arxiv.ArxivError, match=message):
        arxiv.search("graphs")


def test_requests_are_one_at_a_time_whoever_asks(server, monkeypatch):
    monkeypatch.setattr(arxiv, "PAUSE", 0.2)
    server.reply = (200, feed(entries(*TEN)), {})
    threads = [threading.Thread(target=arxiv.search, args=("graphs",)) for _ in range(3)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    first, second, third = [at for *_, at in server.requests]
    assert min(second - first, third - second) >= 0.2


def test_requests_are_spaced_even_after_a_failure(server, monkeypatch):
    monkeypatch.setattr(arxiv, "PAUSE", 0.3)
    server.reply = (503, b"", {})
    for _ in range(3):
        with pytest.raises(arxiv.ArxivError):
            arxiv.lookup(["2005.11401"])
    first, second, third = [at for *_, at in server.requests]
    assert min(second - first, third - second) >= 0.3


def test_the_waits_respect_arxiv_s_terms_and_end_within_a_minute():
    assert arxiv.PAUSE >= 3
    assert arxiv.PAUSE + sum(arxiv.TIMEOUT) < 60
    assert arxiv.PAUSE + arxiv.TIMEOUT[0] + arxiv.API_SECONDS < 60
