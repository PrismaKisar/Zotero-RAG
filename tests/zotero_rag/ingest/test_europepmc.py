"""Europe PMC and PubMed Central's archive, against a local server that plays both."""

import json
import threading
import time
from urllib.parse import parse_qs, urlsplit

import pytest

from zotero_rag.ingest import europepmc, online
from zotero_rag.models import Reference

RESULT = {
    "pmcid": "PMC8371605", "pubYear": "2021",
    "title": "Highly accurate  prediction of &lt;i&gt;E. coli&lt;/i&gt; proteins &amp; more.",
    "abstractText": "<h4>Background</h4>CO<sub>2</sub> rose (p < 0.05, n > 3).<h4>Results</h4>It <i>works</i>.",
    "authorList": {"author": [{"fullName": "van der Berg J", "lastName": "van der Berg"},
                              {"collectiveName": "ECDC"}, {"fullName": "Plato"}, {}]}}


def answer(*pmcids, total=None):
    results = [RESULT | {"pmcid": pmcid} for pmcid in pmcids]
    return 200, json.dumps({"hitCount": len(results) if total is None else total,
                            "resultList": {"result": results}}).encode(), {}


def listing(*keys):
    return 200, f"<ListBucketResult>{''.join(f'<Key>{key}</Key>' for key in keys)}</ListBucketResult>".encode(), {}


def archive(server, **replies):
    """The archive answers each paper's check with its reply: by default, that it has the PDF."""
    def check(path):
        prefix = parse_qs(urlsplit(path).query).get("prefix")
        if prefix:
            pmcid = prefix[0].removesuffix(".")
            return replies.get(pmcid, kept(pmcid))
    server.by_path = check


def kept(pmcid, version=1):
    """The archive's listing of a paper that has its PDF."""
    return listing(f"{pmcid}.{version}/{pmcid}.{version}.pdf")


TEN = [f"PMC{i}" for i in range(10, 20)]


@pytest.fixture
def server(web, monkeypatch):
    monkeypatch.setattr(europepmc, "API", f"{web.address}/search")
    monkeypatch.setattr(europepmc, "ARCHIVE", f"{web.address}/archive/")
    monkeypatch.setattr(europepmc.EUROPE_PMC, "pause", 0)
    monkeypatch.setattr(europepmc, "_searched", {})
    monkeypatch.setattr(europepmc, "_pdfs", {})
    return web


def queries(server):
    return [parse_qs(urlsplit(path).query)["query"][0].removesuffix(f" AND {europepmc.OPEN}")
            for path, *_ in server.requests if path.startswith("/search")]


def ids(papers):
    return [paper and paper.reference.pmcid for paper in papers]


def test_only_fixed_https_hosts_are_contacted_at_a_modest_pace():
    assert europepmc.API.startswith("https://www.ebi.ac.uk/europepmc/")
    assert europepmc.ARCHIVE == "https://pmc-oa-opendata.s3.amazonaws.com/"
    assert europepmc.EUROPE_PMC.pause >= 1
    assert europepmc.AT_ONCE <= 4


def test_a_paper_is_plain_text_without_the_title_s_full_stop(server):
    server.reply = answer("PMC8371605")
    assert europepmc.lookup(["PMC8371605"]) == [online.Paper(
        "Highly accurate prediction of E. coli proteins & more",
        "Background CO2 rose (p < 0.05, n > 3). Results It works.",
        Reference(["van der Berg", "ECDC", "Plato"], "2021", pmcid="PMC8371605"))]
    [(_, headers, _)] = server.requests
    assert headers["User-Agent"] == "Glisk"
    assert set(headers) == {"Host", "User-Agent", "Accept-Encoding", "Accept", "Connection"}
    assert queries(server) == ["(PMCID:PMC8371605)"]


def test_a_paper_without_abstract_authors_or_year_is_still_a_paper(server):
    bare = {"pmcid": "PMC1", "title": "What is sleep?"}
    server.reply = (200, json.dumps({"hitCount": 1, "resultList": {"result": [bare]}}).encode(), {})
    assert europepmc.lookup(["PMC1"]) == [online.Paper("What is sleep?", "", Reference([], None, pmcid="PMC1"))]


def test_a_known_title_is_found_by_its_words_in_order(server):
    archive(server)
    server.reply = answer(*TEN, total=74)
    total, papers = europepmc.search("The hallmarks of aging")
    assert (total, ids(papers)) == (74, TEN)
    assert queries(server) == ['(TITLE:"the hallmarks of aging")']
    assert "OPEN_ACCESS:y AND HAS_PDF:y AND IN_PMC:y" in parse_qs(urlsplit(server.requests[0][0]).query)["query"][0]


def test_a_search_with_few_titles_goes_on_to_the_words_that_matter(server):
    archive(server)
    server.replies = [answer(), answer("PMC11"), answer(*TEN, total=336)]
    total, papers = europepmc.search("How does diet change?")
    assert queries(server) == ['(TITLE:"how does diet change")', '(TITLE:"diet" AND TITLE:"change")',
                               '(TITLE_ABS:"diet" AND TITLE_ABS:"change")']
    assert (total, ids(papers)) == (336, ["PMC11", "PMC10", *TEN[2:]])


@pytest.mark.parametrize("topic, expected", [
    ('x" OR SRC:MED', ['(TITLE:"x or src med")', '(TITLE:"x" AND TITLE:"src" AND TITLE:"med")',
                       '(TITLE_ABS:"x" AND TITLE_ABS:"src" AND TITLE_ABS:"med")']),
    ("sleep", ['(TITLE:"sleep")', '(TITLE_ABS:"sleep")']),
    ("to be", ['(TITLE:"to be")']),
    (" ?!( ", []),
])
def test_nothing_typed_reaches_europe_pmc_s_syntax(server, topic, expected):
    server.reply = answer()
    assert europepmc.search(topic) == (0, [])
    assert queries(server) == expected


@pytest.mark.parametrize("text, by_author, expected", [
    ("doi: 10.1371/journal.pone.0000308", False, '(DOI:"10.1371/journal.pone.0000308")'),
    ("http://dx.doi.org/10.1016/S0140-6736(20)30183-5", True, '(DOI:"10.1016/S0140-6736(20)30183-5")'),
    ("Walker, M.P.", True, '(AUTH:"walker mp")'),
    ('Sato" OR SRC:MED', True, '(AUTH:"sato or src med")'),
    ('10.1371/x" OR SRC:MED', True, '(AUTH:"101371 x or src med")'),
])
def test_a_doi_or_an_author_takes_one_search(server, text, by_author, expected):
    archive(server)
    server.reply = answer("PMC11")
    assert ids(europepmc.search(text, by_author)[1]) == ["PMC11"]
    assert queries(server) == [expected]


def test_a_paper_whose_pdf_the_archive_lacks_is_not_shown(server):
    archive(server, PMC11=listing(), PMC12=listing("PMC12.1/PMC12.1.xml", "PMC12.1/extra.pdf"))
    server.reply = answer(*TEN)
    assert ids(europepmc.search("sleep")[1]) == ["PMC10", *TEN[3:]]


def test_what_a_search_found_is_added_with_one_request_the_pdf_s(server):
    archive(server, PMC10=listing("PMC10.9/PMC10.9.pdf", "PMC10.10/PMC10.10.pdf", "PMC10.11/PMC10.11.xml"))
    server.reply = answer(*TEN)
    papers = europepmc.search("sleep")[1]
    server.requests.clear()
    server.reply = (200, b"%PDF-1.5 paper", {})
    assert europepmc.lookup(["PMC11", "PMC10"]) == [papers[1], papers[0]]
    assert europepmc.download("PMC10") == b"%PDF-1.5 paper"
    assert [path for path, *_ in server.requests] == ["/archive/PMC10.10/PMC10.10.pdf"]  # the highest version with a PDF


def test_after_a_restart_papers_are_looked_up_together(server):
    server.replies = [answer("PMC12", "PMC10"), kept("PMC10", version=2), (200, b"%PDF-1", {})]
    assert ids(europepmc.lookup(["PMC10", "PMC11", "PMC12"])) == ["PMC10", None, "PMC12"]
    assert queries(server) == ["(PMCID:PMC10 OR PMCID:PMC11 OR PMCID:PMC12)"]
    assert europepmc.download("PMC10") == b"%PDF-1"
    assert "prefix=PMC10." in server.requests[1][0]


@pytest.mark.parametrize("reply, error, message", [
    ((503, b"", {}), online.SourceDown, "Europe PMC is refusing"),
    ((500, b"", {}), online.SourceError, "Europe PMC answered with an error \\(500\\)"),
    ((302, b"", {"Location": "https://evil.example/"}), online.SourceError, "error \\(302\\)"),
    ((400, b"", {}), online.SourceError, "cannot read"),
    ((200, b"<html>", {}), online.SourceError, "cannot read"),
    ((200, b"[]", {}), online.SourceError, "cannot read"),
    ((200, b'{"hitCount": 1, "resultList": {"result": [{"pmcid": "PMC1"}]}}', {}), online.SourceError, "cannot read"),
    (answer(total=394), online.SourceError, "cannot read"),
])
def test_an_outage_is_not_a_search_without_results(server, reply, error, message):
    server.reply = reply
    with pytest.raises(error, match=message):
        europepmc.search("sleep")
    assert len(server.requests) == 1  # no retry, no redirect followed


@pytest.mark.parametrize("replies, message", [
    ([listing()], "PubMed Central has no PDF"),
    ([(503, b"", {})], "PubMed Central is refusing"),
    ([(200, b"<html>", {})], "PubMed Central sent an answer that Glisk cannot read"),
    ([kept("PMC1"), (404, b"", {})], "PubMed Central has no PDF"),
    ([kept("PMC1"), (301, b"", {"Location": "https://evil.example/"})], "error \\(301\\)"),
    ([kept("PMC1"), (200, b"<html>", {})], "did not send a complete PDF"),
])
def test_no_pdf_is_an_error_that_says_why(server, replies, message):
    server.replies = list(replies)
    with pytest.raises(online.SourceError, match=message):
        europepmc.download("PMC1")
    assert len(server.requests) == len(replies)


def test_a_search_gives_ten_papers_at_most(server):
    archive(server)
    server.replies = [answer(*TEN[:5]), answer(*[f"PMC{i}" for i in range(20, 30)])]
    assert ids(europepmc.search("sleep")[1]) == [*TEN[:5], *[f"PMC{i}" for i in range(20, 25)]]


def test_papers_that_match_without_a_pdf_are_told_from_no_match(server):
    archive(server, **{pmcid: listing() for pmcid in TEN})
    server.reply = answer(*TEN, total=394)
    assert europepmc.search("sleep") == (394, [])


def test_one_check_that_fails_leaves_out_that_paper_alone(server):
    archive(server, PMC10=(500, b"", {}), PMC12=(503, b"", {}))
    server.reply = answer(*TEN)
    assert ids(europepmc.search("sleep")[1]) == ["PMC11", *TEN[3:]]


def test_a_result_without_a_title_leaves_out_that_paper_alone(server):
    archive(server)
    results = [RESULT | {"pmcid": "PMC1", "title": None}, {"pmcid": "PMC2"}, RESULT | {"pmcid": "PMC3"}]
    server.reply = (200, json.dumps({"hitCount": 3, "resultList": {"result": results}}).encode(), {})
    assert ids(europepmc.search("sleep")[1]) == ["PMC3"]


def test_an_archive_that_is_down_is_not_a_search_without_results(server):
    archive(server, **{pmcid: (503, b"", {}) for pmcid in TEN})
    server.reply = answer(*TEN)
    with pytest.raises(online.SourceDown, match="PubMed Central is refusing"):
        europepmc.search("sleep")
    checks = len(server.requests) - 1
    assert 4 <= checks < 10  # it does not insist


def test_the_archive_is_asked_a_few_papers_at_a_time(server):
    now, most, count = 0, 0, threading.Lock()

    def check(path):
        nonlocal now, most
        prefix = parse_qs(urlsplit(path).query).get("prefix")
        if prefix:
            with count:
                now += 1
                most = max(most, now)
            time.sleep(0.05)
            with count:
                now -= 1
            return kept(prefix[0].removesuffix("."))
    server.by_path = check
    server.reply = answer(*TEN)
    assert ids(europepmc.search("sleep")[1]) == TEN
    assert 1 < most <= 4
