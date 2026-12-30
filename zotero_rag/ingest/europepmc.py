"""Open-access papers from Europe PMC: search, metadata and PDFs.

Europe PMC describes the papers. Their PDFs come from PubMed Central's public archive,
as Europe PMC's own site turns programs away. ``search`` leaves out the few papers the
archive has no PDF of. Addresses are built from the words or the ids alone.
"""

import html
import json
import re
from concurrent.futures import ThreadPoolExecutor

from zotero_rag.ingest import online
from zotero_rag.ingest.online import RESULTS, Paper, Service, SourceError, topic_words
from zotero_rag.models import Reference

API = "https://www.ebi.ac.uk/europepmc/webservices/rest/search"
ARCHIVE = "https://pmc-oa-opendata.s3.amazonaws.com/"

EUROPE_PMC = Service("Europe PMC", pause=1)  # Glisk's own: no published limit was found
AT_ONCE = 4  # far below what the archive's host, Amazon S3, documents: thousands of requests a second
PUBMED_CENTRAL = Service("PubMed Central", pause=0, at_once=AT_ONCE)

OPEN = "OPEN_ACCESS:y AND HAS_PDF:y AND IN_PMC:y"
BLOCK = re.compile(r"</?(?:h\d|p|br)\b[^<>]*>", re.IGNORECASE)
TAG = re.compile(r"</?[a-z][\w:-]*(?:\s+[\w:-]+=(?:\"[^\"]*\"|'[^']*'))*\s*/?>", re.IGNORECASE)  # not "p < 0.05"

_searched: dict[str, Paper] = {}  # by id: what searches returned, so that adding it asks nothing more
_pdfs: dict[str, str] = {}  # by id: where the archive keeps the PDF
UNREADABLE = "Europe PMC sent an answer that Glisk cannot read. Try again later."


def _text(marked_up: str) -> str:
    """One line of plain text: titles come with escaped tags, abstracts with headings."""
    return " ".join(TAG.sub("", BLOCK.sub(" ", html.unescape(marked_up))).split())


def _paper(result: dict) -> Paper:
    people = (result.get("authorList") or {}).get("author", [])
    authors = [person.get("lastName") or person.get("collectiveName") or person.get("fullName") for person in people]
    return Paper(_text(result["title"]).removesuffix("."), _text(result.get("abstractText") or ""),
                 Reference([author for author in authors if author], result.get("pubYear"), pmcid=result["pmcid"]))


def _query(query: str) -> tuple[int, list[Paper]]:
    """How many open papers match, and the first 10 in Europe PMC's order."""
    body = EUROPE_PMC.get(API, online.API_SECONDS, {
        "query": f"({query}) AND {OPEN}", "format": "json", "resultType": "core", "pageSize": RESULTS})
    try:
        answer = json.loads(body or b"")
        total, results = int(answer["hitCount"]), answer["resultList"]["result"]
        papers = [_paper(result) for result in results
                  if re.fullmatch("PMC[0-9]+", result.get("pmcid") or "") and result.get("title")]
    except (ValueError, KeyError, TypeError, AttributeError):
        raise SourceError(UNREADABLE) from None
    if total and not papers:  # not to be taken for no results
        raise SourceError(UNREADABLE)
    return total, papers


def _pdf(pmcid: str) -> str | None:
    """Where the archive keeps the PDF of the paper's highest version; None if it has none."""
    if pmcid not in _pdfs:
        listing = PUBMED_CENTRAL.get(ARCHIVE, online.API_SECONDS, {"list-type": 2, "prefix": f"{pmcid}."}) or b""
        if b"<ListBucketResult" not in listing:
            raise SourceError("PubMed Central sent an answer that Glisk cannot read. Try again later.")
        versions = re.findall(rf"<Key>{pmcid}\.(\d+)/{pmcid}\.\1\.pdf</Key>".encode(), listing)
        if not versions:
            return None
        name = f"{pmcid}.{max(map(int, versions))}"
        _pdfs[pmcid] = f"{name}/{name}.pdf"
    return _pdfs[pmcid]


def _queries(text: str, by_author: bool) -> list[str]:
    """What to ask Europe PMC for a DOI, an author's name or a topic, one query after the other.

    For a topic, first those with the topic in their title; while they are fewer than 10, those with
    all of its words in the title, then in title and abstract. In the full text, loose
    words match almost anything. Nothing typed reaches Europe PMC's syntax.
    """
    if paper_doi := online.doi(text):
        return [f'DOI:"{paper_doi}"']
    words, keywords = topic_words(text)
    if not words:
        return []
    if by_author:  # initials go together there: "Walker MP"
        return [f'AUTH:"{" ".join(topic_words(text.replace(".", ""))[0])}"']
    everywhere = lambda field: " AND ".join(f'{field}:"{word}"' for word in keywords)
    return [f'TITLE:"{" ".join(words)}"', *([everywhere("TITLE"), everywhere("TITLE_ABS")] if keywords else [])]


def search(text: str, by_author: bool = False) -> tuple[int, list[Paper]]:
    """How many open papers match, and the first 10 in Europe PMC's order, less those without a PDF.

    A paper whose PDF could not be checked is left out too; it is an error only if none is left.
    """
    total, papers = 0, {}
    for query in dict.fromkeys(_queries(text, by_author)):
        matching, more = _query(query)
        total = max(total, matching)
        for paper in more:
            papers.setdefault(paper.reference.pmcid, paper)
        if len(papers) >= RESULTS:
            break

    failures = []

    def available(pmcid):
        if len(failures) >= AT_ONCE:  # the archive is down: the checks left would only insist
            return False
        try:
            return _pdf(pmcid) is not None
        except SourceError as e:
            failures.append(e)
            return False

    first = list(papers)[:RESULTS]
    with ThreadPoolExecutor(AT_ONCE) as pool:
        found = {pmcid: papers[pmcid] for pmcid, kept in zip(first, pool.map(available, first), strict=True) if kept}
    if failures and not found:
        raise failures[0]
    _searched.update(found)
    return total, list(found.values())


def lookup(pmcids: list[str]) -> list[Paper | None]:
    """The papers with these ids, 10 at most, in one request at most; None for one that is not there, or not open."""
    unknown = [pmcid for pmcid in pmcids if pmcid not in _searched]
    papers = _query(" OR ".join(f"PMCID:{pmcid}" for pmcid in unknown))[1] if unknown else []
    found = {paper.reference.pmcid: paper for paper in papers} | _searched
    return [found.get(pmcid) for pmcid in pmcids]


def download(pmcid: str) -> bytes:
    """The paper's PDF."""
    path = _pdf(pmcid)
    if path is None:
        raise SourceError("PubMed Central has no PDF for this paper.")
    return PUBMED_CENTRAL.pdf(ARCHIVE + path)
