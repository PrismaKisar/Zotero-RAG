"""Papers from arXiv: the id in a pasted link, search, metadata and PDFs.

arXiv is contacted by ``lookup``, ``search`` and ``download`` alone, at addresses
built from the ids or the words: a pasted link is never fetched. Whoever calls them,
there is one connection at a time, and a pause between requests, as arXiv asks.
"""

import re
import threading
import time
import unicodedata
import xml.etree.ElementTree as ET
from dataclasses import dataclass

import requests

from zotero_rag.models import Reference

API = "https://export.arxiv.org/api/query"
PDF = "https://arxiv.org/pdf/"
ATOM = {"atom": "http://www.w3.org/2005/Atom", "opensearch": "http://a9.com/-/spec/opensearch/1.1/"}

PAUSE = 3  # seconds between requests: the API's terms of use
TIMEOUT = (5, 30)  # seconds to connect, and without receiving anything
API_SECONDS = 30  # for a whole answer, however slowly it trickles in
PDF_SECONDS = 180  # a 20 MB paper at 1 Mbit/s
MAX_MB = 100
RESULTS = 10  # of a search

# The page has the same pattern (ARXIV in web/index.html), to tell a link from a question.
LINK = re.compile(
    r"(?:(?:https?://)?(?:(?:www\.|export\.)?arxiv\.org/(?:abs|pdf|html)/|doi\.org/10\.48550/arxiv\.)|arxiv: ?)?"
    r"((?:\d{4}\.\d{4,5}|[a-z-]+(?:\.[a-z]{2})?/\d{7})(?:v\d+)?)(?:\.pdf)?/?(?:[?#]\S*)?",
    re.IGNORECASE | re.ASCII)

PARTICLES = {"al", "ap", "ben", "bin", "da", "dal", "de", "degli", "del", "della", "den", "der", "di", "dos", "du",
             "el", "het", "la", "le", "lo", "san", "st", "ten", "ter", "van", "vande", "vander", "von", "zu", "zum", "zur"}
SUFFIXES = {"jr", "jr.", "sr", "sr.", "ii", "iii", "iv"}
GROUP = re.compile(r"\b(collaboration|consortium|team|group|project)\b", re.IGNORECASE)

FUNCTION_WORDS = {
    "a", "about", "after", "against", "all", "also", "am", "an", "and", "any", "are", "as", "at", "be", "been",
    "before", "being", "between", "both", "but", "by", "can", "could", "did", "do", "does", "during", "each",
    "for", "from", "had", "has", "have", "how", "i", "if", "in", "into", "is", "it", "its", "may", "might",
    "more", "most", "must", "no", "nor", "not", "of", "on", "only", "or", "other", "our", "over", "s", "same",
    "should", "so", "some", "such", "t", "than", "that", "the", "their", "them", "then", "there", "these",
    "they", "this", "those", "through", "to", "under", "up", "via", "was", "we", "were", "what", "when",
    "where", "whether", "which", "while", "who", "whom", "whose", "why", "will", "with", "within", "without",
    "would", "you", "your"}

_lock = threading.Lock()
_last_request = float("-inf")


@dataclass
class Paper:
    """A paper as arXiv describes it."""
    title: str
    abstract: str
    reference: Reference


class ArxivError(Exception):
    """Why arXiv gave no paper, worded for the page."""


class ArxivDown(ArxivError):
    """arXiv refuses, is too slow or cannot be reached: asking for another paper would only insist."""


_searched: dict[str, Paper] = {}  # by id: what searches returned, so that adding it asks nothing more
UNREADABLE = "arXiv sent an answer that Glisk cannot read. Try again later."


def arxiv_id(text: str) -> str | None:
    """The id in a link, DOI, "arXiv:..." or bare id; None if the text is anything else."""
    match = LINK.fullmatch(text.strip())
    # The API knows math/0309136 and not math.GT/0309136, its form with the subject class.
    return re.sub(r"\.[a-z]{2}/", "/", match[1].lower()) if match else None


def unversioned(paper_id: str) -> str:
    """The id of the paper whatever its version."""
    return re.sub(r"v\d+$", "", paper_id)


def surname(name: str) -> str:
    """The surname in a display name, with its particles: "van der Maaten". A group keeps its whole name."""
    words = name.split()
    if GROUP.search(name):
        return " ".join(words)
    while len(words) > 1 and words[-1].lower() in SUFFIXES:
        words.pop()
    start = len(words) - 1
    while start > 1 and words[start - 1].lower() in PARTICLES:
        start -= 1
    return " ".join(words[max(start, 0):])


def _get(url: str, seconds: float, params: dict | None = None) -> bytes | None:
    """The answer's body: None if arXiv has no such thing, empty if it was cut short.

    ``seconds`` bounds the whole answer. A timer ends it, as a read waits for as
    long as some bytes keep coming.
    """
    global _last_request
    with _lock:
        time.sleep(max(0, _last_request + PAUSE - time.monotonic()))
        started = time.monotonic()
        try:
            with requests.get(url, params=params, headers={"User-Agent": "Glisk"}, timeout=TIMEOUT,
                              stream=True, allow_redirects=False) as response:
                if response.status_code in (400, 404):
                    return None
                if response.status_code in (429, 503):
                    raise ArxivDown("arXiv is refusing requests for now. Try again in a few minutes.")
                if response.status_code != 200:
                    raise ArxivError(f"arXiv answered with an error ({response.status_code}). Try again later.")
                parts, size = [], 0  # joined at the end: macOS keeps the memory of a buffer that grows
                timer = threading.Timer(started + seconds - time.monotonic(), response.raw.shutdown)
                timer.start()
                try:
                    for part in response.iter_content(1 << 16):
                        parts.append(part)
                        size += len(part)
                        if size > MAX_MB * 1_000_000:
                            raise ArxivError(f"arXiv sent more than {MAX_MB} MB, too much for Glisk.")
                except (requests.RequestException, ValueError):  # ValueError: a TLS read on a socket shut down
                    parts = []
                finally:
                    timer.cancel()
                if time.monotonic() - started >= seconds:
                    raise requests.Timeout
                return b"".join(parts)
        except requests.Timeout:
            raise ArxivDown("arXiv took too long to answer. Try again later.") from None
        except requests.RequestException:
            raise ArxivDown("Could not reach arXiv. Check your internet connection and try again.") from None
        finally:
            _last_request = time.monotonic()


def _feed(params: dict) -> ET.Element | None:
    """The API's answer; None if it does not know what it was asked for."""
    body = _get(API, API_SECONDS, params)
    if body is None:
        return None
    try:
        feed = ET.fromstring(body) if b"<!DOCTYPE" not in body else None  # arXiv sends none: no entities to expand
    except ET.ParseError:
        feed = None
    if feed is None or feed.tag != f"{{{ATOM['atom']}}}feed":
        raise ArxivError(UNREADABLE)
    return feed


def _papers(feed: ET.Element) -> list[Paper]:
    papers = []
    for entry in feed.findall("atom:entry", ATOM):
        field = lambda name, entry=entry: " ".join(entry.findtext(f"atom:{name}", "", ATOM).split())
        paper_id = arxiv_id(field("id"))
        if paper_id:  # an error is an entry too
            authors = [surname(name.text or "") for name in entry.findall("atom:author/atom:name", ATOM)]
            # "published" is the first version's date, "updated" this one's
            papers.append(Paper(field("title"), field("summary"),
                                Reference(authors, field("published")[:4] or None, arxiv_id=paper_id)))
    return papers


def lookup(paper_ids: list[str]) -> list[Paper | None]:
    """The papers with these ids, 10 at most, in one request at most; None for one arXiv does not have."""
    unknown = [paper_id for paper_id in paper_ids if paper_id not in _searched]
    feed = _feed({"id_list": ",".join(unknown)}) if unknown else None
    found = {} if feed is None else {unversioned(paper.reference.arxiv_id): paper for paper in _papers(feed)}
    return [_searched.get(paper_id) or found.get(unversioned(paper_id)) for paper_id in paper_ids]


def _query(search_query: str) -> tuple[int, list[Paper]]:
    """How many papers match, and the 10 most relevant."""
    feed = _feed({"search_query": search_query, "max_results": RESULTS})
    total = feed.findtext("opensearch:totalResults", None, ATOM) if feed is not None else None
    papers = _papers(feed) if total else []
    if not total or (int(total) and not papers):  # not to be taken for no results
        raise ArxivError(UNREADABLE)
    _searched.update((paper.reference.arxiv_id, paper) for paper in papers)
    return int(total), papers


def search(topic: str) -> tuple[int, list[Paper]]:
    """How many papers match the topic, and the 10 most relevant.

    Those with the topic in their title come first: a known title is found that way
    alone. Only if they are fewer than 10, those with all of its words anywhere
    follow; arXiv finds nothing for a function word. Quotes, brackets and operators
    never reach arXiv's syntax.
    """
    words = re.findall(r"\w+", unicodedata.normalize("NFC", topic.lower()))  # an accent may come apart
    if not words:
        return 0, []
    total, papers = _query(f'ti:"{" ".join(words)}"')
    keywords = [word for word in dict.fromkeys(words) if word not in FUNCTION_WORDS]
    if len(papers) < RESULTS and keywords:
        matching, more = _query(" AND ".join(f"all:{word}" for word in keywords))
        known = {unversioned(paper.reference.arxiv_id) for paper in papers}
        papers += [paper for paper in more if unversioned(paper.reference.arxiv_id) not in known]
        total = max(total, matching, len(papers))
    return total, papers[:RESULTS]


def download(paper_id: str) -> bytes:
    """The paper's PDF."""
    pdf = _get(PDF + paper_id, PDF_SECONDS)
    if pdf is None:
        raise ArxivError("arXiv has no PDF for this paper.")
    if not pdf.startswith(b"%PDF-"):
        raise ArxivError("arXiv did not send a complete PDF. Try again later.")
    return pdf
