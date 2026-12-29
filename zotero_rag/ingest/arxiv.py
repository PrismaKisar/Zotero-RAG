"""One paper from arXiv: its id out of a pasted link, its metadata and its PDF.

arXiv is contacted by ``metadata`` and ``download`` alone, at addresses built from
the id: the pasted text is never fetched. Both are called with the server's one
lock held, so there is one connection at a time, as arXiv asks.
"""

import re
import threading
import time
import xml.etree.ElementTree as ET

import requests

from zotero_rag.models import Reference

API = "https://export.arxiv.org/api/query"
PDF = "https://arxiv.org/pdf/"
ATOM = {"atom": "http://www.w3.org/2005/Atom"}

PAUSE = 3  # seconds between requests: the API's terms of use
TIMEOUT = (5, 30)  # seconds to connect, and without receiving anything
API_SECONDS = 30  # for a whole answer, however slowly it trickles in
PDF_SECONDS = 180  # a 20 MB paper at 1 Mbit/s
MAX_MB = 100

# The page has the same pattern (ARXIV in web/index.html), to tell a link from a question.
LINK = re.compile(
    r"(?:(?:https?://)?(?:(?:www\.|export\.)?arxiv\.org/(?:abs|pdf|html)/|doi\.org/10\.48550/arxiv\.)|arxiv: ?)?"
    r"((?:\d{4}\.\d{4,5}|[a-z-]+(?:\.[a-z]{2})?/\d{7})(?:v\d+)?)(?:\.pdf)?/?(?:[?#]\S*)?",
    re.IGNORECASE | re.ASCII)

PARTICLES = {"al", "ap", "ben", "bin", "da", "dal", "de", "degli", "del", "della", "den", "der", "di", "dos", "du",
             "el", "het", "la", "le", "lo", "san", "st", "ten", "ter", "van", "vande", "vander", "von", "zu", "zum", "zur"}
SUFFIXES = {"jr", "jr.", "sr", "sr.", "ii", "iii", "iv"}
GROUP = re.compile(r"\b(collaboration|consortium|team|group|project)\b", re.IGNORECASE)

_last_request = float("-inf")


class ArxivError(Exception):
    """Why arXiv gave no paper, worded for the page."""


def arxiv_id(text: str) -> str | None:
    """The id in a link, DOI, "arXiv:..." or bare id; None if the text is anything else."""
    match = LINK.fullmatch(text.strip())
    # The API knows math/0309136 and not math.GT/0309136, its form with the subject class.
    return re.sub(r"\.[a-z]{2}/", "/", match[1].lower()) if match else None


def same_paper(one: str, other: str) -> bool:
    """Whether two ids differ by their version at most."""
    return re.sub(r"v\d+$", "", one) == re.sub(r"v\d+$", "", other)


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
    time.sleep(max(0, _last_request + PAUSE - time.monotonic()))
    started = time.monotonic()
    try:
        with requests.get(url, params=params, headers={"User-Agent": "Glisk"}, timeout=TIMEOUT,
                          stream=True, allow_redirects=False) as response:
            if response.status_code in (400, 404):
                return None
            if response.status_code in (429, 503):
                raise ArxivError("arXiv is refusing requests for now. Try again in a few minutes.")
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
        raise ArxivError("arXiv took too long to answer. Try again later.") from None
    except requests.RequestException:
        raise ArxivError("Could not reach arXiv. Check your internet connection and try again.") from None
    finally:
        _last_request = time.monotonic()


def metadata(paper_id: str) -> tuple[str, Reference]:
    """The paper's title, and its authors, first version's year and versioned id."""
    body = _get(API, API_SECONDS, {"id_list": paper_id})
    try:
        if body and b"<!DOCTYPE" in body:  # arXiv sends none: no entities to expand
            raise ET.ParseError
        entry = ET.fromstring(body).find("atom:entry", ATOM) if body is not None else None
    except ET.ParseError:
        raise ArxivError("arXiv sent an answer that cannot be read. Try again later.") from None

    found = arxiv_id(entry.findtext("atom:id", "", ATOM)) if entry is not None else None
    if not found or not same_paper(found, paper_id):
        raise ArxivError(f"arXiv has no paper {paper_id}. Check the link.")
    authors = [surname(name.text or "") for name in entry.findall("atom:author/atom:name", ATOM)]
    return (" ".join(entry.findtext("atom:title", "", ATOM).split()),
            Reference(authors, entry.findtext("atom:published", "", ATOM)[:4] or None, arxiv_id=found))


def download(paper_id: str, title: str) -> bytes:
    """The paper's PDF; ``title`` names it in the errors."""
    pdf = _get(PDF + paper_id, PDF_SECONDS)
    if pdf is None:
        raise ArxivError(f"arXiv has no PDF for “{title}”.")
    if not pdf.startswith(b"%PDF-"):
        raise ArxivError(f"arXiv did not send a complete PDF for “{title}”. Try again later.")
    return pdf
