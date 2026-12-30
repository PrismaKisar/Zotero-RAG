"""Papers from arXiv: the id in a pasted link, search, metadata and PDFs.

arXiv is contacted by ``lookup``, ``search`` and ``download`` alone, at addresses
built from the ids or the words: a pasted link is never fetched.
"""

import re
import xml.etree.ElementTree as ET

from zotero_rag.ingest import online
from zotero_rag.ingest.online import RESULTS, Paper, Service, SourceError, topic_words
from zotero_rag.models import Reference

API = "https://export.arxiv.org/api/query"
PDF = "https://arxiv.org/pdf/"
ATOM = {"atom": "http://www.w3.org/2005/Atom", "opensearch": "http://a9.com/-/spec/opensearch/1.1/"}

ARXIV = Service("arXiv", pause=3)  # the API's terms of use

LINK = re.compile(
    r"(?:(?:https?://)?(?:www\.|export\.)?arxiv\.org/(?:abs|pdf|html)/|arxiv: ?"
    r"|(?:(?:https?://)?(?:dx\.)?doi\.org/|doi: ?)?10\.48550/arxiv\.)?"
    r"((?:\d{4}\.\d{4,5}|[a-z-]+(?:\.[a-z]{2})?/\d{7})(?:v\d+)?)(?:\.pdf)?/?(?:[?#]\S*)?",
    re.IGNORECASE | re.ASCII)

PARTICLES = {"al", "ap", "ben", "bin", "da", "dal", "de", "degli", "del", "della", "den", "der", "di", "dos", "du",
             "el", "het", "la", "le", "lo", "san", "st", "ten", "ter", "van", "vande", "vander", "von", "zu", "zum", "zur"}
SUFFIXES = {"jr", "jr.", "sr", "sr.", "ii", "iii", "iv"}
GROUP = re.compile(r"\b(collaboration|consortium|team|group|project)\b", re.IGNORECASE)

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


def _feed(params: dict) -> ET.Element | None:
    """The API's answer; None if it does not know what it was asked for."""
    body = ARXIV.get(API, online.API_SECONDS, params)
    if body is None:
        return None
    try:
        feed = ET.fromstring(body) if b"<!DOCTYPE" not in body else None  # arXiv sends none: no entities to expand
    except ET.ParseError:
        feed = None
    if feed is None or feed.tag != f"{{{ATOM['atom']}}}feed":
        raise SourceError(UNREADABLE)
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
        raise SourceError(UNREADABLE)
    _searched.update((paper.reference.arxiv_id, paper) for paper in papers)
    return int(total), papers


def search(text: str, by_author: bool = False) -> tuple[int, list[Paper]]:
    """How many papers match, and the 10 most relevant.

    A link, an id or a DOI gives its paper; anything else is an author's name or a topic.
    For a topic, those with it in their title come first: a known title is found that way
    alone. Only if they are fewer than 10, those with all of its words anywhere
    follow; arXiv finds nothing for a function word. Quotes, brackets and operators
    never reach arXiv's syntax.
    """
    if paper_id := arxiv_id(text):
        papers = [paper for paper in lookup([paper_id]) if paper]
        _searched.update((paper.reference.arxiv_id, paper) for paper in papers)
        return len(papers), papers
    if journal_doi := online.doi(text):
        return _query(f'doi:"{journal_doi}"')
    words, keywords = topic_words(text)
    if not words:
        return 0, []
    if by_author:
        return _query(f'au:"{" ".join(words)}"')
    total, papers = _query(f'ti:"{" ".join(words)}"')
    if len(papers) < RESULTS and keywords:
        matching, more = _query(" AND ".join(f"all:{word}" for word in keywords))
        known = {unversioned(paper.reference.arxiv_id) for paper in papers}
        papers += [paper for paper in more if unversioned(paper.reference.arxiv_id) not in known]
        total = max(total, matching, len(papers))
    return total, papers[:RESULTS]


def download(paper_id: str) -> bytes:
    """The paper's PDF."""
    return ARXIV.pdf(PDF + paper_id)
