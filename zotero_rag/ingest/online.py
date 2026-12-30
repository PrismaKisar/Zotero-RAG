"""What the online sources of papers share: how they are contacted, a paper as they describe it, a topic's words.

Whoever asks, a service gets few requests at a time, one unless it allows more, with its
pause between them, under a generic name and with nothing about the user. No redirect is followed: only the
addresses a source is written with are ever contacted.
"""

import re
import threading
import time
import unicodedata
from dataclasses import dataclass

import requests

from zotero_rag.models import Reference

TIMEOUT = (5, 30)  # seconds to connect, and without receiving anything
API_SECONDS = 30  # for a whole answer, however slowly it trickles in
PDF_SECONDS = 180  # a 20 MB paper at 1 Mbit/s
MAX_MB = 100
RESULTS = 10  # of a search

DOI = re.compile(r"(?:(?:https?://)?(?:dx\.)?doi\.org/|doi: ?)?(10\.\d{4,9}/[-.;()/:<>\w]+)", re.IGNORECASE | re.ASCII)

FUNCTION_WORDS = {
    "a", "about", "after", "against", "all", "also", "am", "an", "and", "any", "are", "as", "at", "be", "been",
    "before", "being", "between", "both", "but", "by", "can", "could", "did", "do", "does", "during", "each",
    "for", "from", "had", "has", "have", "how", "i", "if", "in", "into", "is", "it", "its", "may", "might",
    "more", "most", "must", "no", "nor", "not", "of", "on", "only", "or", "other", "our", "over", "s", "same",
    "should", "so", "some", "such", "t", "than", "that", "the", "their", "them", "then", "there", "these",
    "they", "this", "those", "through", "to", "under", "up", "via", "was", "we", "were", "what", "when",
    "where", "whether", "which", "while", "who", "whom", "whose", "why", "will", "with", "within", "without",
    "would", "you", "your"}


@dataclass
class Paper:
    """A paper as its source describes it."""
    title: str
    abstract: str
    reference: Reference


class SourceError(Exception):
    """Why a source gave no paper, worded for the page."""


class SourceDown(SourceError):
    """The service refuses, is too slow or cannot be reached: asking for another paper would only insist."""


def topic_words(topic: str) -> tuple[list[str], list[str]]:
    """The words typed, and those that say something, each once. Quotes, brackets and operators are left out."""
    words = re.findall(r"\w+", unicodedata.normalize("NFC", topic.lower()))  # an accent may come apart
    return words, [word for word in dict.fromkeys(words) if word not in FUNCTION_WORDS]


def doi(text: str) -> str | None:
    """The DOI typed, bare or in a link; None if the text is anything else."""
    match = DOI.fullmatch(text.strip())
    return match[1] if match else None


class Service:
    """One web service, contacted politely."""

    def __init__(self, name: str, pause: float, at_once: int = 1):
        self.name = name
        self.pause = pause  # seconds between requests
        self._free = threading.BoundedSemaphore(at_once)
        self._last_request = float("-inf")

    def get(self, url: str, seconds: float, params: dict | None = None) -> bytes | None:
        """The answer's body: None if the service has no such thing, empty if it was cut short.

        ``seconds`` bounds the whole answer. A timer ends it, as a read waits for as
        long as some bytes keep coming.
        """
        with self._free:
            time.sleep(max(0, self._last_request + self.pause - time.monotonic()))
            started = time.monotonic()
            try:
                with requests.get(url, params=params, headers={"User-Agent": "Glisk"}, timeout=TIMEOUT,
                                  stream=True, allow_redirects=False) as response:
                    if response.status_code in (400, 404):
                        return None
                    if response.status_code in (429, 503):
                        raise SourceDown(f"{self.name} is refusing requests for now. Try again in a few minutes.")
                    if response.status_code != 200:
                        raise SourceError(f"{self.name} answered with an error ({response.status_code}). Try again later.")
                    parts, size = [], 0  # joined at the end: macOS keeps the memory of a buffer that grows
                    timer = threading.Timer(started + seconds - time.monotonic(), response.raw.shutdown)
                    timer.start()
                    try:
                        for part in response.iter_content(1 << 16):
                            parts.append(part)
                            size += len(part)
                            if size > MAX_MB * 1_000_000:
                                raise SourceError(f"{self.name} sent more than {MAX_MB} MB, too much for Glisk.")
                    except (requests.RequestException, ValueError):  # ValueError: a TLS read on a socket shut down
                        parts = []
                    finally:
                        timer.cancel()
                    if time.monotonic() - started >= seconds:
                        raise requests.Timeout
                    return b"".join(parts)
            except requests.Timeout:
                raise SourceDown(f"{self.name} took too long to answer. Try again later.") from None
            except requests.RequestException:
                raise SourceDown(f"Could not reach {self.name}. Check your internet connection and try again.") from None
            finally:
                self._last_request = time.monotonic()

    def pdf(self, url: str) -> bytes:
        """The PDF at this address."""
        pdf = self.get(url, PDF_SECONDS)
        if pdf is None:
            raise SourceError(f"{self.name} has no PDF for this paper.")
        if not pdf.startswith(b"%PDF-"):
            raise SourceError(f"{self.name} did not send a complete PDF. Try again later.")
        return pdf
