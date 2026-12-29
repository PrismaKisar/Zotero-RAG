"""The cited passage as the PDF prints it: text extraction loses the formulas."""

import logging
import xml.etree.ElementTree as ET

import pymupdf

from zotero_rag.answering.highlighter import PYMUPDF_LOCK, Box, boxes
from zotero_rag.ingest.pdf_processor import TEI_NS

logger = logging.getLogger(__name__)

MARK = (0x8c / 255, 0xeb / 255, 0xdd / 255)  # the page's turquoise, not a highlight colour
DPI = 200
PADDING = 3  # points around the passage: more would show slices of the neighbouring lines
GAP = 24  # pixels between the parts of a passage split by a column or a page
NEAR = 30  # points between a passage and its formula: more would reach over a line of other text
TALLEST = 300  # points: GROBID sometimes takes a whole page of columns for one formula


def _regions(passage: list[Box]) -> list[Box]:
    """The boxes joined into one rectangle per column or page they run through."""
    regions, previous = [], None
    for page, rect in passage:
        # A box wholly above the one before it is the top of the next column.
        if previous and previous[0] == page and rect.y1 > previous[1].y0:
            regions[-1] = (page, regions[-1][1] | rect)
        else:
            regions.append((page, rect))
        previous = page, rect
    return regions


def _with_formulas(region: Box, formulas: list[Box]) -> Box:
    """The region grown over the formulas printed next to it, and those next to them."""
    page, rect = region
    left = [formula for number, formula in formulas if number == page]
    while near := [f for f in left if f.intersects(rect + (0, -NEAR, 0, NEAR))]:
        for formula in near:
            rect = rect | formula
        left = [f for f in left if f not in near]
    return page, rect


def _merged(regions: list[Box]) -> list[Box]:
    """The regions with those that overlap joined, so that no line is shown twice."""
    merged = []
    for page, rect in regions:
        place = len(merged)
        while overlapping := [i for i, (number, other) in enumerate(merged)
                              if number == page and other.intersects(rect)]:
            place = overlapping[0]
            rect = rect | merged.pop(place)[1]
        merged.insert(place, (page, rect))
    return merged


def passage_regions(tei_root: ET.Element | None, cited: list[str]) -> list[Box]:
    """What to show of the PDF: the paragraphs of the ``cited`` sentences and their formulas.

    GROBID keeps displayed formulas out of the paragraphs, and not always beside the
    right one, so they are chosen by where they are printed. Without a TEI, or without
    the sentences in it, the passage is the cited sentences alone.
    """
    if tei_root is None:
        return _merged(_regions(boxes(cited)))
    paragraphs = []
    for paragraph in tei_root.iterfind(".//tei:p", TEI_NS):
        sentences = [s.get("coords") for s in paragraph.iterfind(".//tei:s[@coords]", TEI_NS)]
        if not set(cited).isdisjoint(sentences):
            paragraphs += _regions(boxes(sentences))
    formulas = [region for formula in tei_root.iterfind(".//tei:formula", TEI_NS)
                for region in _regions(boxes([formula.get("coords", "")]))
                if region[1].height <= TALLEST]
    return _merged([_with_formulas(region, formulas)
                    for region in paragraphs or _regions(boxes(cited))])


def passage_png(pdf_path: str | None, cited: list[str], tei_root: ET.Element | None) -> bytes | None:
    """The passage around the ``cited`` sentences, those marked, its parts stacked.

    Returns:
        The PNG, or None if the PDF cannot be read or no box falls on its pages.
    """
    if not pdf_path:
        return None
    try:
        with PYMUPDF_LOCK, pymupdf.open(pdf_path) as doc:
            for number, rect in boxes(cited):
                if 0 <= number < len(doc):
                    page = doc[number]  # an annotation is lost with its page object
                    mark = page.add_highlight_annot(rect)
                    mark.set_colors(stroke=MARK)
                    mark.update()
            parts = []
            for number, rect in passage_regions(tei_root, cited):
                if 0 <= number < len(doc):
                    page = doc[number]
                    clip = (rect + (-PADDING, -PADDING, PADDING, PADDING)) & page.rect
                    if not clip.is_empty:
                        parts.append(page.get_pixmap(dpi=DPI, clip=clip))
            if not parts:
                return None
            height = sum(part.height for part in parts) + GAP * (len(parts) - 1)
            image = pymupdf.Pixmap(pymupdf.csRGB, (0, 0, max(part.width for part in parts), height))
            image.clear_with(255)
            top = 0
            for part in parts:
                part.set_origin(0, top)
                image.copy(part, part.irect)
                top += part.height + GAP
            return image.tobytes("png")
    except Exception:
        logger.exception("Error rendering a passage of %s", pdf_path)
        return None
