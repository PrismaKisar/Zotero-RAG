"""The cited passage cropped from its PDF, on GROBID's "page,x,y,w,h" boxes."""

import xml.etree.ElementTree as ET
from pathlib import Path

import pymupdf
import pytest

from zotero_rag.answering.passage_image import (
    DPI,
    GAP,
    PADDING,
    passage_png,
    passage_regions,
)

CITED = "1,50,100,200,10"


def _tei(*elements):
    return ET.fromstring('<TEI xmlns="http://www.tei-c.org/ns/1.0"><text><body><div>'
                         + "".join(elements) + "</div></body></text></TEI>")


def _p(*coords):
    return "<p>" + "".join(f'<s coords="{c}">text</s>' for c in coords) + "</p>"


def _formula(coords):
    return f'<formula coords="{coords}">x = y</formula>'


def _spans(tei, *cited):
    return [(page, rect.x0, rect.y0, rect.y1)
            for page, rect in passage_regions(tei, list(cited or [CITED]))]


def test_the_passage_is_the_whole_paragraph_of_the_cited_sentence():
    tei = _tei(_p("1,50,60,200,10"), _p("1,50,88,200,10", CITED, "1,50,112,200,10"))
    assert _spans(tei) == [(0, 50, 88, 122)]


def test_the_formulas_printed_next_to_the_paragraph_are_part_of_it_wherever_grobid_files_them():
    tei = _tei(_formula("1,80,120,100,10;1,240,120,10,10"), _p("1,50,20,200,10"),
               _formula("1,80,75,100,10"), _p(CITED), _p("1,50,170,200,10"),
               _formula("1,80,145,100,10"), _formula("1,80,50,100,10"))
    assert _spans(tei) == [(0, 50, 50, 155)]


@pytest.mark.parametrize("elsewhere", [
    "2,80,120,100,10", "1,80,20,100,10", "1,80,400,100,10",
    "1,320,100,200,10",  # level with it, in the other column
    "1,50,50,500,600",  # GROBID took the page for a formula
    "1,80,142,100,10",  # past a line of the next paragraph
])
def test_a_formula_printed_elsewhere_is_left_out(elsewhere):
    assert _spans(_tei(_p(CITED), _formula(elsewhere))) == [(0, 50, 100, 110)]


def test_two_cited_paragraphs_around_a_formula_show_it_once():
    after = "1,50,140,200,10"
    tei = _tei(_p(CITED), _formula("1,80,120,100,10"), _p(after))
    assert _spans(tei, CITED, after) == [(0, 50, 100, 150)]


def test_a_cited_sentence_without_coordinates_brings_no_other_paragraph():
    tei = _tei("<p><s>text</s><s coords='1,50,300,200,10'>text</s></p>", _p(CITED))
    assert _spans(tei, CITED, "") == [(0, 50, 100, 110)]


def test_parts_that_overlap_are_shown_once():
    assert _spans(None, "1,50,100,200,10;1,50,60,200,10;1,50,55,200,50") == [(0, 50, 55, 110)]


def test_without_its_paragraph_the_passage_is_the_cited_sentence():
    assert _spans(None) == [(0, 50, 100, 110)]
    assert _spans(_tei(_p("1,50,60,200,10"))) == [(0, 50, 100, 110)]


@pytest.fixture
def paper(tmp_path):
    doc = pymupdf.open()
    for _ in range(2):
        doc.new_page()
    path = str(tmp_path / "paper.pdf")
    doc.save(path)
    return path


def _size(points, parts=1):
    """The pixels ``parts`` crops of ``points`` height each take when stacked."""
    return parts * (points + 2 * PADDING) * DPI / 72 + (parts - 1) * GAP


@pytest.mark.parametrize("cited, height", [
    ("1,50,100,200,10;1,50,112,200,10", _size(22)),
    ("1,50,700,200,10;1,320,100,200,10", _size(10, parts=2)),  # on to the next column
    ("1,50,700,200,10;2,50,100,200,10", _size(10, parts=2)),  # on to the next page
])
def test_the_parts_of_a_passage_are_stacked(paper, cited, height):
    image = pymupdf.Pixmap(passage_png(paper, [cited], None))
    assert image.width == pytest.approx(_size(200), abs=2)
    assert image.height == pytest.approx(height, abs=4)


def test_only_the_cited_sentence_is_marked_and_the_pdf_is_left_alone(paper):
    before = Path(paper).read_bytes()
    image = pymupdf.Pixmap(passage_png(paper, [CITED], _tei(_p(CITED, "1,50,150,200,10"))))
    middle = image.width // 2
    assert image.pixel(middle, 28) != (255, 255, 255)
    assert image.pixel(middle, image.height - 28) == (255, 255, 255)
    assert Path(paper).read_bytes() == before


@pytest.mark.parametrize("cited", [[], ["1,10,10"], ["9,50,100,200,10"], ["1,5000,5000,10,10"]])
def test_no_box_on_a_page_gives_no_image(paper, cited):
    assert passage_png(paper, cited, None) is None


def test_an_unreadable_pdf_gives_no_image(tmp_path):
    assert passage_png(None, [CITED], None) is None
    assert passage_png(str(tmp_path / "missing.pdf"), [CITED], None) is None
