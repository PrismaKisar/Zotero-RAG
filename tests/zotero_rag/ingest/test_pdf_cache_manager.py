"""Clearing the PDF cache."""

import pytest

from zotero_rag.ingest import pdf_cache_manager
from zotero_rag.ingest.pdf_cache_manager import PDFCacheManager


def test_clearing_skips_a_pdf_already_gone(tmp_path):
    (tmp_path / "here.pdf").write_bytes(b"")
    PDFCacheManager(str(tmp_path)).clear_pdf_cache({"gone": "Gone", "here": "Here"})
    assert not list(tmp_path.iterdir())


def test_clearing_reports_a_pdf_that_could_not_be_removed(tmp_path, monkeypatch):
    (tmp_path / "here.pdf").write_bytes(b"")

    def refuse(path):
        raise PermissionError(path)

    monkeypatch.setattr(pdf_cache_manager.os, "remove", refuse)
    with pytest.raises(OSError, match="Here"):
        PDFCacheManager(str(tmp_path)).clear_pdf_cache({"here": "Here"})
