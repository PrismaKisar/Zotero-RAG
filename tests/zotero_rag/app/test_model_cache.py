"""Sizing and removing the app's models, on a stand-in Hugging Face cache."""

import pytest
from huggingface_hub import scan_cache_dir

from zotero_rag.answering.qa_engine import DEFAULT_QA_MODEL
from zotero_rag.app import model_cache
from zotero_rag.retrieval.embedding_manager import DEFAULT_DENSE_MODEL, DENSE_COPY


@pytest.fixture
def cache(tmp_path, monkeypatch):
    """Three of the app's models and one of another program, laid out as the client does."""
    def add(name, size):
        repo = tmp_path / f"models--{name.replace('/', '--')}"
        commit = f"{size:040x}"
        for folder in ("blobs", f"snapshots/{commit}"):
            (repo / folder).mkdir(parents=True)
        (repo / "blobs" / "blob").write_bytes(b"x" * size)
        if name != DENSE_COPY:  # downloaded by commit, it has no branch
            (repo / "refs").mkdir()
            (repo / "refs" / "main").write_text(commit)
        (repo / "snapshots" / commit / "model.safetensors").symlink_to("../../blobs/blob")

    add(DEFAULT_DENSE_MODEL, 10)
    add(DENSE_COPY, 20)
    add(DEFAULT_QA_MODEL, 30)
    add("someone/else", 50)
    monkeypatch.setattr(model_cache, "scan_cache_dir", lambda: scan_cache_dir(tmp_path))
    return tmp_path


def test_only_the_apps_models_are_listed_largest_first(cache):
    assert model_cache.downloaded() == [{"name": DEFAULT_QA_MODEL, "role": "Answers", "size": 30},
                                        {"name": DENSE_COPY, "role": "Search", "size": 20},
                                        {"name": DEFAULT_DENSE_MODEL, "role": "Search", "size": 10}]


def test_removing_leaves_other_programs_models(cache):
    assert model_cache.remove() == 60
    assert model_cache.downloaded() == []
    assert (cache / "models--someone--else").exists()
    assert model_cache.remove() == 0


def test_no_cache_yet_is_no_models(tmp_path, monkeypatch):
    monkeypatch.setattr(model_cache, "scan_cache_dir", lambda: scan_cache_dir(tmp_path / "missing"))
    assert model_cache.downloaded() == []
    assert model_cache.remove() == 0
