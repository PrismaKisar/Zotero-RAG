"""A model counts as downloaded only when it is here whole."""

import pytest

from zotero_rag import model_files


@pytest.fixture
def cached(monkeypatch):
    files = set(model_files.FILES)
    monkeypatch.setattr(model_files, "try_to_load_from_cache",
                        lambda model, file: f"/cache/{file}" if file in files else None)
    return files


def test_a_whole_model_is_downloaded(cached):
    assert model_files.is_downloaded("org/model")


@pytest.mark.parametrize("missing", model_files.FILES)
def test_a_download_cut_short_is_not(cached, missing):
    cached.remove(missing)
    assert not model_files.is_downloaded("org/model")


def test_a_folder_is_loaded_as_before(tmp_path):
    assert not model_files.is_downloaded(str(tmp_path))
