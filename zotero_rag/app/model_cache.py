"""The app's models in the Hugging Face cache: how much disk they take, and removing them.

Only the app's own: the cache is shared with every other program on the computer.
"""

from huggingface_hub import scan_cache_dir
from huggingface_hub.errors import CacheNotFound

from zotero_rag.answering.qa_engine import DEFAULT_QA_MODEL
from zotero_rag.retrieval.embedding_manager import DEFAULT_DENSE_MODEL, DENSE_COPY
from zotero_rag.retrieval.reranker import DEFAULT_RERANKER_MODEL

MODELS = {DEFAULT_DENSE_MODEL: "Search", DENSE_COPY: "Search",
          DEFAULT_RERANKER_MODEL: "Ranking", DEFAULT_QA_MODEL: "Answers"}


def _cached():
    """The cache and the app's repos in it; no cache yet is an empty one."""
    try:
        cache = scan_cache_dir()
    except CacheNotFound:
        return None, []
    return cache, [repo for repo in cache.repos if repo.repo_type == "model" and repo.repo_id in MODELS]


def downloaded() -> list[dict]:
    """The app's models on disk, largest first, sizes in bytes."""
    return [{"name": repo.repo_id, "role": MODELS[repo.repo_id], "size": repo.size_on_disk}
            for repo in sorted(_cached()[1], key=lambda repo: -repo.size_on_disk)]


def remove() -> int:
    """Delete them all; returns the bytes freed. A model already loaded keeps working."""
    cache, repos = _cached()
    if not repos:
        return 0
    plan = cache.delete_revisions(*(revision.commit_hash for repo in repos for revision in repo.revisions))
    plan.execute()
    return plan.expected_freed_size
