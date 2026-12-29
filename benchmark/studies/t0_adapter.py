"""Run the system as it stood at tag ``t0`` behind the current evaluator.

The before/after study (benchmark/studies/before_after.py) scores the t0 system
with the evaluator, alignment and gold of today, so the only thing that differs
between the two arms is the system. Rewriting t0's configuration into the
current pipeline would not do that: the reader's span selection, the double
sigmoid on the reranker's output and the paraphrase merging exist only in t0's
code. So t0's own modules are imported, unmodified, from a ``git worktree`` of
the tag, and this module does no more than three things around them:

- point t0's Qdrant manager at collections of its own, so nothing the final
  system indexed is ever read, written or deleted;
- record what t0 handed each stage (by wrapping the stage methods on the
  instance, timing them and passing the arguments through untouched);
- convert those records into the trace the current ``score_question`` reads.

t0 imports its modules flat (``from models import ...``), one of them is named
``zotero_rag`` like the current package, and two of its imports (Streamlit and
NLTK) are dead weight in the question path. Hence the loader: the current
package is imported first, t0's directory goes on the path for its flat names,
t0's ``zotero_rag.py`` is loaded under another name, and the two dead imports
are stubbed only when they are not installed.
"""

import logging
import subprocess
import sys
import time
import types
from contextlib import contextmanager, nullcontext
from importlib.util import module_from_spec, spec_from_file_location
from os import chdir, getcwd
from pathlib import Path

import zotero_rag  # noqa: F401 - the current package must own the name before t0 loads
from zotero_rag.models import Chunk, QuestionTrace, RerankedChunk, RetrievedChunk

T0_TAG = "t0"
# t0's own flat module names; none may already be importable from elsewhere.
T0_MODULES = ("models", "pdf_utils", "zotero_db", "pdf_cache_handler", "pdf_processor",
              "embedding_manager", "qdrant_manager", "reranker", "qa_engine", "highlighter")
# The arguments the t0 web app passes for its default "general" preset with the
# paraphrase box left at 2 (app.py, show_search_tab). get_config_for_type then
# derives min_answer_words 3, no section diversity, qa_score_threshold 0.10.
T0_QUESTION = {
    "retrieval_threshold": 0.45,
    "qa_score_threshold": 0.10,
    "rerank_threshold": 0.45,
    "question_type": "general",
    "custom_config": None,
    "num_paraphrases": 2,
}
COLLECTION_PREFIX = "t0_"


def collection_names(split_suffix: str, contextualized: bool) -> tuple[str, str]:
    """The chunk and registry collections the t0 arm reads and writes.

    Prefixed so they can never coincide with t0's own default names, nor with any
    collection the current pipeline creates (``zotero_rag_*``).
    """
    tag = split_suffix + ("_ctx" if contextualized else "")
    return (f"{COLLECTION_PREFIX}zoteroRAG_bge-base-en-v1_5{tag}",
            f"{COLLECTION_PREFIX}zoteroRAG_registry{tag}")


def _git(*args: str, cwd: Path) -> str:
    return subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True,
                          text=True).stdout.strip()


def check_worktree(worktree: Path, repo: Path) -> str:
    """Fail unless ``worktree`` is a clean checkout of the t0 tag; return its commit."""
    if not (worktree / "zotero_rag" / "zotero_rag.py").exists():
        raise SystemExit(f"{worktree} is not a t0 checkout. Create it with:\n"
                         f"  git -C {repo} worktree add --detach {worktree} {T0_TAG}")
    head = _git("rev-parse", "HEAD", cwd=worktree)
    tag = _git("rev-parse", f"{T0_TAG}^{{commit}}", cwd=repo)
    if head != tag:
        raise SystemExit(f"{worktree} is at {head[:7]}, not {T0_TAG} ({tag[:7]})")
    if _git("status", "--porcelain", "--untracked-files=no", cwd=worktree):
        raise SystemExit(f"{worktree} has local changes: t0's code must run unmodified")
    return head


def _stub_if_missing(name: str, **attributes) -> None:
    try:
        __import__(name)
    except ImportError:
        parts = name.split(".")
        for i in range(1, len(parts) + 1):
            sys.modules.setdefault(".".join(parts[:i]), types.ModuleType(".".join(parts[:i])))
        for key, value in attributes.items():
            setattr(sys.modules[name], key, value)


@contextmanager
def _working_dir(path: Path):
    previous = getcwd()
    chdir(path)
    try:
        yield
    finally:
        chdir(previous)


def load_t0(worktree: Path) -> types.ModuleType:
    """t0's ``zotero_rag.py`` as a module, with every flat import resolved in the worktree.

    t0 opens ``zotero_rag.log`` in the working directory at import time, so the
    import runs from inside the worktree and the log lands there.
    """
    source = (worktree / "zotero_rag").resolve()
    clashes = [m for m in T0_MODULES if m in sys.modules]
    if clashes:
        raise RuntimeError(f"modules already loaded under t0's names: {clashes}")
    # Imported by t0 but never reached on the question path: UploadedFile is a
    # type annotation and NLTK only downloads a tokenizer nothing uses. The real
    # libraries probe for NLTK at import time, so they are imported before a stub
    # can be mistaken for the package.
    import sentence_transformers  # noqa: F401
    import transformers  # noqa: F401
    _stub_if_missing("streamlit.runtime.uploaded_file_manager", UploadedFile=object)
    _stub_if_missing("nltk", data=types.SimpleNamespace(find=lambda *_: None),
                     download=lambda *_, **__: None)
    sys.path.insert(0, str(source))
    spec = spec_from_file_location("t0_zotero_rag", source / "zotero_rag.py")
    module = module_from_spec(spec)
    with _working_dir(source):
        spec.loader.exec_module(module)
    stray = [m for m in T0_MODULES
             if m in sys.modules and not Path(sys.modules[m].__file__).resolve().is_relative_to(source)]
    if stray:
        raise RuntimeError(f"t0 modules resolved outside the worktree: {stray}")
    # Console only: the file handler t0 installs keeps logging at DEBUG, as it did.
    for handler in logging.getLogger("t0_zotero_rag").handlers:
        if not isinstance(handler, logging.FileHandler):
            handler.setLevel(logging.WARNING)
    return module


@contextmanager
def _without_torch_compile():
    """Make ``torch.compile`` return the model unchanged while t0 builds its reader.

    t0 compiles the reader on every non-Windows machine. With the torch this
    repository now pins, the compiled DeBERTa fails at its first forward on MPS
    (Metal codegen: ``call to 'sign' is ambiguous``), and t0 catches that per
    batch, so every question would come back unanswered. Eager execution is the
    same model and the same arithmetic, without the failing kernel generation.
    """
    import torch

    original = torch.compile
    torch.compile = lambda model, *args, **kwargs: model
    try:
        yield
    finally:
        torch.compile = original


class _FailureCounter(logging.Handler):
    """Counts t0's ``Batch N failed`` errors: t0 drops a failed reader batch silently."""

    def __init__(self):
        super().__init__(level=logging.ERROR)
        self.count = 0

    def emit(self, record):
        if record.getMessage().startswith("Batch"):
            self.count += 1


def to_chunk(paragraph) -> Chunk:
    """A t0 Paragraph as the current Chunk: ``para_idx`` is the chunk index.

    The two numberings are the same walk over the same TEI (one index per
    paragraph kept, short ones merged forward); ``verify_chunks`` checks it.
    """
    return Chunk(text=paragraph.text, page_number=paragraph.page_num,
                 chunk_index=paragraph.para_idx, title=paragraph.title,
                 pdf_hash=paragraph.pdf_hash, section=paragraph.section,
                 sentences=[tuple(s) for s in paragraph.sentences])


def retrieval_order(candidates: list) -> list:
    """t0's merged candidates best first.

    t0 sorts its merged list by ascending score before reranking, which nothing
    downstream depends on (the reranker re-sorts). The ranked list the retrieval
    metrics read is the same candidates by descending score, ties in t0's merge
    order: first query variation first, Qdrant's order inside it. Both sorts are
    stable, so ties already sit in merge order in t0's list and stay there.
    """
    return sorted(candidates, key=lambda c: -c[1])


class T0System:
    """t0's ZoteroRAG, its stages observed, answering one question at a time."""

    def __init__(self, worktree: Path, work_dir: Path, collection: str, registry: str,
                 device: str, qdrant_url: str, grobid_url: str, ollama_url: str,
                 contextualize: bool = False, encode_batch_size: int | None = None,
                 seed: int = 0, compile_reader: bool = False,
                 qa_batch_size: int | None = None):
        if not collection.startswith(COLLECTION_PREFIX) or not registry.startswith(COLLECTION_PREFIX):
            raise ValueError("the t0 arm only ever touches t0_* collections")
        self.t0 = load_t0(worktree)
        self.seed = seed
        with nullcontext() if compile_reader else _without_torch_compile():
            self.rag = self.t0.ZoteroRAG(
                grobid_url=grobid_url, qdrant_url=qdrant_url, ollama_url=ollama_url,
                model_device=device, encode_batch_size=encode_batch_size,
                qa_batch_size=qa_batch_size, use_chunk_contextualization=contextualize, output_base_dir=str(work_dir))
        self.rag.qdrant_manager.qdrant_collection = collection
        self.rag.qdrant_manager.lookup_collection = registry
        self.failures = _FailureCounter()
        logging.getLogger("qa_engine").addHandler(self.failures)
        self._observe()

    def _observe(self) -> None:
        """Wrap the stage methods on the instance: time them, keep their inputs and outputs."""
        self.capture: dict = {}
        rag, capture = self.rag, self.capture

        def timed(owner, name, before=None, after=None):
            original = getattr(owner, name)

            def wrapper(*args, **kwargs):
                if before:
                    before(*args, **kwargs)
                started = time.perf_counter()
                result = original(*args, **kwargs)
                capture[name] = (started, time.perf_counter())
                if after:
                    after(result)
                return result
            setattr(owner, name, wrapper)

        def keep_rerank_input(query, candidates, *args, **kwargs):
            capture["candidates"] = list(candidates)
            capture["variations"] = list(kwargs.get("query_variations") or [query])

        timed(rag.qa_engine, "expand_question")
        timed(rag.reranker, "rerank", before=keep_rerank_input,
              after=lambda out: capture.__setitem__("reranked", list(out)))
        timed(rag.qa_engine, "extract_answers")

    def answer(self, question: str) -> tuple[list, types.SimpleNamespace, dict]:
        """t0's answers, a stand-in for the current pipeline (``last_trace``, ``reader``),
        and what t0 did beyond what the trace holds."""
        from transformers import set_seed

        self.capture.clear()
        failures_before = self.failures.count
        # The paraphraser samples (do_sample, temperature 1.5): seeded per question
        # so a rerun, or a resumed run, draws the same paraphrases.
        set_seed(self.seed)
        started = time.perf_counter()
        answers = self.rag.answer_question(question, **T0_QUESTION)
        ended = time.perf_counter()

        capture = self.capture
        rerank = capture.get("rerank")
        read = capture.get("extract_answers")
        paraphrase = capture.get("expand_question")
        stage_times = {"retrieval": (rerank[0] if rerank else ended) - started}
        if rerank:
            stage_times["rerank"] = rerank[1] - rerank[0]
        if read:
            stage_times["read"] = read[1] - read[0]

        trace = QuestionTrace(
            retrieved=[RetrievedChunk(to_chunk(p), s)
                       for p, s in retrieval_order(capture.get("candidates", []))],
            reranked=[RerankedChunk(to_chunk(r.paragraph), r.retrieval_score, r.rerank_score)
                      for r in capture.get("reranked", [])],
            stage_times=stage_times)
        shim = types.SimpleNamespace(
            last_trace=trace,
            reader=types.SimpleNamespace(last_quote_stats={"cited": 0, "matched": 0}))
        extra = {
            "latency_s": ended - started,
            "latency_paraphrase_s": paraphrase[1] - paraphrase[0] if paraphrase else 0.0,
            "t0": {"variations": capture.get("variations", [question]),
                   "candidates": len(capture.get("candidates", [])),
                   "reader_batch_failures": self.failures.count - failures_before},
        }
        return answers, shim, extra

    def index(self, papers: dict[str, str], cache_dir: Path) -> int:
        """Index ``{title: pdf_hash}`` with t0's own upsert, one PDF per call, resumably.

        t0 skips a PDF its registry already lists, so a rerun picks up where an
        interrupted one stopped. Returns the chunks written by this call.
        """
        written = 0
        for title, pdf_hash in sorted(papers.items()):
            cached = self.t0.CachedPDF(pdf_hash=pdf_hash, title=title,
                                       cache_path=str(cache_dir / f"{pdf_hash}.pdf"),
                                       created=False)
            result = self.rag.upsert_pdfs([cached])
            if result.failed_pdfs or result.duplicate_title_titles:
                raise RuntimeError(f"t0 failed to index {title}: {result.failed_pdfs or 'duplicate title'}")
            written += result.indexed_chunks
        return written


def t0_chunk_texts(worktree: Path, work_dir: Path):
    """A function giving the ``(para_idx, text)`` pairs t0 would index for a cached PDF.

    Builds t0's PDFProcessor alone, without loading any model: it reads the TEI
    cache in ``work_dir`` and only calls GROBID on a cache miss.
    """
    load_t0(worktree)
    processor = sys.modules["pdf_processor"].PDFProcessor(output_base_dir=str(work_dir))

    def texts(pdf_hash: str) -> list[tuple[int, str]]:
        paragraphs, _ = processor.extract_text_chunks(pdf_hash)
        return [(p.para_idx, p.text) for p in paragraphs
                if processor.CONTENT_SECTIONS.get(p.section, True)]  # t0's upsert filter
    return texts
