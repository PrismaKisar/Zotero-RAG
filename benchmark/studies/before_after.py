"""Before/after: the system at tag ``t0`` against the delivered one, on today's sets.

Both arms answer the same aligned questions of the current golden sets (dev
QASPER 243 / QASA 269, held-out QASPER 62 / QASA 83) and are scored by the same
code, ``ablation.score_question``, against the same alignment and gold. What
differs is the system and nothing else:

- ``fine-tesi``: the current pipeline at ``settings.SETTINGS``, run through
  ``ablation.run_config`` exactly as the ablation baseline is.
- ``t0``: t0's own code, unmodified, from a ``git worktree`` of the tag, behind
  benchmark/studies/t0_adapter.py. The question arguments are those the t0 web
  app passed for its default preset, "general" with two paraphrases
  (``t0_adapter.T0_QUESTION``); that preset is what a user got without touching
  anything, and it is the one t0's ``get_config_for_type`` falls back to.

Questions are paired by ``question_id``, never by text: dev QASPER repeats
question texts across papers. Every delta is fine-tesi minus t0, with a paired
bootstrap 95% interval (10000 resamples of the per-question deltas, seed 0).

Latency. Both arms run on this machine, on the device ``--device`` names (the
default is the one the current pipeline resolves), one question at a time.
Model loading happens before the timer. ``--warmup`` questions (default 3) are
answered first and discarded, so lazy initialisation, MPS kernel compilation and
t0's ``torch.compile`` of the reader land outside the measured rows; anything
compiled on a later, unseen shape still lands inside, and the per-question rows
keep every value so medians are recomputable. ``latency_retrieval_s`` is
everything before the rerank stage, which for t0 includes generating the
paraphrases (also reported alone as ``latency_paraphrase_s``) and opening a
fresh Qdrant connection per question, as t0 did.

The t0 arm needs its own index: bge-base-en-v1.5 + BM25 written by t0's own
upsert into ``t0_*`` collections (``index-t0``). No existing collection is read,
written or deleted by this study; the fine-tesi arm only reads ``_dev`` and
``_heldout``. Chunk contextualization was on by default in the t0 app and is
off here unless ``--contextualize`` is passed (it needs Ollama with
llama3.2:3b and goes to a separate ``_ctx`` collection). t0's reader runs
eager: its ``torch.compile`` fails on MPS with the current torch and would
leave every question unanswered (``--t0-compile-reader`` keeps it). Its reader
batch is 16 sequences rather than t0's 128, through t0's own ``qa_batch_size``
parameter: 128 fp32 sequences of 512 tokens push a 16GB machine into swap, and
the batch size changes speed and memory, not which span is chosen.

Usage (from the repository root, Qdrant on :6333):
  git worktree add --detach $T0 t0
  python -m benchmark.studies.before_after verify-chunks --t0-worktree $T0 --split dev
  python -m benchmark.studies.before_after index-t0 --t0-worktree $T0 --split dev
  python -m benchmark.studies.before_after run --system t0 --t0-worktree $T0 --split dev --corpus qasper
  python -m benchmark.studies.before_after run --system fine-tesi --split dev --corpus qasper
  python -m benchmark.studies.before_after compare --split dev --corpus qasper
"""

import argparse
import json
from pathlib import Path

from benchmark.campaigns.ablation import (
    BASELINE,
    check_corpus_indexed,
    reference_answers,
    run_config,
    sample_questions,
    scorable_questions,
    score_question,
    stage_latencies,
)
from benchmark.metrics.reports import load_jsonl, markdown_table
from benchmark.metrics.retrieval_metrics import bootstrap_ci

SYSTEMS = ("t0", "fine-tesi")
COMPARED = ("answer_f1", "recall@1", "recall@10", "mrr",
            "evidence_precision", "evidence_recall", "evidence_f1",
            "highlight_precision", "highlighted_chars",
            "latency_s", "latency_retrieval_s", "latency_rerank_s", "latency_read_s")
RESAMPLES = 10000
SEED = 0


# --- pairing and the paired bootstrap (pure) ---------------------------------

def by_question_id(rows: list[dict]) -> dict[str, dict]:
    """Rows keyed by ``record.question_id``; a repeated id is an error, not a merge."""
    keyed = {}
    for row in rows:
        qid = row["record"]["question_id"]
        if qid in keyed:
            raise ValueError(f"question_id {qid} appears twice")
        keyed[qid] = row
    return keyed


def paired(before: dict[str, dict], after: dict[str, dict]) -> tuple[list[str], list[str]]:
    """The question ids both arms scored, in sorted order, and those only one did."""
    shared = sorted(set(before) & set(after))
    return shared, sorted(set(before) ^ set(after))


def compare_metric(before: dict[str, dict], after: dict[str, dict], ids: list[str],
                   metric: str, resamples: int = RESAMPLES, seed: int = SEED) -> dict | None:
    """Means, mean paired delta (after - before) and its bootstrap CI over ``ids``.

    None when either arm lacks the metric on any shared question: a mean over a
    subset would no longer be paired with the other arm's mean.
    """
    if not ids or any(metric not in before[q] or metric not in after[q] for q in ids):
        return None
    deltas = [after[q][metric] - before[q][metric] for q in ids]
    low, high = bootstrap_ci(deltas, resamples=resamples, seed=seed)
    return {"metric": metric, "n": len(ids),
            "before": sum(before[q][metric] for q in ids) / len(ids),
            "after": sum(after[q][metric] for q in ids) / len(ids),
            "delta": sum(deltas) / len(deltas), "ci_low": low, "ci_high": high,
            "separates": low > 0 or high < 0}


def comparison(before_rows: list[dict], after_rows: list[dict],
               metrics=COMPARED) -> tuple[list[dict], list[str]]:
    """One result per metric both arms carry, and the ids left unpaired."""
    before, after = by_question_id(before_rows), by_question_id(after_rows)
    ids, unpaired = paired(before, after)
    results = [r for m in metrics if (r := compare_metric(before, after, ids, m)) is not None]
    return results, unpaired


def to_markdown(results: list[dict], unpaired: list[str], title: str, sources: list[str]) -> str:
    def fmt(metric, value):
        return f"{value:.1f}" if metric == "highlighted_chars" else f"{value:.3f}"

    rows = [[r["metric"], fmt(r["metric"], r["before"]), fmt(r["metric"], r["after"]),
             ("+" if r["delta"] >= 0 else "") + fmt(r["metric"], r["delta"]),
             f"[{fmt(r['metric'], r['ci_low'])}, {fmt(r['metric'], r['ci_high'])}]",
             "yes" if r["separates"] else "no"] for r in results]
    n = results[0]["n"] if results else 0
    lines = [f"# {title}", "",
             (f"{n} questions paired by question_id; Δ = fine-tesi − t0, paired bootstrap "
              f"95% CI ({RESAMPLES} resamples, seed {SEED}); 'separates' = the CI excludes 0. "
              "Latencies in seconds."), "",
             *(f"- {s}" for s in sources)]
    if unpaired:
        lines += ["", f"**{len(unpaired)} questions scored by one arm only, left out:** "
                  + ", ".join(unpaired)]
    lines += ["", markdown_table(["metric", "t0", "fine-tesi", "Δ", "95% CI", "separates"], rows)]
    return "\n".join(lines) + "\n"


# --- locations ---------------------------------------------------------------

def golden_dir(split: str, corpus: str) -> Path:
    return Path("data") / split / corpus


def work_dir(split: str) -> Path:
    return Path("data") / split / "grobid"


def out_dir(split: str, corpus: str, override: str | None) -> Path:
    return Path(override) if override else Path("runs") / split / "before_after" / corpus


def per_question_path(directory: Path, system: str) -> Path:
    return directory / "per_question" / f"{system.replace('-', '_')}.jsonl"


def library(split: str) -> dict[str, str]:
    """``{paper_id: pdf_hash}`` of every paper in the split's library, both corpora.

    Retrieval runs over the whole split, as in the ``_<split>`` collection the
    fine-tesi arm reads, so the t0 index holds the same papers.
    """
    papers = {}
    for corpus in ("qasper", "qasa"):
        papers.update(json.loads((golden_dir(split, corpus) / "pdf_hash_map.json").read_text()))
    return papers


# --- commands ----------------------------------------------------------------

def load_questions(args) -> tuple[list[dict], dict, dict, bool]:
    gdir = golden_dir(args.split, args.corpus)
    questions, gold_chunks = scorable_questions(gdir, gdir / "pdf_hash_map.json", None, args.seed)
    if args.sample is not None:
        questions = sample_questions(questions, args.sample, args.seed)
    gold_answers = reference_answers(gdir, {q["question_id"] for q in questions})
    return questions, gold_chunks, gold_answers or {}, gold_answers is not None


def append_row(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as f:
        f.write(json.dumps(row, default=str) + "\n")


def t0_system(args):
    from benchmark.studies.t0_adapter import T0System, check_worktree, collection_names

    worktree = Path(args.t0_worktree).resolve()
    commit = check_worktree(worktree, Path.cwd())
    collection, registry = collection_names(f"_{args.split}", args.contextualize)
    print(f"t0 at {commit[:7]} from {worktree}; collections {collection}, {registry}")
    system = T0System(worktree, work_dir(args.split), collection, registry, args.device,
                      args.qdrant_url, args.grobid_url, args.ollama_url,
                      contextualize=args.contextualize,
                      encode_batch_size=getattr(args, "encode_batch_size", None), seed=SEED,
                      compile_reader=args.t0_compile_reader,
                      qa_batch_size=args.t0_qa_batch_size or None)
    return system, collection, registry


def t0_indexed(system, collection: str, registry: str, expected: int) -> int:
    """Chunks in the t0 collection; exits unless every library paper is registered."""
    manager = system.rag.qdrant_manager
    manager.open_connection()
    try:
        client = manager.client
        if not client.collection_exists(collection):
            raise SystemExit(f"{collection} does not exist: run index-t0 first")
        papers = client.count(registry, exact=True).count
        chunks = client.count(collection, exact=True).count
    finally:
        manager.close_connection()
    if papers != expected or not chunks:
        raise SystemExit(f"{collection} holds {papers}/{expected} papers: finish index-t0 first")
    return chunks


def cmd_verify_chunks(args) -> None:
    """t0's chunking against the chunk lists the gold alignment indexes into."""
    from benchmark.studies.t0_adapter import t0_chunk_texts

    texts = t0_chunk_texts(Path(args.t0_worktree).resolve(), work_dir(args.split))
    checked, differ = 0, []
    for corpus in ("qasper", "qasa"):
        gdir = golden_dir(args.split, corpus)
        for paper_id, pdf_hash in json.loads((gdir / "pdf_hash_map.json").read_text()).items():
            current = json.loads((gdir / "chunks" / f"{paper_id}.json").read_text())
            if texts(pdf_hash) != list(enumerate(current)):
                differ.append(f"{corpus}/{paper_id}")
            checked += 1
    print(f"{checked} papers checked, {len(differ)} differ" + (f": {differ}" if differ else ""))
    if differ:
        raise SystemExit(1)


def cmd_index_t0(args) -> None:
    system, collection, registry = t0_system(args)
    papers = library(args.split)
    written = system.index(papers, work_dir(args.split) / "pdf_cache")
    chunks = t0_indexed(system, collection, registry, len(papers))
    print(f"{len(papers)} papers, {chunks} chunks in {collection} ({written} written now)")


def cmd_run(args) -> None:
    questions, gold_chunks, gold_answers, score_answers = load_questions(args)
    out = per_question_path(out_dir(args.split, args.corpus, args.out_dir), args.system)
    done = {r["record"]["question_id"] for r in load_jsonl(out)} if out.exists() else set()
    todo = [q for q in questions if q["question_id"] not in done]
    print(f"{args.system}: {len(questions)} questions, {len(done)} already in {out}, "
          f"{len(todo)} to run on {args.device}")
    if not todo:
        return

    if args.system == "t0":
        system, collection, registry = t0_system(args)
        print(f"querying {collection}: "
              f"{t0_indexed(system, collection, registry, len(library(args.split)))} chunks")

        def answer_one(q):
            answers, rag, extra = system.answer(q["question"])
            row = score_question(q, answers, rag, gold_chunks, gold_answers,
                                 score_answers=score_answers)
            row["latency_s"] = extra["latency_s"]
            row.update(stage_latencies(rag.last_trace))
            row["latency_paraphrase_s"] = extra["latency_paraphrase_s"]
            row["record"]["t0"] = extra["t0"]
            return row
    else:
        from zotero_rag.pipeline import ZoteroRAG

        rag = ZoteroRAG(grobid_url=args.grobid_url, qdrant_url=args.qdrant_url,
                        output_base_dir=str(work_dir(args.split)), model_device=args.device,
                        qdrant_collection_suffix=f"_{args.split}")
        print(f"querying {rag.qdrant_manager.chunk_collection}: {check_corpus_indexed(rag)} chunks")

        def answer_one(q):
            return run_config(rag, [q], BASELINE, gold_chunks, gold_answers,
                              score_answers=score_answers)[0]

    for q in questions[:args.warmup]:
        answer_one(q)
    for i, q in enumerate(todo, 1):
        row = answer_one(q)
        append_row(out, row)
        print(f"[{i}/{len(todo)}] {row['latency_s']:.2f}s {q['question'][:70]}")
    print(f"wrote {out}")


def cmd_compare(args) -> None:
    directory = out_dir(args.split, args.corpus, args.out_dir)
    before_path = Path(args.t0) if args.t0 else per_question_path(directory, "t0")
    after_path = Path(args.fine_tesi) if args.fine_tesi else per_question_path(directory, "fine-tesi")
    results, unpaired = comparison(load_jsonl(before_path), load_jsonl(after_path))
    text = to_markdown(results, unpaired, f"Before/after: {args.split} {args.corpus.upper()}",
                       [f"t0: `{before_path}`", f"fine-tesi: `{after_path}`"])
    target = Path(args.out_file) if args.out_file else directory / "comparison.md"
    target.write_text(text)
    print(text)
    print(f"wrote {target}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)

    def common(p, corpus=True):
        p.add_argument("--split", choices=("dev", "heldout"), required=True)
        if corpus:
            p.add_argument("--corpus", choices=("qasper", "qasa"), required=True)
        p.add_argument("--out-dir", default=None,
                       help="default runs/<split>/before_after/<corpus>")

    def services(p):
        from zotero_rag.device import resolve_device
        p.add_argument("--t0-worktree", help="a clean `git worktree` of the t0 tag")
        p.add_argument("--device", default=resolve_device(None))
        p.add_argument("--qdrant-url", default="http://localhost:6333")
        p.add_argument("--grobid-url", default="http://localhost:8070")
        p.add_argument("--ollama-url", default="http://localhost:11434")
        p.add_argument("--contextualize", action="store_true",
                       help="t0 arm: index and query the contextualized index (_ctx)")
        p.add_argument("--t0-compile-reader", action="store_true",
                       help="t0 arm: keep t0's torch.compile of the reader (fails on MPS "
                            "with the current torch; see t0_adapter._without_torch_compile)")
        p.add_argument("--t0-qa-batch-size", type=int, default=16,
                       help="t0 reader sequences per forward pass. t0's own default, 128 "
                            "fp32 sequences of 512 tokens, swaps a 16GB machine; 16 is the "
                            "current reader's MPS default. Pass 0 for t0's 128.")

    p = commands.add_parser("verify-chunks", help="check t0 chunks equal the aligned ones")
    p.add_argument("--t0-worktree", required=True)
    p.add_argument("--split", choices=("dev", "heldout"), required=True)
    p.set_defaults(func=cmd_verify_chunks)

    p = commands.add_parser("index-t0", help="build the t0 index with t0's own upsert")
    p.add_argument("--split", choices=("dev", "heldout"), required=True)
    services(p)
    p.add_argument("--encode-batch-size", type=int, default=32,
                   help="t0 app default was auto-detect; fixed here, it only changes speed")
    p.set_defaults(func=cmd_index_t0)

    p = commands.add_parser("run", help="answer and score one corpus with one system")
    p.add_argument("--system", choices=SYSTEMS, required=True)
    common(p)
    services(p)
    p.add_argument("--warmup", type=int, default=3, help="questions answered and discarded first")
    p.add_argument("--sample", type=int, default=None, help="smoke test: this many questions")
    p.add_argument("--seed", type=int, default=42, help="for --sample only")
    p.set_defaults(func=cmd_run)

    p = commands.add_parser("compare", help="paired table of the two arms")
    common(p)
    p.add_argument("--t0", help="per-question JSONL of the t0 arm (default: this study's)")
    p.add_argument("--fine-tesi", help="per-question JSONL of the final system (default: this study's)")
    p.add_argument("--out-file", default=None)
    p.set_defaults(func=cmd_compare)

    args = parser.parse_args()
    if args.command in ("index-t0", "run") and getattr(args, "system", "t0") == "t0" \
            and not args.t0_worktree:
        parser.error("the t0 arm needs --t0-worktree")
    return args


def main():
    args = parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
