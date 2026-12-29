import random

import pytest

from benchmark.metrics.retrieval_metrics import bootstrap_ci
from benchmark.studies.before_after import (
    by_question_id,
    compare_metric,
    comparison,
    paired,
    to_markdown,
)
from benchmark.studies.t0_adapter import collection_names, retrieval_order


def row(qid, question, **metrics):
    return {**metrics, "record": {"question_id": qid, "question": question}}


def test_pairing_is_by_question_id_even_when_texts_repeat():
    # Same text, different papers: pairing by text would cross them.
    before = [row("a", "What dataset?", recall=0.0), row("b", "What dataset?", recall=1.0)]
    after = [row("b", "What dataset?", recall=1.0), row("a", "What dataset?", recall=1.0)]
    result = compare_metric(by_question_id(before), by_question_id(after), ["a", "b"], "recall")
    assert result["delta"] == 0.5
    assert (result["before"], result["after"]) == (0.5, 1.0)


def test_repeated_question_id_is_an_error():
    with pytest.raises(ValueError):
        by_question_id([row("a", "q"), row("a", "q")])


def test_unpaired_ids_are_reported_and_left_out():
    results, unpaired = comparison([row("a", "q", m=0.0), row("b", "q", m=0.0)],
                                   [row("b", "q", m=1.0), row("c", "q", m=1.0)], metrics=("m",))
    assert unpaired == ["a", "c"]
    assert results[0]["n"] == 1 and results[0]["delta"] == 1.0


def test_metric_missing_on_one_arm_is_not_compared():
    before = by_question_id([row("a", "q", answer_f1=0.1), row("b", "q", answer_f1=0.2)])
    after = by_question_id([row("a", "q", answer_f1=0.3), row("b", "q")])
    assert compare_metric(before, after, *paired(before, after)[:1], "answer_f1") is None


def test_paired_bootstrap_is_seeded_and_separates_only_when_ci_excludes_zero():
    rng = random.Random(1)
    ids = [str(i) for i in range(200)]
    before = {q: {"m": rng.random()} for q in ids}
    shifted = {q: {"m": before[q]["m"] + 0.1 + rng.gauss(0, 0.05)} for q in ids}
    noisy = {q: {"m": before[q]["m"] + rng.gauss(0, 0.05)} for q in ids}

    up = compare_metric(before, shifted, ids, "m")
    assert up == compare_metric(before, shifted, ids, "m")  # seed 0, deterministic
    assert (up["ci_low"], up["ci_high"]) == bootstrap_ci(
        [shifted[q]["m"] - before[q]["m"] for q in ids], resamples=10000, seed=0)
    assert up["ci_low"] < up["delta"] < up["ci_high"] and up["separates"]
    flat = compare_metric(before, noisy, ids, "m")
    assert flat["ci_low"] < 0 < flat["ci_high"] and not flat["separates"]


def test_markdown_has_one_line_per_metric_with_both_means():
    results, unpaired = comparison([row("a", "q", m=0.0, highlighted_chars=100.0)],
                                   [row("a", "q", m=1.0, highlighted_chars=50.0)],
                                   metrics=("m", "highlighted_chars"))
    text = to_markdown(results, unpaired, "t", [])
    assert "| m | 0.000 | 1.000 | +1.000 | [1.000, 1.000] | yes |" in text
    assert "| highlighted_chars | 100.0 | 50.0 | -50.0 |" in text


def test_t0_retrieval_order_is_best_first_with_ties_in_merge_order():
    # t0 hands the reranker its merged list in ascending score order.
    ascending = [("x", 0.1), ("first", 0.5), ("second", 0.5), ("y", 0.9)]
    assert [c for c, _ in retrieval_order(ascending)] == ["y", "first", "second", "x"]


def test_t0_collections_never_collide_with_the_final_systems():
    names = collection_names("_dev", False) + collection_names("_dev", True)
    assert all(n.startswith("t0_") for n in names) and len(set(names)) == 4
