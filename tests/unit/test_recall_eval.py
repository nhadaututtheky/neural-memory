"""Schema and metric helpers for the offline recall benchmark."""

from __future__ import annotations

import asyncio
from datetime import datetime
from pathlib import Path

from neural_memory.eval.recall_eval import (
    check_thresholds,
    eval_multi_hop,
    hit_at,
    install_eval_determinism,
    judge_update,
    load_json,
    mrr,
    restore_eval_determinism,
    validate_suite,
)

SUITE = Path(__file__).resolve().parents[2] / "benchmarks" / "recall_eval.json"


def test_suite_schema_and_hop2_queries() -> None:
    suite = load_json(SUITE)
    validate_suite(suite)
    assert suite["schema_version"] == "1.0"
    assert len(suite["superseded"]["cases"]) == 40
    assert len(suite["duplicates"]["cases"]) == 16
    assert len(suite["residue"]["cases"]) == 30
    assert sum(1 for case in suite["residue"]["cases"] if case["kind"] == "control") == 6


def test_mrr_and_hit_at() -> None:
    ranks = [1, 2, None, 5]
    assert mrr(ranks) == (1.0 + 0.5 + 0.0 + 0.2) / 4
    assert hit_at(ranks, 1) == 0.25
    assert hit_at(ranks, 5) == 0.75


def test_judge_update_labels() -> None:
    assert judge_update("SQLite then Postgres", "SQLite", "Postgres") == "lead"
    assert judge_update("only SQLite here", "SQLite", "Postgres") == "strict"
    assert judge_update("Postgres then SQLite", "SQLite", "Postgres") == "stale_first"
    assert judge_update("Lisbon", "Lisbon", "") == "correct"
    correction = "We no longer deploy the worker to heroku. We deploy the worker to fly."
    previous = "We deploy the worker to heroku."
    assert (
        judge_update(correction, "fly", "heroku", correction=correction, previous=previous)
        == "strict"
    )
    leaked = correction + "\n" + previous
    assert (
        judge_update(leaked, "fly", "heroku", correction=correction, previous=previous)
        == "stale_first"
    )


def test_multi_hop_coverage_is_repeatable() -> None:
    suite = load_json(SUITE)
    install_eval_determinism(datetime.fromisoformat(suite["reference_time"]))
    asked = datetime.fromisoformat(suite["reference_time"])

    async def _once() -> tuple[float, list[tuple[str, bool]]]:
        row = await eval_multi_hop(suite, asked)
        return row["coverage_at_k"], [(item["id"], item["coverage"]) for item in row["rows"]]

    try:
        first = asyncio.run(_once())
        second = asyncio.run(_once())
        assert first == second
    finally:
        restore_eval_determinism()


def test_eval_determinism_restores_clock_and_ids() -> None:
    import uuid

    from neural_memory.utils import timeutils

    original_uuid4 = uuid.uuid4
    original_utcnow = timeutils.utcnow
    install_eval_determinism(datetime(2026, 7, 15, 12, 0, 0))
    try:
        assert uuid.uuid4 is original_uuid4
        assert timeutils.utcnow is not original_utcnow
    finally:
        restore_eval_determinism()
    assert uuid.uuid4 is original_uuid4
    assert timeutils.utcnow is original_utcnow


def test_threshold_check_reports_regression() -> None:
    quality = {
        "mrr": 0.5,
        "hit_at_k": 1.0,
        "coverage_at_5": 0.5,
        "deprecation_win_rate": 0.3,
        "abstention_accuracy": 1.0,
        "dup_f1": 1.0,
    }
    failures = check_thresholds(quality, None, {"floors": {"mrr": 0.9}})
    assert failures
    assert "mrr" in failures[0]
