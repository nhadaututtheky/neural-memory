"""Tests for the recall-contract probe corpus and runner."""

from __future__ import annotations

import json
from dataclasses import FrozenInstanceError
from pathlib import Path

import pytest

from scripts.benchmark.recall_contract_probes import (
    Probe,
    ProbeResult,
    aggregate_mode_metrics,
    load_probes,
    p95,
    summarize_by_probe,
)

_REPO_ROOT = Path(__file__).resolve().parents[2]
_RUNNER = _REPO_ROOT / "scripts" / "benchmark" / "recall_contract_probes.py"


def _write(tmp_path: Path, payload: dict) -> Path:
    path = tmp_path / "probes.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def _valid_payload() -> dict:
    return {
        "version": 1,
        "probes": [
            {
                "id": "rare-1",
                "kind": "rare_identifier",
                "query": "where is NM_REQUIRE_EMBEDDING set",
                "memories": ["NM_REQUIRE_EMBEDDING forces the embedding backend"],
                "gold_memory_indices": [0],
                "modes": ["default"],
            },
            {
                "id": "multi-1",
                "kind": "multi_hop",
                "query": "where is pay.theio.vn served",
                "memories": [
                    "pay.theio.vn is served by the xlabs-pay worker",
                    "pay-hub is retired and has no route",
                ],
                "gold_memory_indices": [0, 1],
                "modes": ["default", "deep"],
            },
        ],
    }


class TestLoadProbes:
    def test_loads_valid_corpus(self, tmp_path: Path) -> None:
        probes = load_probes(_write(tmp_path, _valid_payload()))
        assert [p.id for p in probes] == ["rare-1", "multi-1"]
        assert probes[1].modes == ("default", "deep")

    def test_rejects_duplicate_ids(self, tmp_path: Path) -> None:
        payload = _valid_payload()
        payload["probes"][1]["id"] = "rare-1"
        with pytest.raises(ValueError, match="duplicate"):
            load_probes(_write(tmp_path, payload))

    def test_rejects_out_of_range_gold(self, tmp_path: Path) -> None:
        payload = _valid_payload()
        payload["probes"][0]["gold_memory_indices"] = [3]
        with pytest.raises(ValueError, match="gold"):
            load_probes(_write(tmp_path, payload))

    def test_rejects_unknown_mode(self, tmp_path: Path) -> None:
        payload = _valid_payload()
        payload["probes"][0]["modes"] = ["turbo"]
        with pytest.raises(ValueError, match="mode"):
            load_probes(_write(tmp_path, payload))

    def test_rejects_empty_corpus(self, tmp_path: Path) -> None:
        with pytest.raises(ValueError, match="empty"):
            load_probes(_write(tmp_path, {"version": 1, "probes": []}))

    def test_rejects_empty_memories(self, tmp_path: Path) -> None:
        payload = _valid_payload()
        payload["probes"][0]["memories"] = []
        with pytest.raises(ValueError, match="memories"):
            load_probes(_write(tmp_path, payload))


class TestAggregate:
    def _result(self, mode: str, hit: bool, tokens: int, latency: float) -> ProbeResult:
        return ProbeResult(
            probe_id=f"{mode}-{tokens}-{hit}",
            kind="decision",
            mode=mode,
            hit=hit,
            recall_at_3=1.0 if hit else 0.0,
            tokens=tokens,
            latency_ms=latency,
        )

    def test_groups_by_mode(self) -> None:
        results = [
            self._result("default", True, 100, 10.0),
            self._result("default", False, 300, 30.0),
            self._result("deep", True, 500, 50.0),
        ]
        metrics = aggregate_mode_metrics(results)
        assert metrics["default"]["count"] == 2
        assert metrics["default"]["hit_rate"] == 0.5
        assert metrics["default"]["total_tokens"] == 400
        assert metrics["deep"]["count"] == 1

    def test_empty(self) -> None:
        assert aggregate_mode_metrics([]) == {}

    def test_p95(self) -> None:
        assert p95([]) == 0.0
        assert p95([1.0]) == 1.0
        assert p95([float(i) for i in range(1, 101)]) == pytest.approx(95.05, abs=0.2)


class TestSummarizeByProbe:
    def test_averages_repeats(self) -> None:
        rows = [
            ProbeResult("p", "decision", "default", True, 1.0, 100, 10.0),
            ProbeResult("p", "decision", "default", False, 0.0, 300, 30.0),
            ProbeResult("p", "decision", "deep", True, 1.0, 500, 50.0),
        ]
        summary = summarize_by_probe(rows)
        by_mode = {row["mode"]: row for row in summary}
        assert by_mode["default"]["runs"] == 2
        assert by_mode["default"]["hit_rate"] == 0.5
        assert by_mode["default"]["mean_recall_at_3"] == 0.5
        assert by_mode["default"]["median_tokens"] == 200
        assert by_mode["deep"]["runs"] == 1


class TestNoContractImport:
    def test_runner_does_not_import_select_mode(self) -> None:
        source = _RUNNER.read_text(encoding="utf-8")
        assert "select_mode" not in source
        assert "engine.recall_contract" not in source
        assert "import recall_contract" not in source


def test_probe_is_frozen() -> None:
    probe = Probe(
        id="p",
        kind="decision",
        query="q",
        memories=("m",),
        gold_memory_indices=(0,),
        modes=("default",),
    )
    with pytest.raises(FrozenInstanceError):
        probe.id = "other"  # type: ignore[misc]
