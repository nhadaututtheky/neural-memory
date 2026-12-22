"""Tests for the BM25/IDF channel ablation (P1-T5)."""

from __future__ import annotations

from neural_memory.core.brain import BrainConfig
from scripts.benchmark.recall_channels import (
    THRESHOLD_P95_REGRESSION,
    THRESHOLD_RARE_GAIN,
    channel_configs,
    recommend_channel_config,
)


class TestChannelConfigs:
    def test_four_configs_with_expected_flags(self) -> None:
        configs = channel_configs()
        assert set(configs) == {"baseline", "idf", "bm25", "both"}
        assert configs["baseline"].idf_anchor_enabled is False
        assert configs["baseline"].bm25_enabled is False
        assert configs["idf"].idf_anchor_enabled is True
        assert configs["idf"].bm25_enabled is False
        assert configs["bm25"].bm25_enabled is True
        assert configs["bm25"].idf_anchor_enabled is False
        assert configs["both"].bm25_enabled is True
        assert configs["both"].idf_anchor_enabled is True

    def test_base_config_is_not_mutated(self) -> None:
        base = BrainConfig()
        configs = channel_configs(base)
        assert base.idf_anchor_enabled is False
        assert base.bm25_enabled is False
        assert configs["both"] is not base


class TestRecommendation:
    def _report(self, rare: float, p95: float) -> dict[str, float]:
        return {"rare_recall_at_3": rare, "p95_latency_ms": p95}

    def test_keeps_baseline_without_gain(self) -> None:
        reports = {
            "baseline": self._report(0.60, 10.0),
            "idf": self._report(0.62, 10.0),
        }
        assert recommend_channel_config(reports) == "baseline"

    def test_adopts_channel_with_gain_and_acceptable_latency(self) -> None:
        reports = {
            "baseline": self._report(0.60, 10.0),
            "idf": self._report(0.60 + THRESHOLD_RARE_GAIN, 10.0 * (1 + THRESHOLD_P95_REGRESSION)),
        }
        assert recommend_channel_config(reports) == "idf"

    def test_rejects_channel_when_latency_regresses(self) -> None:
        reports = {
            "baseline": self._report(0.60, 10.0),
            "bm25": self._report(0.80, 20.0),
        }
        assert recommend_channel_config(reports) == "baseline"

    def test_picks_best_qualifying_channel(self) -> None:
        reports = {
            "baseline": self._report(0.60, 10.0),
            "idf": self._report(0.70, 10.0),
            "bm25": self._report(0.75, 10.0),
            "both": self._report(0.90, 30.0),
        }
        assert recommend_channel_config(reports) == "bm25"
