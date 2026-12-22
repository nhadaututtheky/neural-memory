"""Tests for the unified memory value score (Phase 3)."""

from __future__ import annotations

from dataclasses import FrozenInstanceError

import pytest

from neural_memory.engine.memory_value import (
    ValueSignals,
    confidence_width,
    net_value,
    record_outcome,
    structural_prior,
    utility_posterior,
    value_per_token,
)


class TestStructuralPrior:
    def test_bounded_for_extremes(self) -> None:
        for signals in (
            ValueSignals(),
            ValueSignals(priority=10, salience=1.0, pinned=True, grounded=True, causal_degree=5),
            ValueSignals(memory_type="todo", priority=0, days_since_access=400),
        ):
            assert 0.05 <= structural_prior(signals) <= 0.95

    def test_protected_and_causal_rank_higher(self) -> None:
        plain = structural_prior(ValueSignals(memory_type="fact"))
        pinned = structural_prior(ValueSignals(memory_type="fact", pinned=True))
        causal = structural_prior(ValueSignals(memory_type="fact", causal_degree=2))
        assert pinned > plain
        assert causal > plain

    def test_type_ordering(self) -> None:
        instruction = structural_prior(ValueSignals(memory_type="instruction"))
        fact = structural_prior(ValueSignals(memory_type="fact"))
        todo = structural_prior(ValueSignals(memory_type="todo"))
        assert instruction > fact > todo

    def test_priority_and_salience_monotonic(self) -> None:
        low = structural_prior(ValueSignals(priority=1, salience=0.0))
        high = structural_prior(ValueSignals(priority=9, salience=0.9))
        assert high > low

    def test_stale_never_accessed_is_penalized(self) -> None:
        fresh = structural_prior(ValueSignals(days_since_access=1))
        stale = structural_prior(ValueSignals(days_since_access=90))
        assert stale < fresh


class TestPosterior:
    def test_no_feedback_returns_prior(self) -> None:
        signals = ValueSignals(priority=7)
        assert utility_posterior(signals) == pytest.approx(structural_prior(signals))

    def test_used_raises_and_wasted_lowers(self) -> None:
        base = ValueSignals(priority=5)
        used = ValueSignals(priority=5, used=5)
        wasted = ValueSignals(priority=5, wasted=5)
        assert utility_posterior(used) > utility_posterior(base)
        assert utility_posterior(wasted) < utility_posterior(base)

    def test_delivered_alone_is_neutral(self) -> None:
        no_delivery = ValueSignals(priority=5)
        delivered = ValueSignals(priority=5, delivered=20)
        assert utility_posterior(no_delivery) == pytest.approx(utility_posterior(delivered))

    def test_confidence_width_shrinks_with_evidence(self) -> None:
        cold = confidence_width(ValueSignals())
        warm = confidence_width(ValueSignals(used=20, wasted=5))
        assert warm < cold


class TestNetValue:
    def test_cost_lowers_value(self) -> None:
        signals = ValueSignals(memory_type="decision", priority=8)
        assert net_value(signals, token_cost=5000) < net_value(signals, token_cost=10)

    def test_bounded(self) -> None:
        for cost in (0, 10, 100_000):
            assert 0.0 <= net_value(ValueSignals(), token_cost=cost) <= 1.0

    def test_value_per_token_ordering(self) -> None:
        assert value_per_token(0.8, 100) > value_per_token(0.8, 1000)
        assert value_per_token(0.8, 0) > 0.0


def test_signals_are_frozen() -> None:
    signals = ValueSignals()
    with pytest.raises(FrozenInstanceError):
        signals.priority = 9  # type: ignore[misc]


class TestRecordOutcome:
    def test_success_bumps_used(self) -> None:
        meta = {"a": 1}
        updated = record_outcome(meta, success=True)
        assert updated["_used"] == 1
        assert "_wasted" not in updated
        assert meta == {"a": 1}

    def test_failure_bumps_wasted(self) -> None:
        assert record_outcome({"_wasted": 2}, success=False)["_wasted"] == 3

    def test_garbage_counters_do_not_crash(self) -> None:
        assert record_outcome({"_used": "many"}, success=True)["_used"] == 1
