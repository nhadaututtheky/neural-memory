"""Wiring tests: unified value in heat scoring and prune protection (Phase 3)."""

from __future__ import annotations

from dataclasses import replace

from neural_memory.core.fiber import Fiber
from neural_memory.engine.compression import CompressionConfig, calculate_heat_score
from neural_memory.engine.memory_value import fiber_value
from neural_memory.utils.timeutils import utcnow

_THRESHOLD = 0.75


def _fiber(metadata: dict | None = None, *, pinned: bool = False) -> Fiber:
    fiber = Fiber.create(
        neuron_ids={"n1"},
        synapse_ids=set(),
        anchor_neuron_id="n1",
        metadata=metadata or {},
    )
    return replace(fiber, pinned=True) if pinned else fiber


def test_heat_without_value_is_unchanged() -> None:
    now = utcnow()
    kwargs = {
        "last_accessed_at": now,
        "access_count": 3,
        "priority": 6,
        "reference_time": now,
        "config": CompressionConfig(),
    }
    assert calculate_heat_score(**kwargs) == calculate_heat_score(**kwargs, value_score=None)


def test_high_value_raises_heat_and_zero_lowers_it() -> None:
    now = utcnow()
    kwargs = {
        "last_accessed_at": now,
        "access_count": 3,
        "priority": 6,
        "reference_time": now,
        "config": CompressionConfig(),
    }
    base = calculate_heat_score(**kwargs)
    assert calculate_heat_score(**kwargs, value_score=1.0) > base
    assert calculate_heat_score(**kwargs, value_score=0.0) < base


def test_value_ordering_by_signal() -> None:
    high = _fiber({"type": "instruction", "priority": 9, "salience": 0.8})
    low = _fiber({"type": "todo", "priority": 1})
    assert fiber_value(high) > fiber_value(low)


def test_pinned_fiber_ranks_above_unpinned() -> None:
    plain = _fiber({"type": "fact"})
    pinned = _fiber({"type": "fact"}, pinned=True)
    assert fiber_value(pinned) > fiber_value(plain)


def test_protection_threshold_only_for_strong_fibers() -> None:
    strong = _fiber(
        {"type": "decision", "priority": 9, "salience": 0.9, "_grounded": True},
        pinned=True,
    )
    weak = _fiber({"type": "todo", "priority": 0})
    assert fiber_value(strong) >= _THRESHOLD
    assert fiber_value(weak) < _THRESHOLD
