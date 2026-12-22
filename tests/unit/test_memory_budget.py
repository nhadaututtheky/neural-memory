"""Tests for the opt-in memory budget planner (Phase 6)."""

from __future__ import annotations

import math
from typing import Any

from neural_memory.engine.memory_budget import (
    BudgetLimits,
    BudgetReason,
    StoredMemory,
    plan_budget,
    select_evictions,
    select_strategies,
)


def _mem(
    fiber_id: str,
    *,
    tokens: int = 100,
    value: float = 0.5,
    protected: bool = False,
) -> StoredMemory:
    return StoredMemory(fiber_id=fiber_id, tokens=tokens, value=value, protected=protected)


class TestPlanBudget:
    def test_disabled_always_admits_and_never_evicts(self) -> None:
        decision = plan_budget(
            [_mem("a"), _mem("b")],
            incoming=_mem("new", value=0.0),
            limits=BudgetLimits(enabled=False, max_tokens=1),
        )
        assert decision.admit is True
        assert decision.evict_ids == ()
        assert decision.reason is BudgetReason.DISABLED

    def test_within_budget_admits(self) -> None:
        decision = plan_budget(
            [_mem("a")],
            incoming=_mem("new"),
            limits=BudgetLimits(enabled=True, max_tokens=10_000, max_fibers=10),
        )
        assert decision.admit is True
        assert decision.evict_ids == ()
        assert decision.reason is BudgetReason.WITHIN_BUDGET

    def test_over_token_budget_evicts_cheapest_first(self) -> None:
        stored = [
            _mem("strong", value=0.9),
            _mem("cheap", value=0.1),
            _mem("mid", value=0.5),
        ]
        decision = plan_budget(
            stored,
            limits=BudgetLimits(enabled=True, max_tokens=100, max_fibers=100),
        )
        assert decision.reason is BudgetReason.EVICTION_PLAN
        assert decision.evict_ids == ("cheap", "mid")
        assert decision.reclaimed_tokens == 200

    def test_protected_is_never_evicted(self) -> None:
        stored = [
            _mem("protected", value=0.0, protected=True),
            _mem("cheap", value=0.1),
        ]
        decision = plan_budget(
            stored,
            limits=BudgetLimits(enabled=True, max_tokens=150, max_fibers=100),
        )
        assert "protected" not in decision.evict_ids
        assert decision.evict_ids == ("cheap",)

    def test_count_overflow_evicts_by_count(self) -> None:
        stored = [_mem("a"), _mem("b"), _mem("c"), _mem("d")]
        decision = plan_budget(
            stored,
            limits=BudgetLimits(enabled=True, max_tokens=10_000, max_fibers=2),
        )
        assert len(decision.evict_ids) == 2

    def test_incoming_admitted_when_worth_more_than_eviction(self) -> None:
        stored = [_mem("cheap", value=0.1), _mem("mid", value=0.5)]
        decision = plan_budget(
            stored,
            incoming=_mem("new", value=0.9),
            limits=BudgetLimits(enabled=True, max_tokens=150, max_fibers=100),
        )
        assert decision.admit is True
        assert decision.reason is BudgetReason.ADMIT_AND_EVICT
        assert decision.evict_ids

    def test_incoming_rejected_when_worth_less_than_eviction(self) -> None:
        stored = [_mem("strong", value=0.9)]
        decision = plan_budget(
            stored,
            incoming=_mem("weak", value=0.1),
            limits=BudgetLimits(enabled=True, max_tokens=150, max_fibers=100),
        )
        assert decision.admit is False
        assert decision.evict_ids == ()
        assert decision.reason is BudgetReason.INCOMING_BELOW_EVICTION_VALUE

    def test_incoming_below_min_value_is_rejected(self) -> None:
        stored = [_mem("strong", value=0.9)]
        decision = plan_budget(
            stored,
            incoming=_mem("tiny", value=0.01),
            limits=BudgetLimits(enabled=True, max_tokens=150, min_value=0.05),
        )
        assert decision.admit is False
        assert decision.reason is BudgetReason.INCOMING_BELOW_MIN_VALUE

    def test_no_evictable_capacity_rejects_incoming(self) -> None:
        stored = [_mem("p1", protected=True), _mem("p2", protected=True)]
        decision = plan_budget(
            stored,
            incoming=_mem("new", value=0.9),
            limits=BudgetLimits(enabled=True, max_tokens=150),
        )
        assert decision.admit is False
        assert decision.evict_ids == ()
        assert decision.reason is BudgetReason.NO_EVICTABLE_CAPACITY

    def test_count_only_overflow_evicts_lowest_value(self) -> None:
        stored = [
            _mem("empty-low", tokens=0, value=0.05),
            _mem("rich", tokens=100, value=0.9),
        ]
        decision = plan_budget(
            stored,
            limits=BudgetLimits(enabled=True, max_tokens=10_000, max_fibers=1),
        )
        assert decision.evict_ids == ("empty-low",)

    def test_incoming_must_beat_the_best_evicted(self) -> None:
        stored = [
            _mem("cheap", value=0.2),
            _mem("mid", value=0.5),
            _mem("strong", value=0.9),
        ]
        decision = plan_budget(
            stored,
            incoming=_mem("incoming", value=0.6),
            limits=BudgetLimits(enabled=True, max_tokens=100, max_fibers=100),
        )
        assert decision.admit is False
        assert decision.reason is BudgetReason.INCOMING_BELOW_EVICTION_VALUE

    def test_garbage_inputs_do_not_crash(self) -> None:
        garbage = StoredMemory(fiber_id=123, tokens=-5, value=math.nan)  # type: ignore[arg-type]
        decision = plan_budget(
            [garbage],
            incoming=garbage,
            limits=BudgetLimits(enabled=True, max_tokens=0, max_fibers=0),
        )
        assert isinstance(decision.admit, bool)
        limits = BudgetLimits(max_tokens="lots", max_fibers=-1, min_value=math.inf)  # type: ignore[arg-type]
        assert limits.max_fibers == 0
        assert limits.max_tokens == 2_000_000

    def test_inputs_are_not_mutated(self) -> None:
        stored = [_mem("a", tokens=500)]
        before = list(stored)
        plan_budget(stored, limits=BudgetLimits(enabled=True, max_tokens=100))
        assert stored == before


class TestSelectEvictions:
    def test_disabled_returns_empty(self) -> None:
        assert select_evictions([_mem("a")], limits=BudgetLimits(enabled=False)) == ()

    def test_within_budget_returns_empty(self) -> None:
        limits = BudgetLimits(enabled=True, max_tokens=10_000, max_fibers=10)
        assert select_evictions([_mem("a")], limits=limits) == ()

    def test_returns_cheapest_first(self) -> None:
        stored = [_mem("strong", value=0.9), _mem("cheap", value=0.1)]
        limits = BudgetLimits(enabled=True, max_tokens=150, max_fibers=10)
        evicted = select_evictions(stored, limits=limits)
        assert [m.fiber_id for m in evicted] == ["cheap"]


class TestSelectStrategies:
    def test_disabled_returns_every_strategy(self) -> None:
        from neural_memory.engine.consolidation import ConsolidationStrategy

        selected = select_strategies({}, enabled=False)
        assert set(selected) == {s for s in ConsolidationStrategy if s.value != "all"}

    def test_enabled_prunes_workless_strategies(self) -> None:
        from neural_memory.engine.consolidation import ConsolidationStrategy

        selected = select_strategies(
            {"fibers": 1, "typed_memories": 0, "expired": 0, "fiber_stages": {}}, enabled=True
        )
        assert ConsolidationStrategy.DECAY in selected
        assert ConsolidationStrategy.PRUNE in selected
        assert ConsolidationStrategy.COMPRESS not in selected
        assert ConsolidationStrategy.GC not in selected
        assert ConsolidationStrategy.MERGE not in selected
        assert ConsolidationStrategy.MATURE not in selected

    def test_empty_stats_returns_full_list(self) -> None:
        from neural_memory.engine.consolidation import ConsolidationStrategy

        selected = select_strategies({}, enabled=True)
        assert set(selected) == {s for s in ConsolidationStrategy if s.value != "all"}

    def test_enabled_adds_gc_when_garbage_or_expired(self) -> None:
        from neural_memory.engine.consolidation import ConsolidationStrategy

        assert ConsolidationStrategy.GC in select_strategies({"expired": 3}, enabled=True)
        assert ConsolidationStrategy.GC in select_strategies({"gc_candidates": 2}, enabled=True)

    def test_enabled_adds_age_and_type_driven_strategies(self) -> None:
        from neural_memory.engine.consolidation import ConsolidationStrategy

        staged = select_strategies({"fibers": 200, "fiber_stages": {"semantic": 10}}, enabled=True)
        assert ConsolidationStrategy.COMPRESS in staged
        assert ConsolidationStrategy.MERGE in staged
        typed = select_strategies({"typed_memories": 5}, enabled=True)
        assert ConsolidationStrategy.MATURE in typed
        assert ConsolidationStrategy.ESSENCE_BACKFILL in typed

    def test_empty_brain_keeps_only_core_strategies(self) -> None:
        from neural_memory.engine.consolidation import ConsolidationStrategy

        selected = select_strategies({"fibers": 0, "typed_memories": 0}, enabled=True)
        assert set(selected) == {
            ConsolidationStrategy.DECAY,
            ConsolidationStrategy.PRUNE,
            ConsolidationStrategy.LIFECYCLE,
            ConsolidationStrategy.PROCESS_TOOL_EVENTS,
        }

    def test_invalid_stat_values_are_unknown_not_zero(self) -> None:
        from neural_memory.engine.consolidation import ConsolidationStrategy

        selected = select_strategies({"expired": None, "fibers": "many"}, enabled=True)
        assert ConsolidationStrategy.GC in selected

    def test_garbage_stats_fall_back_safely(self) -> None:
        selected = select_strategies(
            {"fibers": "many", "expired": None, "avg_age_days": math.nan}, enabled=True
        )
        assert selected


class TestAdaptiveStrategyRun:
    async def test_adaptive_selection_prunes_workless_strategies(self) -> None:
        from neural_memory.core.brain import Brain
        from neural_memory.engine.consolidation import (
            ConsolidationConfig,
            ConsolidationEngine,
            ConsolidationStrategy,
        )
        from neural_memory.storage.memory_store import InMemoryStorage

        storage = InMemoryStorage()
        brain = Brain.create(name="adaptive")
        await storage.save_brain(brain)
        storage.set_brain(brain.id)
        engine = ConsolidationEngine(storage, ConsolidationConfig(adaptive_strategy=True))
        ran: list[ConsolidationStrategy] = []

        async def _record(
            strategy: ConsolidationStrategy, report: object, reference_time: object, dry_run: bool
        ) -> None:
            ran.append(strategy)

        engine._run_strategy = _record  # type: ignore[method-assign]
        await engine.run(strategies=[ConsolidationStrategy.ALL], dry_run=True)

        assert ConsolidationStrategy.DECAY in ran
        assert ConsolidationStrategy.PRUNE in ran
        assert ConsolidationStrategy.COMPRESS not in ran
        assert ConsolidationStrategy.MERGE not in ran


async def _budget_storage(count: int = 2) -> Any:
    from neural_memory.core.brain import Brain
    from neural_memory.core.fiber import Fiber
    from neural_memory.core.neuron import Neuron, NeuronType
    from neural_memory.storage.memory_store import InMemoryStorage

    storage = InMemoryStorage()
    brain = Brain.create(name="budget")
    await storage.save_brain(brain)
    storage.set_brain(brain.id)
    for index in range(count):
        neuron = Neuron(
            id=f"n-{index}",
            type=NeuronType.CONCEPT,
            content=f"deployment note {index} with enough words to cost real tokens",
        )
        await storage.add_neuron(neuron)
        fiber = Fiber(
            id=f"f-{index}",
            neuron_ids={neuron.id},
            synapse_ids=set(),
            anchor_neuron_id=neuron.id,
        )
        await storage.add_fiber(fiber)
    return storage


class TestBudgetSleep:
    async def test_eviction_is_opt_in(self) -> None:
        from neural_memory.engine.consolidation import (
            ConsolidationConfig,
            ConsolidationEngine,
            ConsolidationStrategy,
        )

        storage = await _budget_storage()
        config = ConsolidationConfig(budget_max_tokens=1)
        report = await ConsolidationEngine(storage, config).run(
            strategies=[ConsolidationStrategy.BUDGET]
        )

        budget = report.extra["budget"]
        assert budget["evict"] == 2
        assert budget["applied"] == 0
        stored = await storage.get_fiber("f-0")
        assert stored is not None
        assert "_gc_archived" not in stored.metadata

    async def test_apply_is_opt_in_and_capped(self) -> None:
        from neural_memory.engine.consolidation import (
            ConsolidationConfig,
            ConsolidationEngine,
            ConsolidationStrategy,
        )

        storage = await _budget_storage()
        config = ConsolidationConfig(
            budget_auto_apply=True,
            budget_apply_cap=1,
            budget_max_tokens=1,
        )
        report = await ConsolidationEngine(storage, config).run(
            strategies=[ConsolidationStrategy.BUDGET]
        )

        assert report.extra["budget"]["applied"] == 1
        archived: list[str] = []
        for fiber_id in ("f-0", "f-1"):
            stored = await storage.get_fiber(fiber_id)
            if stored is not None and stored.metadata.get("_gc_archived"):
                archived.append(fiber_id)
        assert archived == ["f-0"]

    async def test_hot_and_boundary_memories_are_protected(self) -> None:
        from neural_memory.core.memory_types import MemoryType, Priority, TypedMemory
        from neural_memory.engine.consolidation import (
            ConsolidationConfig,
            ConsolidationEngine,
            ConsolidationStrategy,
        )

        storage = await _budget_storage()
        await storage.add_typed_memory(
            TypedMemory(
                fiber_id="f-0",
                memory_type=MemoryType.BOUNDARY,
                priority=Priority.NORMAL,
                tier="hot",
            )
        )
        config = ConsolidationConfig(
            budget_auto_apply=True,
            budget_apply_cap=5,
            budget_max_tokens=1,
        )
        report = await ConsolidationEngine(storage, config).run(
            strategies=[ConsolidationStrategy.BUDGET]
        )

        protected = await storage.get_fiber("f-0")
        assert protected is not None
        assert "_gc_archived" not in protected.metadata
        evicted = await storage.get_fiber("f-1")
        assert evicted is not None
        assert evicted.metadata["_gc_archived"] is True
        assert report.extra["budget"]["applied"] == 1

    async def test_archived_fibers_are_not_reselected(self) -> None:
        from neural_memory.engine.consolidation import (
            ConsolidationConfig,
            ConsolidationEngine,
            ConsolidationStrategy,
        )

        storage = await _budget_storage()
        config = ConsolidationConfig(
            budget_auto_apply=True,
            budget_apply_cap=1,
            budget_max_tokens=1,
        )
        engine = ConsolidationEngine(storage, config)
        first = await engine.run(strategies=[ConsolidationStrategy.BUDGET])
        second = await engine.run(strategies=[ConsolidationStrategy.BUDGET])

        assert first.extra["budget"]["applied"] == 1
        assert second.extra["budget"]["applied"] == 1
        archived: list[str] = []
        for fiber_id in ("f-0", "f-1"):
            stored = await storage.get_fiber(fiber_id)
            if stored is not None and stored.metadata.get("_gc_archived"):
                archived.append(fiber_id)
        assert archived == ["f-0", "f-1"]

    async def test_hot_memory_is_protected_beyond_the_typed_scan_cap(self) -> None:
        from neural_memory.core.brain import Brain
        from neural_memory.core.fiber import Fiber
        from neural_memory.core.memory_types import MemoryType, Priority, TypedMemory
        from neural_memory.core.neuron import Neuron, NeuronType
        from neural_memory.engine.consolidation import (
            ConsolidationConfig,
            ConsolidationEngine,
            ConsolidationStrategy,
        )
        from neural_memory.storage.memory_store import InMemoryStorage

        storage = InMemoryStorage()
        brain = Brain.create(name="budget-cap")
        await storage.save_brain(brain)
        storage.set_brain(brain.id)
        for index in range(1001):
            neuron = Neuron(
                id=f"n-{index}",
                type=NeuronType.CONCEPT,
                content=f"note {index} with some words to cost tokens",
            )
            await storage.add_neuron(neuron)
            fiber = Fiber(
                id=f"f-{index}",
                neuron_ids={neuron.id},
                synapse_ids=set(),
                anchor_neuron_id=neuron.id,
            )
            await storage.add_fiber(fiber)
        # HOT on the last row: past the 1000-row cap of the general typed scan.
        await storage.add_typed_memory(
            TypedMemory(
                fiber_id="f-1000",
                memory_type=MemoryType.BOUNDARY,
                priority=Priority.NORMAL,
                tier="hot",
            )
        )

        config = ConsolidationConfig(
            budget_auto_apply=True,
            budget_apply_cap=5,
            budget_max_tokens=1,
        )
        report = await ConsolidationEngine(storage, config).run(
            strategies=[ConsolidationStrategy.BUDGET]
        )

        protected = await storage.get_fiber("f-1000")
        assert protected is not None
        assert "_gc_archived" not in protected.metadata
        assert report.extra["budget"]["evict"] == 1000
