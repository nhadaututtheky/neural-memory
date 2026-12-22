"""Tests for the opt-in DISTILL consolidation strategy (Phase 7)."""

from __future__ import annotations

from datetime import timedelta
from typing import Any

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
from neural_memory.utils.timeutils import utcnow


async def _add_memory(
    storage: InMemoryStorage,
    fiber_id: str,
    *,
    tags: set[str],
    memory_type: MemoryType,
    metadata: dict[str, Any] | None = None,
) -> Fiber:
    neuron = Neuron(
        id=f"n-{fiber_id}",
        type=NeuronType.CONCEPT,
        content=f"evidence for {fiber_id} because the token expired",
    )
    await storage.add_neuron(neuron)
    fiber = Fiber(
        id=fiber_id,
        neuron_ids={neuron.id},
        synapse_ids=set(),
        anchor_neuron_id=neuron.id,
        agent_tags=tags,
        metadata=metadata or {},
    )
    await storage.add_fiber(fiber)
    await storage.add_typed_memory(
        TypedMemory(fiber_id=fiber_id, memory_type=memory_type, priority=Priority.NORMAL)
    )
    return fiber


async def _storage() -> InMemoryStorage:
    storage = InMemoryStorage()
    brain = Brain.create(name="distill")
    await storage.save_brain(brain)
    storage.set_brain(brain.id)
    # Support is homogeneous (error); the global no-rule baseline is "fact",
    # so the rule can only be accepted by a real held-out gain.
    for index in range(4):
        await _add_memory(storage, f"auth-{index}", tags={"auth"}, memory_type=MemoryType.ERROR)
    for index in range(6):
        await _add_memory(storage, f"misc-{index}", tags={"misc"}, memory_type=MemoryType.FACT)
    return storage


def _rule_metadata(topic: str, *, strength: float, days_old: float) -> dict[str, Any]:
    return {
        "topic": topic,
        "advice": "old advice",
        "support": 2,
        "accuracy": 0.5,
        "strength": strength,
        "last_reinforced_at": (utcnow() - timedelta(days=days_old)).isoformat(),
    }


class TestDistillStrategy:
    async def test_report_only_by_default(self) -> None:
        storage = await _storage()
        report = await ConsolidationEngine(storage).run(strategies=[ConsolidationStrategy.DISTILL])
        distill = report.extra["distill"]
        assert distill["candidates"] >= 1
        assert distill["rules_created"] == 0
        assert not [f for f in await storage.get_fibers(limit=100) if "_rule" in f.metadata]

    async def test_rules_created_only_when_enabled(self) -> None:
        storage = await _storage()
        config = ConsolidationConfig(distill_enabled=True, distill_min_support=2)
        report = await ConsolidationEngine(storage, config).run(
            strategies=[ConsolidationStrategy.DISTILL]
        )
        assert report.extra["distill"]["rules_created"] >= 1
        rule_fibers = [f for f in await storage.get_fibers(limit=100) if "_rule" in f.metadata]
        assert rule_fibers
        rule = rule_fibers[0].metadata["_rule"]
        assert rule["topic"] == "auth"
        assert rule["strength"] > 0

    async def test_decay_only_when_enabled_and_marks_dropped_rules(self) -> None:
        storage = await _storage()
        await _add_memory(
            storage,
            "rule-old",
            tags={"policy"},
            memory_type=MemoryType.INSTRUCTION,
            metadata={"_rule": _rule_metadata("legacy", strength=0.1, days_old=120)},
        )

        report = await ConsolidationEngine(storage).run(strategies=[ConsolidationStrategy.DISTILL])
        assert report.extra["distill"]["rules_decayed"] == 0

        config = ConsolidationConfig(distill_enabled=True, distill_min_support=2)
        report = await ConsolidationEngine(storage, config).run(
            strategies=[ConsolidationStrategy.DISTILL]
        )
        assert report.extra["distill"]["rules_dropped"] >= 1
        stored = await storage.get_fiber("rule-old")
        assert stored is not None
        assert stored.metadata["_rule"]["strength"] < 0.1
        assert stored.metadata.get("_rule_expired") is True

    async def test_reaccepted_topic_reinforces_instead_of_decaying(self) -> None:
        storage = await _storage()
        await _add_memory(
            storage,
            "rule-auth",
            tags={"policy"},
            memory_type=MemoryType.INSTRUCTION,
            metadata={"_rule": _rule_metadata("auth", strength=0.3, days_old=60)},
        )

        config = ConsolidationConfig(distill_enabled=True, distill_min_support=2)
        report = await ConsolidationEngine(storage, config).run(
            strategies=[ConsolidationStrategy.DISTILL]
        )

        assert report.extra["distill"]["rules_reinforced"] >= 1
        stored = await storage.get_fiber("rule-auth")
        assert stored is not None
        assert stored.metadata["_rule"]["strength"] > 0.3

    async def test_dry_run_creates_and_decays_nothing(self) -> None:
        storage = await _storage()
        await _add_memory(
            storage,
            "rule-old",
            tags={"policy"},
            memory_type=MemoryType.INSTRUCTION,
            metadata={"_rule": _rule_metadata("legacy", strength=0.1, days_old=120)},
        )
        config = ConsolidationConfig(distill_enabled=True, distill_min_support=2)

        report = await ConsolidationEngine(storage, config).run(
            strategies=[ConsolidationStrategy.DISTILL], dry_run=True
        )

        assert report.extra["distill"]["rules_created"] == 0
        assert report.extra["distill"]["rules_dropped"] == 0
        stored = await storage.get_fiber("rule-old")
        assert stored is not None
        assert stored.metadata["_rule"]["strength"] == 0.1
        assert "_rule_expired" not in stored.metadata
