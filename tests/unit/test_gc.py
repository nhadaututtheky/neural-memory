"""Tests for GC classification, support metadata and the capped apply (Phase 5)."""

from __future__ import annotations

from dataclasses import replace
from datetime import timedelta
from typing import TYPE_CHECKING, Any
from unittest.mock import AsyncMock

if TYPE_CHECKING:
    import pytest

from neural_memory.core.brain import Brain
from neural_memory.core.fiber import Fiber
from neural_memory.core.memory_types import MemoryType, Priority, TypedMemory
from neural_memory.core.neuron import Neuron, NeuronType
from neural_memory.engine.consolidation import (
    ConsolidationConfig,
    ConsolidationEngine,
    ConsolidationStrategy,
)
from neural_memory.engine.gc import (
    GarbageClass,
    classify_fiber,
    is_protected,
    run_gc,
    support_metadata,
    with_support_metadata,
)
from neural_memory.storage.memory_store import InMemoryStorage
from neural_memory.utils.timeutils import utcnow


def _neuron(neuron_id: str = "n1", content: str | None = None) -> Neuron:
    return Neuron(
        id=neuron_id,
        type=NeuronType.CONCEPT,
        content=content or f"memory content for {neuron_id}",
    )


def _fiber(
    fiber_id: str = "f1",
    *,
    age_days: float = 0.0,
    frequency: int = 0,
    salience: float = 0.0,
    pinned: bool = False,
    metadata: dict[str, Any] | None = None,
    anchor: str | None = None,
) -> Fiber:
    anchor_id = anchor or f"n-{fiber_id}"
    return Fiber(
        id=fiber_id,
        neuron_ids={anchor_id},
        synapse_ids=set(),
        anchor_neuron_id=anchor_id,
        created_at=utcnow() - timedelta(days=age_days),
        frequency=frequency,
        salience=salience,
        pinned=pinned,
        metadata=metadata or {},
    )


class TestSupportMetadata:
    def test_round_trip_does_not_mutate_input(self) -> None:
        fiber = _fiber()
        updated = with_support_metadata(
            fiber, {"supports": ["source-a", "source-b"], "canonical_id": "f0"}
        )
        assert support_metadata(fiber) == {}
        assert fiber.metadata == {}
        support = support_metadata(updated)
        assert support["canonical_id"] == "f0"
        assert support["supports"] == ("source-a", "source-b")

    def test_garbage_is_ignored_and_bounded(self) -> None:
        fiber = _fiber(
            metadata={
                "_gc_support": {
                    "kept": "value",
                    "bad": object(),
                    "mixed": [1, "ok", object()],
                    "huge": [f"tag-{i}" for i in range(100)],
                    "long": "x" * 1_000,
                    "nan": float("nan"),
                }
            }
        )
        support = support_metadata(fiber)
        assert support["kept"] == "value"
        assert "bad" not in support
        assert support["mixed"] == ("ok",)
        assert len(support["huge"]) <= 20
        assert len(support["long"]) == 200
        assert "nan" not in support

    def test_non_dict_metadata_does_not_crash(self) -> None:
        fiber = replace(_fiber(), metadata=["not", "a", "dict"])  # type: ignore[arg-type]
        updated = with_support_metadata(fiber, {"canonical_id": "f0"})
        assert support_metadata(updated)["canonical_id"] == "f0"

    def test_empty_support_removes_the_key(self) -> None:
        fiber = with_support_metadata(_fiber(), {"canonical_id": "f0"})
        cleaned = with_support_metadata(fiber, {})
        assert "_gc_support" not in cleaned.metadata


class TestClassify:
    def test_tombstoned(self) -> None:
        item = classify_fiber(_fiber(metadata={"_tombstone": True}))
        assert item is not None
        assert item.garbage_class is GarbageClass.TOMBSTONED
        assert item.structural is True

    def test_superseded_from_anchor_status(self) -> None:
        anchor = _neuron().with_status("superseded", superseded_by="winner")
        item = classify_fiber(_fiber(), anchor=anchor)
        assert item is not None
        assert item.garbage_class is GarbageClass.SUPERSEDED
        assert item.support["superseded_by"] == "winner"

    def test_expired_from_typed_memory(self) -> None:
        typed = TypedMemory(
            fiber_id="f1",
            memory_type=MemoryType.FACT,
            priority=Priority.NORMAL,
            expires_at=utcnow() - timedelta(days=1),
        )
        item = classify_fiber(_fiber(), typed=typed)
        assert item is not None
        assert item.garbage_class is GarbageClass.EXPIRED
        assert "expires_at" in item.support

    def test_expired_from_validity_cliff(self) -> None:
        anchor = _neuron().with_metadata(_valid_until=(utcnow() - timedelta(hours=1)).isoformat())
        item = classify_fiber(_fiber(), anchor=anchor)
        assert item is not None
        assert item.garbage_class is GarbageClass.EXPIRED

    def test_superseded_wins_over_expired(self) -> None:
        anchor = _neuron().with_status("superseded")
        typed = TypedMemory(
            fiber_id="f1",
            memory_type=MemoryType.FACT,
            expires_at=utcnow() - timedelta(days=1),
        )
        item = classify_fiber(_fiber(), typed=typed, anchor=anchor)
        assert item is not None
        assert item.garbage_class is GarbageClass.SUPERSEDED

    def test_duplicate(self) -> None:
        item = classify_fiber(_fiber(), duplicate_of="canonical")
        assert item is not None
        assert item.garbage_class is GarbageClass.DUPLICATE
        assert item.support["canonical_id"] == "canonical"

    def test_outdated_decision_is_semantic(self) -> None:
        item = classify_fiber(_fiber(), outdated_of="newer")
        assert item is not None
        assert item.garbage_class is GarbageClass.OUTDATED_DECISION
        assert item.structural is False

    def test_paraphrase_is_semantic(self) -> None:
        item = classify_fiber(_fiber(), paraphrase_of="canonical")
        assert item is not None
        assert item.garbage_class is GarbageClass.PARAPHRASE
        assert item.structural is False

    def test_never_used_is_semantic(self) -> None:
        item = classify_fiber(_fiber(age_days=200, metadata={"type": "todo"}))
        assert item is not None
        assert item.garbage_class is GarbageClass.NEVER_USED
        assert item.structural is False

    def test_fresh_fiber_is_not_garbage(self) -> None:
        assert classify_fiber(_fiber()) is None

    def test_aware_created_at_does_not_crash(self) -> None:
        from datetime import UTC, datetime

        fiber = replace(_fiber(metadata={"type": "todo"}), created_at=datetime.now(UTC))
        assert classify_fiber(fiber) is None

    def test_none_salience_is_not_protected(self) -> None:
        assert is_protected(replace(_fiber(), salience=None)) is False  # type: ignore[arg-type]


async def _storage_with(*fibers_and_neurons: tuple[Fiber, Neuron]) -> InMemoryStorage:
    storage = InMemoryStorage()
    brain = Brain.create(name="gc")
    await storage.save_brain(brain)
    storage.set_brain(brain.id)
    for fiber, neuron in fibers_and_neurons:
        await storage.add_neuron(neuron)
        await storage.add_fiber(fiber)
    return storage


class TestRunGC:
    async def test_report_counts_structural_and_semantic_without_mutating(self) -> None:
        tomb = _fiber("f-tomb", metadata={"_tombstone": True})
        unused = _fiber("f-unused", age_days=200, metadata={"type": "todo"})
        storage = await _storage_with(
            (
                tomb,
                _neuron(
                    tomb.anchor_neuron_id,
                    "The database migration failed on 2026-12-22 because the server crashed.",
                ),
            ),
            (
                unused,
                _neuron(
                    unused.anchor_neuron_id,
                    "Gardening notes: tomatoes need full sun in the summer season.",
                ),
            ),
        )

        report = await run_gc(storage)

        assert report.apply_requested is False
        assert report.counts["tombstoned"] == 1
        assert report.counts["never_used"] == 1
        assert report.applied_ids == []
        stored = await storage.get_fiber(tomb.id)
        assert stored is not None
        assert "_gc_archived" not in stored.metadata

    async def test_apply_archives_structural_only_and_honors_cap(self) -> None:
        tomb_a = _fiber("f-a", metadata={"_tombstone": True})
        tomb_b = _fiber("f-b", metadata={"_tombstone": True})
        unused = _fiber("f-unused", age_days=200, metadata={"type": "todo"})
        storage = await _storage_with(
            (tomb_a, _neuron(tomb_a.anchor_neuron_id)),
            (tomb_b, _neuron(tomb_b.anchor_neuron_id)),
            (unused, _neuron(unused.anchor_neuron_id)),
        )

        report = await run_gc(storage, apply=True, cap=1)

        assert len(report.applied_ids) == 1
        applied_id = report.applied_ids[0]
        stored = await storage.get_fiber(applied_id)
        assert stored is not None
        assert stored.metadata["_gc_archived"] is True
        assert stored.metadata["_gc_support"]["class"] == "tombstoned"
        anchor = await storage.get_neuron(stored.anchor_neuron_id)
        assert anchor is not None
        assert anchor.status.value == "superseded"

        other = await storage.get_fiber("f-unused")
        assert other is not None
        assert "_gc_archived" not in other.metadata

    async def test_apply_skips_protected_fibers(self) -> None:
        pinned = _fiber("f-pinned", pinned=True, metadata={"_tombstone": True})
        storage = await _storage_with((pinned, _neuron(pinned.anchor_neuron_id)))

        report = await run_gc(storage, apply=True, cap=10)

        assert report.applied_ids == []
        assert "f-pinned" in report.skipped_ids
        stored = await storage.get_fiber("f-pinned")
        assert stored is not None
        assert "_gc_archived" not in stored.metadata

    async def test_class_filter_limits_the_report(self) -> None:
        tomb = _fiber("f-tomb", metadata={"_tombstone": True})
        unused = _fiber("f-unused", age_days=200, metadata={"type": "todo"})
        storage = await _storage_with(
            (tomb, _neuron(tomb.anchor_neuron_id)),
            (unused, _neuron(unused.anchor_neuron_id)),
        )

        report = await run_gc(storage, classes=["tombstoned"])

        assert report.counts["tombstoned"] == 1
        assert "never_used" not in report.counts
        assert all(i.garbage_class is GarbageClass.TOMBSTONED for i in report.items)

    async def test_load_typed_keeps_hot_and_boundary_beyond_the_scan_cap(self) -> None:
        from neural_memory.engine.gc import _load_typed

        warm = [TypedMemory(fiber_id=f"w-{i}", memory_type=MemoryType.FACT) for i in range(1000)]
        hot = TypedMemory(fiber_id="hot", memory_type=MemoryType.BOUNDARY, tier="hot")

        async def _find(
            *,
            memory_type: Any = None,
            tier: Any = None,
            include_expired: bool = False,
            limit: int = 100,
        ) -> list[TypedMemory]:
            if tier == "hot" or memory_type is MemoryType.BOUNDARY:
                return [hot]
            return warm

        storage = AsyncMock()
        storage.find_typed_memories = _find
        storage.get_expired_memories = AsyncMock(return_value=[])

        typed = await _load_typed(storage, 5000)

        assert typed["hot"] is hot
        assert len(typed) == 1001

    async def test_corrupt_metadata_does_not_crash(self) -> None:
        corrupt = _fiber(
            "f-corrupt",
            metadata={
                "_tombstone": "not-a-bool",
                "_superseded": {"weird": True},
                "_gc_support": ["not", "a", "dict"],
                "type": 123,
                "priority": "high",
            },
        )
        storage = await _storage_with((corrupt, _neuron(corrupt.anchor_neuron_id)))
        report = await run_gc(storage, apply=True)
        assert isinstance(report.counts, dict)

    async def test_protection_uses_pin_salience_and_value(self) -> None:
        assert is_protected(_fiber(pinned=True)) is True
        assert is_protected(_fiber(salience=0.95)) is True
        assert (
            is_protected(
                _fiber(metadata={"type": "instruction", "priority": 10, "_grounded": True})
            )
            is True
        )
        assert is_protected(_fiber()) is False

    async def test_rule_fibers_are_protected(self) -> None:
        rule_fiber = _fiber("f-rule", metadata={"_rule": {"topic": "auth", "advice": "x"}})
        assert is_protected(rule_fiber) is True

    async def test_apply_skips_hot_and_boundary_typed_memories(self) -> None:
        hot = _fiber("f-hot", metadata={"_tombstone": True})
        boundary = _fiber("f-boundary", metadata={"_tombstone": True})
        storage = await _storage_with(
            (hot, _neuron(hot.anchor_neuron_id)),
            (boundary, _neuron(boundary.anchor_neuron_id)),
        )
        await storage.add_typed_memory(
            TypedMemory(fiber_id="f-hot", memory_type=MemoryType.FACT, tier="hot")
        )
        await storage.add_typed_memory(
            TypedMemory(fiber_id="f-boundary", memory_type=MemoryType.BOUNDARY)
        )

        report = await run_gc(storage, apply=True, cap=10)

        assert report.applied_ids == []
        assert set(report.skipped_ids) == {"f-hot", "f-boundary"}

    async def test_duplicate_canonical_is_never_a_garbage_fiber(self) -> None:
        tomb = _fiber("f-tomb", metadata={"_tombstone": True})
        healthy = _fiber("f-healthy")
        content = "identical deployment note about sqlite"
        storage = await _storage_with(
            (tomb, _neuron(tomb.anchor_neuron_id, content)),
            (healthy, _neuron(healthy.anchor_neuron_id, content)),
        )

        report = await run_gc(storage)

        assert report.counts["tombstoned"] == 1
        assert report.counts["duplicate"] == 0

    async def test_duplicate_keeps_oldest_canonical_on_equal_value(self) -> None:
        old = _fiber("f-old", age_days=2)
        new = _fiber("f-new", age_days=1)
        content = "shared deployment note about sqlite"
        storage = await _storage_with(
            (old, _neuron(old.anchor_neuron_id, content)),
            (new, _neuron(new.anchor_neuron_id, content)),
        )

        report = await run_gc(storage)

        duplicates = [i for i in report.items if i.garbage_class is GarbageClass.DUPLICATE]
        assert len(duplicates) == 1
        assert duplicates[0].fiber_id == "f-new"
        assert duplicates[0].support["canonical_id"] == "f-old"

    async def test_apply_cap_is_clamped(self) -> None:
        storage = await _storage_with()
        report = await run_gc(storage, cap=10_000)
        assert report.cap == 500

    async def test_apply_isolates_per_item_failures(self, monkeypatch: pytest.MonkeyPatch) -> None:
        bad = _fiber("f-bad", metadata={"_tombstone": True})
        good = _fiber("f-good", metadata={"_tombstone": True})
        storage = await _storage_with(
            (bad, _neuron(bad.anchor_neuron_id)),
            (good, _neuron(good.anchor_neuron_id)),
        )
        original_update = storage.update_neuron

        async def _flaky(neuron: Any) -> None:
            if neuron.id == bad.anchor_neuron_id:
                raise RuntimeError("write failed")
            await original_update(neuron)

        monkeypatch.setattr(storage, "update_neuron", _flaky)

        report = await run_gc(storage, apply=True, cap=10)

        assert report.applied_ids == ["f-good"]
        assert report.skipped_ids == ["f-bad"]


class TestConsolidationGC:
    async def _storage(self) -> tuple[InMemoryStorage, Fiber]:
        tomb = _fiber("f-tomb", metadata={"_tombstone": True})
        storage = await _storage_with((tomb, _neuron(tomb.anchor_neuron_id)))
        return storage, tomb

    async def test_report_only_by_default(self) -> None:
        storage, tomb = await self._storage()
        report = await ConsolidationEngine(storage).run(strategies=[ConsolidationStrategy.GC])
        gc = report.extra["gc"]
        assert gc["counts"]["tombstoned"] == 1
        assert gc["applied"] == 0
        stored = await storage.get_fiber(tomb.id)
        assert stored is not None
        assert "_gc_archived" not in stored.metadata

    async def test_auto_apply_is_opt_in_and_capped(self) -> None:
        storage, tomb = await self._storage()
        config = ConsolidationConfig(gc_auto_apply=True, gc_apply_cap=10)
        report = await ConsolidationEngine(storage, config).run(
            strategies=[ConsolidationStrategy.GC]
        )
        assert report.extra["gc"]["applied"] == 1
        stored = await storage.get_fiber(tomb.id)
        assert stored is not None
        assert stored.metadata["_gc_archived"] is True
