"""Tests for lazy rehydration of compressed fibers (Phase 4)."""

from __future__ import annotations

from pathlib import Path

from neural_memory.core.brain import Brain, BrainConfig
from neural_memory.core.fiber import Fiber
from neural_memory.core.neuron import Neuron, NeuronType
from neural_memory.engine.compression import CompressionEngine
from neural_memory.storage.memory_store import InMemoryStorage
from neural_memory.storage.sqlite_store import SQLiteStorage


async def _storage_with_fiber(content: str = "compressed content") -> tuple[InMemoryStorage, str]:
    storage = InMemoryStorage()
    brain = Brain.create(name="rehydrate", config=BrainConfig())
    await storage.save_brain(brain)
    storage.set_brain(brain.id)
    neuron = Neuron.create(type=NeuronType.CONCEPT, content=content)
    await storage.add_neuron(neuron)
    fiber = Fiber.create(
        neuron_ids={neuron.id},
        synapse_ids=set(),
        anchor_neuron_id=neuron.id,
    )
    await storage.add_fiber(fiber)
    return storage, fiber.id


async def test_returns_backup_content_without_mutating() -> None:
    storage, fiber_id = await _storage_with_fiber()
    try:
        await storage.save_compression_backup(
            fiber_id=fiber_id,
            original_content="the original content",
            compression_tier=1,
            original_token_count=3,
            compressed_token_count=2,
        )
    except NotImplementedError:
        import pytest

        pytest.skip("InMemoryStorage does not support compression backups")
    engine = CompressionEngine(storage)
    assert await engine.get_recovered_content(fiber_id) == "the original content"
    # Still read-only: the fiber tier is untouched.
    fiber = await storage.get_fiber(fiber_id)
    assert fiber is not None
    assert fiber.compression_tier == 0


async def test_returns_none_without_backup() -> None:
    storage, fiber_id = await _storage_with_fiber()
    engine = CompressionEngine(storage)
    assert await engine.get_recovered_content(fiber_id) is None


async def test_unknown_fiber_returns_none() -> None:
    storage, _ = await _storage_with_fiber()
    engine = CompressionEngine(storage)
    assert await engine.get_recovered_content("missing") is None


async def test_sqlite_backup_is_recovered_read_only(tmp_path: Path) -> None:
    storage = SQLiteStorage(tmp_path / "rehydrate.db")
    await storage.initialize()
    brain = Brain.create(name="rehydrate-sqlite", config=BrainConfig())
    await storage.save_brain(brain)
    storage.set_brain(brain.id)
    neuron = Neuron.create(type=NeuronType.CONCEPT, content="compressed content")
    await storage.add_neuron(neuron)
    fiber = Fiber.create(neuron_ids={neuron.id}, synapse_ids=set(), anchor_neuron_id=neuron.id)
    await storage.add_fiber(fiber)
    await storage.save_compression_backup(
        fiber_id=fiber.id,
        original_content="true original",
        compression_tier=2,
        original_token_count=4,
        compressed_token_count=2,
    )

    engine = CompressionEngine(storage)
    assert await engine.get_recovered_content(fiber.id) == "true original"
    stored_fiber = await storage.get_fiber(fiber.id)
    assert stored_fiber is not None
    assert stored_fiber.compression_tier == 0
    assert await storage.get_compression_backup(fiber.id) is not None
