"""Tests for deep-trigger restrictions in the retrieval engine (P1-T4)."""

from __future__ import annotations

import pytest

from neural_memory.core.brain import Brain, BrainConfig
from neural_memory.engine.encoder import MemoryEncoder
from neural_memory.engine.recall_contract import RecallMode, resolve_budget
from neural_memory.engine.retrieval import ReflexPipeline
from neural_memory.engine.retrieval_types import DepthLevel
from neural_memory.storage.memory_store import InMemoryStorage


async def _storage(with_memories: bool = True) -> InMemoryStorage:
    storage = InMemoryStorage()
    brain = Brain.create(
        name="recall-contract-retrieval",
        config=BrainConfig(activation_threshold=0.1, max_spread_hops=4),
    )
    await storage.save_brain(brain)
    storage.set_brain(brain.id)
    if with_memories:
        encoder = MemoryEncoder(storage, brain.config)
        await encoder.encode("The pay worker lives in D:\\Project\\Rune\\Pay")
        await encoder.encode("pay-hub is retired and has no route")
    return storage


async def _query(storage: InMemoryStorage, query: str, **kwargs):
    brain = await storage.get_brain(storage._current_brain_id)  # type: ignore[arg-type]
    pipeline = ReflexPipeline(storage, brain.config)  # type: ignore[union-attr]
    return await pipeline.query(query, **kwargs)


@pytest.mark.asyncio
async def test_explicit_shallow_wins_over_causal_intent() -> None:
    storage = await _storage()
    result = await _query(
        storage,
        "why is the pay worker deployment confusing",
        depth=DepthLevel.INSTANT,
        raw_depth=DepthLevel.INSTANT,
    )
    assert result.metadata["recall_mode"] == "default"
    assert result.metadata["deep_trigger"] is None


@pytest.mark.asyncio
async def test_causal_intent_opens_deep() -> None:
    storage = await _storage()
    result = await _query(
        storage,
        "why is the pay worker deployment confusing",
        depth=DepthLevel.CONTEXT,
        raw_depth=None,
    )
    assert result.metadata["recall_mode"] == "deep"
    assert result.metadata["deep_trigger"] == "causal_temporal_intent"


@pytest.mark.asyncio
async def test_insufficient_never_opens_deep() -> None:
    storage = await _storage(with_memories=False)
    result = await _query(
        storage,
        "why flurbo glimmer zanzib",
        depth=DepthLevel.CONTEXT,
        raw_depth=None,
    )
    assert result.synthesis_method == "insufficient_signal"
    assert result.metadata["recall_mode"] == "default"
    assert result.metadata["deep_trigger"] is None


@pytest.mark.asyncio
async def test_default_query_keeps_metadata_keys() -> None:
    storage = await _storage()
    result = await _query(
        storage,
        "pay worker location",
        depth=DepthLevel.CONTEXT,
        raw_depth=None,
    )
    assert "recall_mode" in result.metadata
    assert "deep_trigger" in result.metadata


@pytest.mark.asyncio
async def test_deep_hops_never_exceed_config_ceiling() -> None:
    storage = await _storage()
    brain = await storage.get_brain(storage._current_brain_id)  # type: ignore[arg-type]
    budget = resolve_budget(
        RecallMode.DEEP,
        resolved_depth=DepthLevel.DEEP,
        requested_max_tokens=None,
        config=brain.config,  # type: ignore[union-attr]
    )
    assert budget.max_hops == brain.config.max_spread_hops  # type: ignore[union-attr]
    assert budget.max_hops <= 10
