"""Unit tests for min_trust / tier post-filters (helpers + REST /query route)."""

from __future__ import annotations

import pytest

from neural_memory.core.brain import Brain, BrainConfig
from neural_memory.core.memory_types import MemoryType, TypedMemory
from neural_memory.engine.encoder import MemoryEncoder
from neural_memory.engine.result_filters import (
    filter_fiber_ids_by_trust_and_tier,
    narrow_result_to_fibers,
)
from neural_memory.engine.retrieval import ReflexPipeline
from neural_memory.server.models import QueryRequest
from neural_memory.server.routes.memory import query_memory
from neural_memory.storage.memory_store import InMemoryStorage


async def _setup() -> tuple[InMemoryStorage, Brain, dict[str, str]]:
    """Three memories sharing the word 'quokka': trusted/hot, untrusted/cold, unscored."""
    config = BrainConfig(activation_threshold=0.1)
    brain = Brain.create(name="filters", config=config)
    storage = InMemoryStorage()
    await storage.save_brain(brain)
    storage.set_brain(brain.id)
    encoder = MemoryEncoder(storage, config)

    ids: dict[str, str] = {}
    specs = [
        ("hot", "quokka alpha enclosure uses basalt flooring", 0.9, "hot"),
        ("cold", "quokka beta enclosure uses mulch flooring", 0.1, "cold"),
        ("plain", "quokka gamma enclosure uses sand flooring", None, None),
    ]
    for key, content, trust, tier in specs:
        enc = await encoder.encode(content)
        ids[key] = enc.fiber.id
        if trust is not None or tier is not None:
            await storage.add_typed_memory(
                TypedMemory.create(
                    fiber_id=enc.fiber.id,
                    memory_type=MemoryType.FACT,
                    priority=5,
                    trust_score=trust,
                    tier=tier or "warm",
                )
            )
    return storage, brain, ids


@pytest.mark.asyncio
async def test_filter_helper_trust_keeps_unscored_and_orders() -> None:
    storage, _brain, ids = await _setup()
    order = [ids["cold"], ids["plain"], ids["hot"]]

    kept = await filter_fiber_ids_by_trust_and_tier(storage, order, min_trust=0.5)

    assert kept == [ids["plain"], ids["hot"]]  # order preserved, 0.1 dropped, NULL kept


@pytest.mark.asyncio
async def test_filter_helper_tier_semantics() -> None:
    storage, _brain, ids = await _setup()
    order = [ids["hot"], ids["cold"], ids["plain"]]

    assert await filter_fiber_ids_by_trust_and_tier(storage, order, tier="hot") == [ids["hot"]]
    assert await filter_fiber_ids_by_trust_and_tier(storage, order, tier="cold") == [ids["cold"]]
    # un-typed fibers default to warm
    assert await filter_fiber_ids_by_trust_and_tier(storage, order, tier="warm") == [ids["plain"]]
    assert await filter_fiber_ids_by_trust_and_tier(storage, order, min_trust=0.5, tier="hot") == [
        ids["hot"]
    ]


@pytest.mark.asyncio
async def test_filter_helper_no_filters_is_identity() -> None:
    storage, _brain, ids = await _setup()
    order = list(ids.values())
    assert await filter_fiber_ids_by_trust_and_tier(storage, order) == order


async def _matched_by_key(
    storage: InMemoryStorage, ids: dict[str, str], matched: list[str]
) -> dict[str, str]:
    """Map memory key -> matched fiber id (recall matches the session-column twin
    fiber, which shares the anchor neuron with the primary fiber ``ids[key]``)."""
    anchors = {}
    for key, fid in ids.items():
        fiber = await storage.get_fiber(fid)
        assert fiber is not None
        anchors[fiber.anchor_neuron_id] = key
    out: dict[str, str] = {}
    for fid in matched:
        fiber = await storage.get_fiber(fid)
        assert fiber is not None
        out[anchors[fiber.anchor_neuron_id]] = fid
    return out


@pytest.mark.asyncio
async def test_filter_helper_resolves_column_twin_to_primary_typed_memory() -> None:
    storage, brain, ids = await _setup()
    result = await ReflexPipeline(storage, brain.config).query("quokka enclosure flooring")
    matched = await _matched_by_key(storage, ids, result.fibers_matched)
    assert set(matched) == {"hot", "cold", "plain"}
    for fid in matched.values():  # twins carry no typed memory themselves
        assert await storage.get_typed_memory(fid) is None

    kept = await filter_fiber_ids_by_trust_and_tier(
        storage, list(matched.values()), min_trust=0.5, tier="hot"
    )
    assert kept == [matched["hot"]]


@pytest.mark.asyncio
async def test_narrow_result_rebuilds_context_without_dropped_fibers() -> None:
    storage, brain, ids = await _setup()
    result = await ReflexPipeline(storage, brain.config).query("quokka enclosure flooring")
    matched = await _matched_by_key(storage, ids, result.fibers_matched)
    assert "mulch" in result.context

    narrowed = await narrow_result_to_fibers(
        storage,
        result,
        [f for f in result.fibers_matched if f != matched["cold"]],
        max_tokens=500,
        brain_id=brain.id,
        clean_for_prompt=True,
    )

    assert matched["cold"] not in narrowed.fibers_matched
    assert "mulch" not in narrowed.context
    assert "basalt" in narrowed.context


@pytest.mark.asyncio
async def test_rest_query_applies_min_trust_and_tier() -> None:
    storage, brain, ids = await _setup()
    base = QueryRequest(query="quokka enclosure flooring", max_tokens=1000)

    unfiltered = await query_memory(base, brain, storage)
    assert len(unfiltered.fibers_matched) == 3
    assert "mulch" in unfiltered.context

    trusted = await query_memory(base.model_copy(update={"min_trust": 0.5}), brain, storage)
    assert len(trusted.fibers_matched) == 2
    assert "mulch" not in trusted.context  # context re-rendered, no leak of dropped memory
    assert "basalt" in trusted.context and "sand" in trusted.context  # unscored kept

    hot = await query_memory(base.model_copy(update={"tier": "hot"}), brain, storage)
    assert len(hot.fibers_matched) == 1
    assert "basalt" in hot.context
    assert "mulch" not in hot.context and "sand" not in hot.context
