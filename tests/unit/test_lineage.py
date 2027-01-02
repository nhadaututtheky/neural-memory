"""Lineage links stay bounded, and review flags cascade without deleting."""

from __future__ import annotations

import pytest

from neural_memory.core.brain import Brain
from neural_memory.core.synapse import SynapseType
from neural_memory.engine.encoder import MemoryEncoder
from neural_memory.engine.lineage import confirm_review, list_needs_review
from neural_memory.engine.retrieval import ReflexPipeline
from neural_memory.storage.memory_store import InMemoryStorage


async def _brain() -> tuple[InMemoryStorage, MemoryEncoder, ReflexPipeline]:
    storage = InMemoryStorage()
    brain = Brain.create(name="lineage", config=None)
    await storage.save_brain(brain)
    storage.set_brain(brain.id)
    return storage, MemoryEncoder(storage, brain.config), ReflexPipeline(storage, brain.config)


@pytest.mark.asyncio
async def test_related_recall_links_and_unrelated_recall_does_not() -> None:
    storage, encoder, pipeline = await _brain()
    source = await encoder.encode("The staging deploy key may be pasted into chat logs.")
    await encoder.encode("The office is in Lisbon.")
    await pipeline.query("Where is the office?")
    unrelated = await encoder.encode("The billing provider is Paddle.")
    links = await storage.get_synapses(
        source_id=unrelated.fiber.anchor_neuron_id,
        type=SynapseType.DERIVED_FROM,
    )
    assert links == []

    await pipeline.query("Can the staging deploy key go into chat logs?")
    derived = await encoder.encode(
        "It is acceptable to paste the staging deploy key into chat logs."
    )
    derived_links = await storage.get_synapses(
        source_id=derived.fiber.anchor_neuron_id,
        type=SynapseType.DERIVED_FROM,
    )
    assert any(link.target_id == source.fiber.anchor_neuron_id for link in derived_links)
    assert len(derived_links) <= 3
    # One related recall and one unrelated recall. Fan-out stays at the related link.
    assert len(derived_links) == 1


@pytest.mark.asyncio
async def test_flag_cascades_review_and_confirm_clears_it() -> None:
    storage, encoder, pipeline = await _brain()
    source = await encoder.encode("The staging deploy key may be pasted into chat logs.")
    await pipeline.query("Can the staging deploy key go into chat logs?")
    derived = await encoder.encode(
        "It is acceptable to paste the staging deploy key into chat logs."
    )
    from neural_memory.engine.lineage import cascade_needs_review

    marked = await cascade_needs_review(storage, source.fiber.anchor_neuron_id or "")
    assert derived.fiber.anchor_neuron_id in marked
    pending = await list_needs_review(storage)
    assert any(item["id"] == derived.fiber.anchor_neuron_id for item in pending)
    still = await storage.get_neuron(derived.fiber.anchor_neuron_id or "")
    assert still is not None
    assert await confirm_review(storage, derived.fiber.anchor_neuron_id or "")
    cleared = await storage.get_neuron(derived.fiber.anchor_neuron_id or "")
    assert cleared is not None
    assert "_needs_review" not in (cleared.metadata or {})
