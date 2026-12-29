"""Explicit supersedes closes the old fact and leaves the correction current."""

from __future__ import annotations

from datetime import datetime, timedelta

import pytest

from neural_memory.core.brain import Brain
from neural_memory.core.synapse import SynapseType
from neural_memory.engine.encoder import MemoryEncoder
from neural_memory.engine.retrieval import ReflexPipeline
from neural_memory.engine.supersede import apply_supersedes, parse_supersedes
from neural_memory.storage.memory_store import InMemoryStorage


def test_parse_supersedes_accepts_one_or_many() -> None:
    assert parse_supersedes("abc") == ["abc"]
    assert parse_supersedes(["abc", "abc", " def "]) == ["abc", "def"]
    with pytest.raises(ValueError):
        parse_supersedes(3)


@pytest.mark.asyncio
async def test_supersedes_hides_old_fact_now_and_keeps_history() -> None:
    storage = InMemoryStorage()
    brain = Brain.create(name="supersede", config=None)
    await storage.save_brain(brain)
    storage.set_brain(brain.id)
    encoder = MemoryEncoder(storage, brain.config)
    pipeline = ReflexPipeline(storage, brain.config)

    t0 = datetime(2026, 6, 1, 9, 0, 0)
    old = await encoder.encode("The billing provider is Stripe.", timestamp=t0)
    new = await encoder.encode("The billing provider is Paddle.", timestamp=t0 + timedelta(days=2))
    assert old.fiber.anchor_neuron_id
    assert new.fiber.anchor_neuron_id
    when = t0 + timedelta(days=2)
    await apply_supersedes(
        storage,
        new.fiber.anchor_neuron_id,
        [old.fiber.anchor_neuron_id],
        when=when,
    )

    current = await pipeline.query(
        "billing provider",
        reference_time=when + timedelta(hours=1),
    )
    current_text = f"{current.answer or ''}\n{current.context or ''}"
    assert "Paddle" in current_text
    assert "Stripe" not in current_text
    assert new.fiber.id in current.fibers_matched

    historical = await pipeline.query(
        "billing provider",
        reference_time=t0 + timedelta(hours=1),
        as_of=t0 + timedelta(hours=1),
    )
    historical_text = f"{historical.answer or ''}\n{historical.context or ''}"
    assert "Stripe" in historical_text

    links = await storage.get_synapses(
        source_id=new.fiber.anchor_neuron_id,
        type=SynapseType.SUPERSEDES,
    )
    assert any(link.target_id == old.fiber.anchor_neuron_id for link in links)

    fresh = await storage.get_neuron(new.fiber.anchor_neuron_id)
    assert fresh is not None
    assert fresh.valid_until is None
