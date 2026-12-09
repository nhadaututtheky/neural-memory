"""The Markdown mirror is deterministic, one-way, and safe with titles."""

from __future__ import annotations

from pathlib import Path

import pytest
import pytest_asyncio

from neural_memory.core.brain import Brain
from neural_memory.core.fiber import Fiber
from neural_memory.core.neuron import Neuron, NeuronType
from neural_memory.core.synapse import Synapse, SynapseType
from neural_memory.mirror.render import (
    MIRROR_NOTICE,
    assign_topic_dirs,
    memory_stem,
    render_memory,
    topic_slug,
)
from neural_memory.mirror.sync import write_mirror
from neural_memory.storage.memory_store import InMemoryStorage


def test_topic_slug_strips_special_characters() -> None:
    assert topic_slug("Auth/Billing: now") == "auth-billing-now"
    assert topic_slug(None) == "_no-topic"
    assert topic_slug("   ") == "_no-topic"
    assert topic_slug("ký ức") == "k-c"
    assert topic_slug("記憶").startswith("topic-")


def test_colliding_topics_get_distinct_folders() -> None:
    assigned = assign_topic_dirs({"Auth", "auth"})
    assert assigned["Auth"] != assigned["auth"]
    assert set(assigned.values()) == set(assign_topic_dirs({"Auth", "auth"}).values())


def test_filename_uses_the_id_not_the_title() -> None:
    assert memory_stem("n000000") == "n000000"
    stem = memory_stem("../weird id!")
    assert "/" not in stem
    assert ".." not in stem
    assert memory_stem("../weird id!") == stem


def test_render_is_stable_and_names_the_one_way_rule() -> None:
    kwargs = {
        "neuron_id": "n1",
        "neuron_type": "concept",
        "content": 'JWT: use "short" tokens\nsecond line',
        "created_at": "2026-11-24T01:20:00+00:00",
        "lifecycle": "active",
        "tier": "hot",
        "topic": "auth",
        "tags": ("billing", "auth"),
        "links": (("related_to", "n0"), ("caused_by", "n2")),
        "stem_of": {"n0": "n0", "n2": "n2"},
    }
    first = render_memory(**kwargs)
    second = render_memory(**kwargs)
    assert first == second
    assert first.startswith(MIRROR_NOTICE)
    assert "never read back" in first
    assert 'id: "n1"' in first
    assert 'tags:\n  - "auth"\n  - "billing"' in first
    assert "- caused_by [[n2]]" in first
    assert first.index("caused_by") < first.index("related_to")
    assert "# JWT:" in first


@pytest_asyncio.fixture
async def brain_storage() -> InMemoryStorage:
    brain = Brain.create(name="demo", config=Brain.create(name="x").config)
    store = InMemoryStorage()
    await store.save_brain(brain)
    store.set_brain(brain.id)
    await store.add_neuron(
        Neuron.create(
            neuron_id="n-a",
            type=NeuronType.CONCEPT,
            content="Alpha prefers UTC",
            metadata={"topic": "Auth/Ops", "tier": "hot", "tags": ["clock"]},
        )
    )
    await store.add_neuron(
        Neuron.create(
            neuron_id="n/b",
            type=NeuronType.ENTITY,
            content="",
            metadata={"topic": "Auth/Ops"},
        )
    )
    await store.add_synapse(
        Synapse.create(
            source_id="n-a",
            target_id="n/b",
            type=SynapseType.RELATED_TO,
            weight=0.5,
        )
    )
    await store.add_fiber(
        Fiber.create(
            neuron_ids={"n-a"},
            synapse_ids=set(),
            anchor_neuron_id="n-a",
            tags={"ops"},
        )
    )
    return store


@pytest.mark.asyncio
async def test_sync_overwrites_edits_and_skips_unchanged(
    brain_storage: InMemoryStorage, tmp_path: Path
) -> None:
    first = await write_mirror(brain_storage, tmp_path, brain_name="demo")
    assert first.memories == 2
    assert first.written == first.files
    assert first.skipped == 0

    memory = next(path for path in tmp_path.rglob("n-a.md"))
    original = memory.read_text(encoding="utf-8")
    assert "ops" in original
    assert "clock" in original
    assert "never read back" in original
    memory.write_text(original + "\nUSER EDIT\n", encoding="utf-8")

    second = await write_mirror(brain_storage, tmp_path, brain_name="demo")
    assert second.written >= 1
    assert "USER EDIT" not in memory.read_text(encoding="utf-8")
    assert memory.read_text(encoding="utf-8") == original
    assert (await brain_storage.find_neurons(content_exact="Alpha prefers UTC"))[0].content == (
        "Alpha prefers UTC"
    )

    third = await write_mirror(brain_storage, tmp_path, brain_name="demo")
    assert third.written == 0
    assert third.skipped == third.files


@pytest.mark.asyncio
async def test_removed_memory_is_deleted(brain_storage: InMemoryStorage, tmp_path: Path) -> None:
    await write_mirror(brain_storage, tmp_path, brain_name="demo")
    gone = memory_stem("n/b") + ".md"
    assert any(path.name == gone for path in tmp_path.rglob("*.md"))
    await brain_storage.delete_neuron("n/b")
    result = await write_mirror(brain_storage, tmp_path, brain_name="demo")
    assert result.removed == 1
    assert result.memories == 1
    names = [path.name for path in tmp_path.rglob("*.md")]
    assert "README.md" in names
    assert gone not in names
