"""Tests for atom-preserving compression and the evidence gate (Phase 4)."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import pytest_asyncio

from neural_memory.core.brain import Brain
from neural_memory.core.fiber import Fiber
from neural_memory.core.neuron import Neuron, NeuronType
from neural_memory.engine.compression import (
    AtomKind,
    CompressionConfig,
    CompressionEngine,
    CompressionTier,
    atom_preservation,
    compress_tier1_extractive,
    compress_tier2_entity_preserving,
    extract_atoms,
    gate_compression,
    graph_only_anchor_content,
    has_protected_atom,
)
from neural_memory.storage.sqlite_store import SQLiteStorage

if TYPE_CHECKING:
    import pytest


class TestAtoms:
    def test_extracts_all_kinds(self) -> None:
        text = (
            "On 2026-12-22 we chose SQLite instead of FalkorDB because pay_hub failed; "
            "it is not deployed (v4.2.1, 35%)."
        )
        kinds = {atom.kind for atom in extract_atoms(text)}
        assert {
            AtomKind.TIME,
            AtomKind.DECISION,
            AtomKind.CAUSAL,
            AtomKind.IDENTIFIER,
            AtomKind.NEGATION,
            AtomKind.NUMBER,
        } <= kinds

    def test_deduplicates_case_insensitively(self) -> None:
        atoms = extract_atoms("Because of that, because of this")
        causal = [atom for atom in atoms if atom.kind is AtomKind.CAUSAL]
        assert len(causal) == 1

    def test_empty_text(self) -> None:
        assert extract_atoms("") == ()

    def test_vietnamese_markers(self) -> None:
        atoms = extract_atoms("Quyết định dùng SQLite vì nó nhẹ hơn, không cần server")
        kinds = {atom.kind for atom in atoms}
        assert AtomKind.DECISION in kinds
        assert AtomKind.CAUSAL in kinds
        assert AtomKind.NEGATION in kinds

    def test_protected_atom(self) -> None:
        assert has_protected_atom("deployed on 2026-12-22")
        assert not has_protected_atom("plain words only")

    def test_number_atoms_keep_grouping_and_percent(self) -> None:
        texts = {atom.text for atom in extract_atoms("1,000 requests at 35%")}
        assert "1,000" in texts
        assert "35%" in texts

    def test_time_atoms_cover_english_relatives(self) -> None:
        assert any(atom.kind is AtomKind.TIME for atom in extract_atoms("yesterday"))
        assert any(atom.kind is AtomKind.TIME for atom in extract_atoms("hôm nay"))

    def test_yyyy_slash_date_is_one_time_atom(self) -> None:
        times = [atom.text for atom in extract_atoms("on 2026/12/22") if atom.kind is AtomKind.TIME]
        assert times == ["2026/12/22"]


class TestPreservation:
    def test_no_atoms_is_perfect(self) -> None:
        assert atom_preservation("plain text", "anything") == 1.0

    def test_fraction_kept(self) -> None:
        original = "chose SQLite because it was fast"
        kept = "chose SQLite"
        # Protected atoms: DECISION ("chose") and CAUSAL ("because"); only one survived.
        assert atom_preservation(original, kept) == 0.5

    def test_no_incidental_substring_match(self) -> None:
        assert atom_preservation("no server", "node") == 0.0

    def test_all_kept(self) -> None:
        original = "chose SQLite because it was fast"
        assert atom_preservation(original, original) == 1.0


class TestGate:
    def test_template_with_low_preservation_downgrades(self) -> None:
        assert gate_compression(CompressionTier.TEMPLATE, 0.2) is CompressionTier.ENTITY_ONLY

    def test_template_with_high_preservation_stays(self) -> None:
        assert gate_compression(CompressionTier.TEMPLATE, 0.9) is CompressionTier.TEMPLATE

    def test_template_boundary_is_strict(self) -> None:
        assert gate_compression(CompressionTier.TEMPLATE, 0.5) is CompressionTier.TEMPLATE
        assert gate_compression(CompressionTier.TEMPLATE, 0.49) is CompressionTier.ENTITY_ONLY

    def test_other_tiers_unchanged(self) -> None:
        assert gate_compression(CompressionTier.GRAPH_ONLY, 0.0) is CompressionTier.GRAPH_ONLY
        assert gate_compression(CompressionTier.EXTRACTIVE, 0.0) is CompressionTier.EXTRACTIVE


class TestAnchorContent:
    def test_never_empty(self) -> None:
        assert graph_only_anchor_content(None, "") == "[graph-only]"

    def test_prefers_essence_and_bounds(self) -> None:
        assert graph_only_anchor_content("short essence", "long original") == "short essence"
        assert len(graph_only_anchor_content(None, "x" * 500)) == 160


class TestTierIntegration:
    def test_tier1_prefers_temporal_sentence(self) -> None:
        config = CompressionConfig(tier1_max_sentences=1, preserve_first_sentence=False)
        compressed, _ = compress_tier1_extractive(
            "alpha beta gamma. The deploy happened on 2026-12-22.", [], config
        )
        assert "2026-12-22" in compressed

    def test_tier1_reserves_one_entity_slot(self) -> None:
        protected = " ".join(f"Build v0.0.{i} shipped." for i in range(6))
        content = f"{protected} SQLite stores data."
        config = CompressionConfig(tier1_max_sentences=5, preserve_first_sentence=False)
        compressed, _ = compress_tier1_extractive(content, ["SQLite"], config)
        assert "SQLite" in compressed

    def test_tier2_keeps_temporal_sentence_over_plain_one(self) -> None:
        compressed, _ = compress_tier2_entity_preserving(
            "First sentence here. Lorem ipsum dolor. The deploy happened on 2026-12-22.",
            [],
            [],
            CompressionConfig(),
        )
        assert "2026-12-22" in compressed
        assert "lorem ipsum" not in compressed


@pytest_asyncio.fixture
async def sqlite_storage(tmp_path: Path) -> SQLiteStorage:
    """SQLiteStorage backed by a temp file, brain context set."""
    store = SQLiteStorage(tmp_path / "atoms.db")
    await store.initialize()
    brain = Brain.create(name="atoms")
    await store.save_brain(brain)
    store.set_brain(brain.id)
    return store


async def test_engine_downgrades_low_preservation_template_and_saves_backup(
    sqlite_storage: SQLiteStorage, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The gate downgrades TEMPLATE -> ENTITY_ONLY and the backup keeps the original."""
    content_a = (
        "We chose SQLite on 2026-12-22. "
        "The pipeline writes metadata every night. "
        "The dashboard reads the same tables. "
        "Operators check the queue each morning."
    )
    content_b = (
        "Rollback notes live in the operations handbook. The team reviews them every quarter."
    )
    neuron_a = Neuron.create(type=NeuronType.CONCEPT, content=content_a)
    neuron_b = Neuron.create(type=NeuronType.CONCEPT, content=content_b)
    await sqlite_storage.add_neuron(neuron_a)
    await sqlite_storage.add_neuron(neuron_b)
    fiber = Fiber.create(
        neuron_ids={neuron_a.id, neuron_b.id},
        synapse_ids=set(),
        anchor_neuron_id=neuron_a.id,
    )
    await sqlite_storage.add_fiber(fiber)

    # Force the template stage to drop the evidence atoms.
    monkeypatch.setattr(
        "neural_memory.engine.compression.compress_tier3_template",
        lambda *_args, **_kwargs: ("SQLite related_to records", 2),
    )

    engine = CompressionEngine(sqlite_storage)
    result = await engine.compress_fiber(fiber, CompressionTier.TEMPLATE)

    assert result.new_tier == int(CompressionTier.ENTITY_ONLY)
    assert result.backup_created is True
    backup = await sqlite_storage.get_compression_backup(fiber.id)
    assert backup is not None
    assert backup["compression_tier"] == int(CompressionTier.ENTITY_ONLY)
    assert set(backup["original_content"].split("\n")) == {content_a, content_b}


async def test_engine_keeps_true_original_backup_across_tier_upgrade(
    sqlite_storage: SQLiteStorage,
) -> None:
    """A 1->2 upgrade extends the tier but never overwrites the first backup."""
    content = "We chose SQLite on 2026-12-22 because the server crashed. " + " ".join(
        f"Filler sentence number {i} about deployment." for i in range(8)
    )
    anchor = Neuron.create(type=NeuronType.CONCEPT, content=content)
    await sqlite_storage.add_neuron(anchor)
    fiber = Fiber.create(neuron_ids={anchor.id}, synapse_ids=set(), anchor_neuron_id=anchor.id)
    await sqlite_storage.add_fiber(fiber)
    engine = CompressionEngine(sqlite_storage)

    first = await engine.compress_fiber(fiber, CompressionTier.EXTRACTIVE)
    assert first.backup_created is True
    backup = await sqlite_storage.get_compression_backup(fiber.id)
    assert backup is not None
    assert backup["original_content"] == content

    upgraded = await sqlite_storage.get_fiber(fiber.id)
    assert upgraded is not None
    second = await engine.compress_fiber(upgraded, CompressionTier.ENTITY_ONLY)
    assert second.backup_created is True
    kept = await sqlite_storage.get_compression_backup(fiber.id)
    assert kept is not None
    assert kept["original_content"] == content
    assert kept["compression_tier"] == int(CompressionTier.ENTITY_ONLY)

    assert await engine.decompress_fiber(fiber.id) is True
    restored = await sqlite_storage.get_neuron(anchor.id)
    assert restored is not None
    assert restored.content == content


async def test_gate_downgrade_to_current_tier_keeps_existing_backup(
    sqlite_storage: SQLiteStorage, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A downgrade that lands on the current tier must not upsert the backup."""
    from dataclasses import replace

    anchor = Neuron.create(type=NeuronType.CONCEPT, content="We chose SQLite on 2026-12-22.")
    await sqlite_storage.add_neuron(anchor)
    fiber = Fiber.create(neuron_ids={anchor.id}, synapse_ids=set(), anchor_neuron_id=anchor.id)
    await sqlite_storage.add_fiber(fiber)
    await sqlite_storage.save_compression_backup(
        fiber_id=fiber.id,
        original_content="true original",
        compression_tier=int(CompressionTier.ENTITY_ONLY),
        original_token_count=10,
        compressed_token_count=5,
    )
    at_tier_two = replace(fiber, compression_tier=int(CompressionTier.ENTITY_ONLY))
    await sqlite_storage.update_fiber(at_tier_two)
    monkeypatch.setattr(
        "neural_memory.engine.compression.compress_tier3_template",
        lambda *_args, **_kwargs: ("lossy", 1),
    )

    result = await CompressionEngine(sqlite_storage).compress_fiber(
        at_tier_two, CompressionTier.TEMPLATE
    )

    assert result.skipped is True
    assert result.skip_reason == "gate_downgraded_to_current_tier"
    backup = await sqlite_storage.get_compression_backup(fiber.id)
    assert backup is not None
    assert backup["original_content"] == "true original"
    stored = await sqlite_storage.get_fiber(fiber.id)
    assert stored is not None
    assert stored.compression_tier == int(CompressionTier.ENTITY_ONLY)


async def test_engine_archive_keeps_anchor_content(sqlite_storage: SQLiteStorage) -> None:
    """The archive tier never clears the anchor; other neurons become graph-only."""
    anchor_content = "Anchor content stays matchable. " + "x" * 200
    anchor = Neuron.create(type=NeuronType.CONCEPT, content=anchor_content)
    other = Neuron.create(type=NeuronType.CONCEPT, content="Other neuron content.")
    await sqlite_storage.add_neuron(anchor)
    await sqlite_storage.add_neuron(other)
    fiber = Fiber.create(
        neuron_ids={anchor.id, other.id},
        synapse_ids=set(),
        anchor_neuron_id=anchor.id,
    )
    await sqlite_storage.add_fiber(fiber)

    result = await CompressionEngine(sqlite_storage).compress_fiber(
        fiber, CompressionTier.GRAPH_ONLY
    )

    assert result.new_tier == int(CompressionTier.GRAPH_ONLY)
    stored_anchor = await sqlite_storage.get_neuron(anchor.id)
    assert stored_anchor is not None
    assert stored_anchor.content != "[graph-only]"
    assert len(stored_anchor.content) <= 160
    stored_other = await sqlite_storage.get_neuron(other.id)
    assert stored_other is not None
    assert stored_other.content == "[graph-only]"


async def test_engine_does_not_overwrite_anchor_after_snapshot_failure(
    sqlite_storage: SQLiteStorage, monkeypatch: pytest.MonkeyPatch
) -> None:
    """No recovery copy means no content write and no tier change."""
    content_a = "There are 42 records."
    content_b = "No backups exist."
    anchor = Neuron.create(type=NeuronType.CONCEPT, content=content_a)
    other = Neuron.create(type=NeuronType.CONCEPT, content=content_b)
    await sqlite_storage.add_neuron(anchor)
    await sqlite_storage.add_neuron(other)
    fiber = Fiber.create(
        neuron_ids={anchor.id, other.id},
        synapse_ids=set(),
        anchor_neuron_id=anchor.id,
    )
    await sqlite_storage.add_fiber(fiber)
    monkeypatch.setattr(
        "neural_memory.engine.compression.compress_tier3_template",
        lambda *_args, **_kwargs: ("42 records no backups", 2),
    )

    async def _fail_snapshot(**_kwargs: object) -> None:
        raise RuntimeError("disk full")

    monkeypatch.setattr(sqlite_storage, "save_neuron_snapshot", _fail_snapshot)

    result = await CompressionEngine(sqlite_storage).compress_fiber(fiber, CompressionTier.TEMPLATE)

    assert result.skipped is True
    assert result.skip_reason == "anchor_snapshot_failed"
    stored_anchor = await sqlite_storage.get_neuron(anchor.id)
    assert stored_anchor is not None
    assert stored_anchor.content == content_a
    stored_fiber = await sqlite_storage.get_fiber(fiber.id)
    assert stored_fiber is not None
    assert stored_fiber.compression_tier == 0


def test_tier1_reserved_entity_slot_keeps_first_sentence() -> None:
    """The entity slot must not evict the preserved first sentence."""
    content = "Plain first sentence. V1.2.3 shipped. SQLite deployed."
    config = CompressionConfig(tier1_max_sentences=2)
    compressed, _ = compress_tier1_extractive(content, ["SQLite"], config)
    assert "Plain first sentence" in compressed
    assert "SQLite deployed" in compressed
