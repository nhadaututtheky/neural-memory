"""OKF mirror output is deterministic, link-based, and safe to resync."""

from __future__ import annotations

import os
import subprocess
import sys
import urllib.request
from pathlib import Path

import pytest
import pytest_asyncio

from neural_memory.core.brain import Brain
from neural_memory.core.neuron import Neuron, NeuronType
from neural_memory.core.synapse import Synapse, SynapseType
from neural_memory.mirror.sync import write_mirror
from neural_memory.storage.memory_store import InMemoryStorage

_VALIDATE_URL = (
    "https://raw.githubusercontent.com/open-knowledge-format/"
    "open-knowledge-format/main/skills/okf-generate/scripts/validate.py"
)


@pytest_asyncio.fixture
async def closed_brain() -> InMemoryStorage:
    brain = Brain.create(name="okf", config=Brain.create(name="x").config)
    store = InMemoryStorage()
    await store.save_brain(brain)
    store.set_brain(brain.id)
    await store.add_neuron(
        Neuron.create(
            neuron_id="old",
            type=NeuronType.CONCEPT,
            content="We deploy the worker to heroku.",
            metadata={"topic": "deploy", "_valid_until": "2026-06-01T00:00:00"},
        )
    )
    await store.add_neuron(
        Neuron.create(
            neuron_id="new",
            type=NeuronType.CONCEPT,
            content="We deploy the worker to fly.",
            metadata={"topic": "deploy"},
        )
    )
    await store.add_neuron(
        Neuron.create(
            neuron_id="other",
            type=NeuronType.CONCEPT,
            content="The cache is Redis.",
            metadata={"topic": "deploy"},
        )
    )
    await store.add_synapse(
        Synapse.create(source_id="new", target_id="old", type=SynapseType.SUPERSEDES, weight=1.0)
    )
    await store.add_synapse(
        Synapse.create(source_id="new", target_id="other", type=SynapseType.CONTRADICTS, weight=0.4)
    )
    await store.add_synapse(
        Synapse.create(
            source_id="new", target_id="other", type=SynapseType.EVIDENCE_FOR, weight=0.4
        )
    )
    return store


@pytest.mark.asyncio
async def test_okf_mirror_uses_frontmatter_and_markdown_links(
    closed_brain: InMemoryStorage, tmp_path: Path
) -> None:
    result = await write_mirror(closed_brain, tmp_path, brain_name="okf", output_format="okf")
    assert result.memories == 3
    root = (tmp_path / "index.md").read_text(encoding="utf-8")
    assert root.startswith("---\n")
    assert 'okf_version: "0.3"' in root
    assert "[[ " not in root and "[[" not in root
    assert (tmp_path / "deploy" / "index.md").is_file()
    assert not (tmp_path / "README.md").exists()

    old = (tmp_path / "deploy" / "old.md").read_text(encoding="utf-8")
    assert old.startswith("---\n")
    assert "status: deprecated" in old
    assert 'superseded_by: "/deploy/new.md"' in old
    assert "[[" not in old

    new = (tmp_path / "deploy" / "new.md").read_text(encoding="utf-8")
    assert "status: stable" in new
    assert "x-nm-contradicts:" in new
    assert "x-nm-corroborates:" in new
    assert "[old](/deploy/old.md)" in new

    again = await write_mirror(closed_brain, tmp_path, brain_name="okf", output_format="okf")
    assert again.written == 0
    assert again.skipped == again.files


@pytest.mark.asyncio
async def test_okf_sync_deletes_only_generated_files(
    closed_brain: InMemoryStorage, tmp_path: Path
) -> None:
    await write_mirror(closed_brain, tmp_path, brain_name="okf", output_format="okf")
    keeper = tmp_path / "notes.md"
    keeper.write_text("mine\n", encoding="utf-8")
    await closed_brain.delete_neuron("other")
    result = await write_mirror(closed_brain, tmp_path, brain_name="okf", output_format="okf")
    assert result.removed == 1
    assert not (tmp_path / "deploy" / "other.md").exists()
    assert keeper.read_text(encoding="utf-8") == "mine\n"


def _validator(tmp_path: Path) -> Path | None:
    configured = os.environ.get("OKF_VALIDATE_PY")
    if configured and Path(configured).is_file():
        return Path(configured)
    dest = tmp_path / "validate.py"
    try:
        urllib.request.urlretrieve(_VALIDATE_URL, dest)
    except OSError:
        return None
    return dest if dest.is_file() else None


@pytest.mark.asyncio
async def test_okf_bundle_passes_upstream_strict_validator(
    closed_brain: InMemoryStorage, tmp_path: Path
) -> None:
    pytest.importorskip("yaml")
    bundle = tmp_path / "bundle"
    await write_mirror(closed_brain, bundle, brain_name="okf", output_format="okf")
    validator = _validator(tmp_path)
    if validator is None:
        pytest.skip("OKF validate.py is unavailable")
    completed = subprocess.run(  # noqa: S603
        [sys.executable, str(validator), str(bundle), "--strict"],
        check=False,
        capture_output=True,
        text=True,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr
