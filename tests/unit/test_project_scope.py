"""Project scoping for recall/context, consolidation and `nmem list`."""

from __future__ import annotations

import json
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import pytest

from neural_memory.engine.consolidation import _split_groups_by_project, _typed_memory_to_carry
from neural_memory.engine.project_scope import ProjectScope, resolve_project_name

# ── Project resolution ────────────────────────────────────────────


@pytest.fixture
def no_git(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("NMEM_PROJECT", raising=False)
    monkeypatch.setattr("neural_memory.engine.project_scope._git_repo_name", lambda: None)


def test_resolve_explicit_beats_env(no_git: None, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("NMEM_PROJECT", "infra")
    assert resolve_project_name("shop-app") == ("shop-app", "argument")
    assert resolve_project_name(None) == ("infra", "env")


@pytest.mark.parametrize("value", ["*", "all", "ALL"])
def test_resolve_wildcard_disables_scope(no_git: None, value: str) -> None:
    assert resolve_project_name(value) == (None, "all")


def test_resolve_git_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("NMEM_PROJECT", raising=False)
    monkeypatch.setattr("neural_memory.engine.project_scope._git_repo_name", lambda: "repo-x")
    assert resolve_project_name(None) == ("repo-x", "git")


class _FakeStorage:
    def __init__(self, projects: dict[str, str], typed: dict[str, Any], fibers: dict[str, Any]):
        self._projects = projects  # name -> id
        self._typed = typed
        self._fibers = fibers

    async def get_project_by_name(self, name: str) -> Any:
        for pname, pid in self._projects.items():
            if pname.lower() == name.lower():
                return SimpleNamespace(id=pid, name=pname)
        return None

    async def list_projects(self, limit: int = 100) -> list[Any]:
        return [SimpleNamespace(id=pid, name=n) for n, pid in self._projects.items()]

    async def get_typed_memory(self, fiber_id: str) -> Any:
        return self._typed.get(fiber_id)

    async def get_fiber(self, fiber_id: str) -> Any:
        return self._fibers.get(fiber_id)

    async def find_fibers_batch(self, neuron_ids: list[str], limit_per_neuron: int = 10) -> Any:
        return [f for f in self._fibers.values() if f.anchor_neuron_id in neuron_ids]


def _fiber(fid: str, anchor: str, *, column: bool = False, tags: set[str] | None = None) -> Any:
    return SimpleNamespace(
        id=fid,
        anchor_neuron_id=anchor,
        metadata={"_column": True} if column else {},
        tags=frozenset(tags or ()),
    )


def _tm(project_id: str | None, tags: set[str] | None = None) -> Any:
    return SimpleNamespace(project_id=project_id, tags=frozenset(tags or ()))


async def test_scope_rules(no_git: None) -> None:
    storage = _FakeStorage(
        projects={"shop-app": "P1", "infra": "P2"},
        typed={"own": _tm("P1"), "other": _tm("P2"), "none": _tm(None), "primary": _tm("P2")},
        fibers={
            "own": _fiber("own", "a1"),
            "other": _fiber("other", "a2"),
            "none": _fiber("none", "a3"),
            "tagged": _fiber("tagged", "a4", tags={"Infra", "deploy"}),
            "both": _fiber("both", "a5", tags={"infra", "shop-app"}),
            "primary": _fiber("primary", "a6"),
            "column": _fiber("column", "a6", column=True),
        },
    )
    scope = await ProjectScope.build(storage, "shop-app")
    assert scope is not None

    assert await scope.allows("own")
    assert not await scope.allows("other")
    assert await scope.allows("none")  # no project info → visible (backward compat)
    assert not await scope.allows("tagged")  # tagged with another project's name
    assert await scope.allows("both")  # tagged with ours too
    assert not await scope.allows("column")  # resolved through its primary twin
    assert scope.summary()["hidden_other_projects"] == 3


async def test_scope_metadata_project_id(no_git: None) -> None:
    fiber = _fiber("col", "a9", column=True)
    fiber.metadata["_project_id"] = "P2"
    storage = _FakeStorage({"shop-app": "P1", "infra": "P2"}, {}, {"col": fiber})
    scope = await ProjectScope.build(storage, "shop-app")
    assert scope is not None
    assert not await scope.allows("col")


async def test_implicit_unknown_project_means_no_scope(
    no_git: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("NMEM_PROJECT", "not-a-project")
    storage = _FakeStorage({"shop-app": "P1"}, {}, {})
    assert await ProjectScope.build(storage, None) is None


# ── Consolidation keeps projects apart ────────────────────────────


def test_split_groups_by_project() -> None:
    typed = {0: _tm("P1"), 1: _tm("P1"), 2: _tm("P2"), 3: _tm(None), 4: None}
    groups = [[0, 1, 3], [0, 2, 3, 4], [3, 4]]

    out = _split_groups_by_project(groups, typed)

    assert [0, 1, 3] in out  # single project + project-less: unchanged
    assert [3, 4] in out
    assert [0] in out and [2] in out and [3, 4] in out  # split across P1/P2
    assert not any(set(g) >= {0, 2} for g in out)


def test_typed_memory_to_carry_prefers_project_and_priority() -> None:
    low = SimpleNamespace(project_id="P1", priority=3, tags=frozenset())
    high = SimpleNamespace(project_id="P1", priority=8, tags=frozenset())
    assert _typed_memory_to_carry([None, low, high]) is high
    assert _typed_memory_to_carry([None, _tm(None)]) is None


# ── Consolidation merge end-to-end (InMemoryStorage) ──────────────


async def _merge_store(project_ids: tuple[str | None, str | None]) -> Any:
    from neural_memory.core.brain import Brain
    from neural_memory.core.fiber import Fiber
    from neural_memory.core.memory_types import MemoryType, TypedMemory
    from neural_memory.core.neuron import Neuron, NeuronType
    from neural_memory.storage.memory_store import InMemoryStorage
    from neural_memory.utils.timeutils import utcnow

    store = InMemoryStorage()
    brain = Brain.create(name="merge_test", brain_id="merge-brain")
    await store.save_brain(brain)
    store.set_brain(brain.id)
    for nid, content in (("n1", "stripe webhook"), ("n2", "raw body"), ("n3", "json parser")):
        await store.add_neuron(
            Neuron.create(type=NeuronType.CONCEPT, content=content, neuron_id=nid)
        )
    now = utcnow()
    for fid, nids, pid in (
        ("f1", {"n1", "n2"}, project_ids[0]),
        ("f2", {"n1", "n3"}, project_ids[1]),
    ):
        await store.add_fiber(
            Fiber(id=fid, neuron_ids=nids, synapse_ids=set(), anchor_neuron_id="n1", created_at=now)
        )
        await store.add_typed_memory(
            TypedMemory.create(fiber_id=fid, memory_type=MemoryType.ERROR, project_id=pid)
        )
    return store


async def test_merge_keeps_project_on_merged_fiber() -> None:
    from neural_memory.engine.consolidation import (
        ConsolidationConfig,
        ConsolidationEngine,
        ConsolidationReport,
    )

    store = await _merge_store(("P1", "P1"))
    report = ConsolidationReport()
    await ConsolidationEngine(
        store, config=ConsolidationConfig(merge_overlap_threshold=0.3)
    )._merge(report, dry_run=False)

    assert report.fibers_created == 1
    merged_id = report.merge_details[0].merged_fiber_id
    tm = await store.get_typed_memory(merged_id)
    assert tm is not None and tm.project_id == "P1"


async def test_merge_never_crosses_projects() -> None:
    from neural_memory.engine.consolidation import (
        ConsolidationConfig,
        ConsolidationEngine,
        ConsolidationReport,
    )

    store = await _merge_store(("P1", "P2"))
    report = ConsolidationReport()
    await ConsolidationEngine(
        store, config=ConsolidationConfig(merge_overlap_threshold=0.3)
    )._merge(report, dry_run=False)

    assert report.fibers_created == 0
    assert await store.get_fiber("f1") is not None
    assert await store.get_fiber("f2") is not None


# ── `nmem list --project` must not fall back to every fiber ───────


def test_list_project_with_no_matches_returns_empty() -> None:
    from unittest.mock import AsyncMock, MagicMock

    import typer
    from typer.testing import CliRunner

    from neural_memory.cli.commands.listing import list_memories

    storage = MagicMock()
    storage.get_project_by_name = AsyncMock(return_value=SimpleNamespace(id="P2", name="infra"))
    storage.find_typed_memories = AsyncMock(return_value=[])
    storage.get_fibers = AsyncMock(
        return_value=[SimpleNamespace(id="shop-fiber", summary="Shop checkout uses Stripe")]
    )

    app = typer.Typer()
    app.command()(list_memories)
    with (
        patch("neural_memory.cli.commands.listing.get_config", return_value=MagicMock()),
        patch(
            "neural_memory.cli.commands.listing.get_storage", new=AsyncMock(return_value=storage)
        ),
    ):
        result = CliRunner().invoke(app, ["--project", "infra", "--json"])

    assert result.exit_code == 0, result.output
    data = json.loads(result.output)
    assert data["count"] == 0
    assert data["memories"] == []
    assert data["project_filter"] == "infra"
    storage.get_fibers.assert_not_called()
