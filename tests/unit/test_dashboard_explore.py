"""Dashboard contract fixes: masking, paging, synapse stats, recall, detail."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from neural_memory.core.brain import Brain
from neural_memory.core.memory_types import MemoryType, TypedMemory
from neural_memory.server.routes.dashboard_api import (
    _resolved_brain_id,
    get_brain,
    get_storage,
    router,
)
from tests.unit.test_dashboard_api import FakeDirection, FakeNeuron, FakeSynapse, FakeType


@dataclass
class _Fiber:
    id: str
    anchor_neuron_id: str
    summary: str = ""


def _client(storage: AsyncMock) -> TestClient:
    app = FastAPI()
    app.include_router(router)
    app.dependency_overrides[get_storage] = lambda: storage
    return TestClient(app)


@pytest.fixture()
def storage() -> AsyncMock:
    mock = AsyncMock()
    mock.find_neurons = AsyncMock(return_value=[])
    mock.get_fibers = AsyncMock(return_value=[])
    mock.get_all_synapses = AsyncMock(return_value=[])
    mock.get_neuron = AsyncMock(return_value=None)
    mock.get_synapses = AsyncMock(return_value=[])
    mock.get_neurons_batch = AsyncMock(return_value={})
    mock.get_fibers_for_neurons = AsyncMock(return_value=[])
    mock.get_typed_memory = AsyncMock(return_value=None)
    mock.get_fiber = AsyncMock(return_value=None)
    mock.list_projects = AsyncMock(return_value=[])
    mock.find_typed_memories = AsyncMock(return_value=[])
    return mock


def test_resolved_brain_id_prefers_storage_id() -> None:
    storage = AsyncMock()
    storage.find_brain_by_name.return_value = SimpleNamespace(id="uuid-1")
    assert asyncio.run(_resolved_brain_id(storage, "work")) == "uuid-1"

    storage.find_brain_by_name.return_value = None
    assert asyncio.run(_resolved_brain_id(storage, "work")) == "work"


def test_timeline_offset_pages_after_sort(storage: AsyncMock) -> None:
    storage.find_neurons.return_value = [
        FakeNeuron(
            id=f"n{i}",
            content=f"Memory {i}",
            type=FakeType("concept"),
            metadata={"_created_at": f"2026-02-{10 + i:02d}T10:00:00"},
        )
        for i in range(5)
    ]
    resp = _client(storage).get("/api/dashboard/timeline?limit=2&offset=2")
    assert resp.status_code == 200
    data = resp.json()
    assert data["total"] == 5
    assert [row["id"] for row in data["entries"]] == ["n2", "n1"]


def test_timeline_masks_secret_content(storage: AsyncMock) -> None:
    storage.find_neurons.return_value = [
        FakeNeuron(
            id="n1",
            content="password=hunter2",
            type=FakeType("concept"),
            metadata={"note": "token=abcdefghijklmnopqrstuvwxyz"},
        )
    ]
    resp = _client(storage).get("/api/dashboard/timeline")
    assert resp.status_code == 200
    entry = resp.json()["entries"][0]
    assert "hunter2" not in entry["content"]
    assert "[REDACTED]" in entry["content"]
    assert "abcdefghijklmnopqrstuvwxyz" not in entry["metadata"]["note"]


def test_daily_stats_counts_synapses(storage: AsyncMock) -> None:
    now = datetime.now(UTC)
    storage.get_all_synapses.return_value = [
        SimpleNamespace(id="s1", created_at=now),
        SimpleNamespace(id="s2", created_at=now - timedelta(days=40)),
    ]
    resp = _client(storage).get("/api/dashboard/timeline/daily-stats?days=7")
    assert resp.status_code == 200
    today = now.strftime("%Y-%m-%d")
    rows = {row["date"]: row for row in resp.json()}
    assert rows[today]["synapses_created"] == 1
    assert sum(row["synapses_created"] for row in rows.values()) == 1


def test_projects_endpoint(storage: AsyncMock) -> None:
    storage.list_projects.return_value = [
        SimpleNamespace(
            id="p1",
            name="atlas-search",
            description="Ranking work",
            priority=2.0,
            tags={"search"},
            end_date=None,
        )
    ]
    storage.find_typed_memories.return_value = [SimpleNamespace(id="m1")]
    resp = _client(storage).get("/api/dashboard/projects")
    assert resp.status_code == 200
    body = resp.json()
    assert body["total"] == 1
    assert body["projects"][0]["name"] == "atlas-search"
    assert body["projects"][0]["memory_count"] == 1
    assert body["projects"][0]["ongoing"] is True


def test_neuron_detail_includes_provenance_and_masks(storage: AsyncMock) -> None:
    storage.get_neuron.return_value = FakeNeuron(
        id="n1",
        content="password=hunter2",
        type=FakeType("concept"),
        created_at=datetime(2026, 3, 1, tzinfo=UTC),
    )
    storage.get_synapses.side_effect = lambda **kwargs: (
        [
            FakeSynapse(
                id="s1",
                source_id="n1",
                target_id="n2",
                type=FakeType("related"),
                direction=FakeDirection("forward"),
                weight=0.6,
            )
        ]
        if kwargs.get("source_id") == "n1"
        else []
    )
    storage.get_neurons_batch.return_value = {
        "n2": FakeNeuron(id="n2", content="neighbor fact", type=FakeType("entity"))
    }
    storage.get_fibers_for_neurons.return_value = [
        _Fiber(id="f1", anchor_neuron_id="n1", summary="search decision")
    ]
    storage.get_typed_memory.return_value = TypedMemory.create(
        fiber_id="f1",
        memory_type=MemoryType.DECISION,
        trust_score=0.8,
        project_id="p1",
        tier="hot",
        tags={"search"},
    )
    storage.get_project.return_value = SimpleNamespace(id="p1", name="atlas-search")

    resp = _client(storage).get("/api/dashboard/neuron/n1")
    assert resp.status_code == 200
    body = resp.json()
    assert "hunter2" not in body["content"]
    assert body["memory"]["tier"] == "hot"
    assert body["memory"]["project_name"] == "atlas-search"
    assert body["memory"]["trust_score"] == 0.8
    assert body["memory"]["provenance"]["source"] == "user_input"
    assert body["neighbors"][0]["id"] == "n2"
    assert body["neighbors"][0]["content"] == "neighbor fact"


def test_neuron_detail_missing(storage: AsyncMock) -> None:
    resp = _client(storage).get("/api/dashboard/neuron/missing")
    assert resp.status_code == 404


def test_recall_ranks_activations_and_masks_answer(
    storage: AsyncMock, monkeypatch: pytest.MonkeyPatch
) -> None:
    brain = Brain.create(name="demo", brain_id="demo")

    class _Result:
        answer = "the key is api_key=sk_live_abcdefghijklmnop"
        confidence = 0.81
        depth_used = SimpleNamespace(value=1)
        neurons_activated = 2
        fibers_matched = ["f1"]
        latency_ms = 9.5
        context = "context api_key=sk_live_abcdefghijklmnop"
        metadata = {"activation_levels": {"n2": 0.2, "n1": 0.9}}

    class _Pipeline:
        def __init__(self, storage: Any, config: Any) -> None:
            self.storage = storage
            self.config = config

        async def query(self, **kwargs: Any) -> _Result:
            assert kwargs["query"] == "where is the key"
            return _Result()

    monkeypatch.setattr("neural_memory.engine.retrieval.ReflexPipeline", _Pipeline)
    storage.get_neurons_batch.return_value = {
        "n1": FakeNeuron(id="n1", content="primary store", type=FakeType("concept")),
        "n2": FakeNeuron(id="n2", content="backup store", type=FakeType("entity")),
    }
    storage.get_fiber.return_value = _Fiber(id="f1", anchor_neuron_id="n1", summary="deploy note")

    client = _client(storage)
    client.app.dependency_overrides[get_brain] = lambda: brain
    resp = client.post("/api/dashboard/recall", json={"query": "where is the key", "depth": 1})
    assert resp.status_code == 200
    body = resp.json()
    assert "sk_live_" not in body["answer"]
    assert "sk_live_" not in body["context"]
    assert [row["id"] for row in body["activated"]] == ["n1", "n2"]
    assert body["activated"][0]["activation"] == 0.9
    assert [row["id"] for row in body["trail"]] == ["n1", "n2"]
    assert body["trail"][0]["hop"] == 0
    assert body["fibers"][0]["summary"] == "deploy note"
    assert body["depth_used"] == 1


def test_memory_show_and_fiber_use_the_same_redaction(storage: AsyncMock, tmp_path: Any) -> None:
    """``/memory/show`` and ``/memory/fiber`` feed detail views and must mask too."""
    from fastapi import FastAPI

    import neural_memory.unified_config as uc
    from neural_memory.server.routes.memory import get_brain as memory_get_brain
    from neural_memory.server.routes.memory import get_storage as memory_get_storage
    from neural_memory.server.routes.memory import router as memory_router

    monkeypatch = pytest.MonkeyPatch()
    monkeypatch.setenv("NEURALMEMORY_DIR", str(tmp_path))
    monkeypatch.setattr(uc, "_config", None)

    secret = "ghp_" + "a1B2c3D4e5F6g7H8i9J0k1L2m3N4o5P6q7R8"
    storage.get_neuron.return_value = FakeNeuron(
        id="n1",
        content=f"token {secret}",
        type=FakeType("concept"),
    )
    storage.get_synapses.return_value = []
    storage.get_fiber.return_value = SimpleNamespace(
        id="f1",
        neuron_ids=["n1"],
        synapse_ids=[],
        anchor_neuron_id="n1",
        time_start=None,
        time_end=None,
        coherence=0.5,
        salience=0.5,
        frequency=1,
        summary=f"rotate {secret}",
        tags=set(),
        created_at=datetime.now(UTC),
    )

    app = FastAPI()
    app.include_router(memory_router)
    app.dependency_overrides[memory_get_storage] = lambda: storage
    app.dependency_overrides[memory_get_brain] = lambda: Brain.create(name="demo", brain_id="demo")
    client = TestClient(app)
    try:
        shown = client.get("/memory/show/n1")
        fiber = client.get("/memory/fiber/f1")
    finally:
        monkeypatch.undo()

    assert shown.status_code == 200
    assert secret not in shown.text
    assert "[REDACTED]" in shown.json()["content"]
    assert fiber.status_code == 200
    assert secret not in fiber.text
    assert "[REDACTED]" in fiber.json()["summary"]


def test_recall_rejects_empty_query(storage: AsyncMock) -> None:
    resp = _client(storage).post("/api/dashboard/recall", json={"query": ""})
    assert resp.status_code == 422
