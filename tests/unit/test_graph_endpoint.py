"""GET /api/graph returns the edges among the page, and the real totals."""

from __future__ import annotations

from collections.abc import Generator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from neural_memory.server.app import create_app


@pytest.fixture
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Generator[TestClient, None, None]:
    import neural_memory.unified_config as uc

    monkeypatch.setenv("NEURALMEMORY_DIR", str(tmp_path))
    monkeypatch.setattr(uc, "_config", None)
    saved = uc._storage_cache.copy()
    uc._storage_cache.clear()
    try:
        app = create_app()
        with TestClient(app) as test_client:
            yield test_client
    finally:
        uc._storage_cache.clear()
        uc._storage_cache.update(saved)


def _neuron(client: TestClient, brain_id: str, neuron_id: str) -> None:
    response = client.post(
        "/memory/neurons",
        json={"id": neuron_id, "type": "concept", "content": f"memory {neuron_id}"},
        headers={"X-Brain-ID": brain_id},
    )
    assert response.status_code == 200, response.text


def _synapse(
    client: TestClient,
    brain_id: str,
    synapse_id: str,
    source: str,
    target: str,
    weight: float,
) -> None:
    response = client.post(
        "/memory/synapses",
        json={
            "id": synapse_id,
            "source_id": source,
            "target_id": target,
            "type": "related_to",
            "weight": weight,
        },
        headers={"X-Brain-ID": brain_id},
    )
    assert response.status_code == 200, response.text


def test_graph_returns_edges_between_the_page_and_real_totals(client: TestClient) -> None:
    brain_id = client.post("/brain/create", json={"name": "graph_page"}).json()["id"]
    headers = {"X-Brain-ID": brain_id}
    for neuron_id in ("a0", "a1", "a2", "a3", "b0"):
        _neuron(client, brain_id, neuron_id)
    # a0-a1 and a1-a2 stay inside the first page (a0, a1, a2).
    # a0-b0 and a3-b0 do not, and must not be substituted in from a global cap.
    _synapse(client, brain_id, "s-inside-light", "a0", "a1", 0.4)
    _synapse(client, brain_id, "s-inside-heavy", "a1", "a2", 0.9)
    _synapse(client, brain_id, "s-leaves-page", "a0", "b0", 0.95)
    _synapse(client, brain_id, "s-outside", "a3", "b0", 0.2)

    response = client.get("/api/graph?limit=3", headers=headers)
    assert response.status_code == 200, response.text
    body = response.json()

    assert [neuron["id"] for neuron in body["neurons"]] == ["a0", "a1", "a2"]
    for neuron in body["neurons"]:
        assert isinstance(neuron["created_at"], str) and neuron["created_at"]
        assert neuron["lifecycle_state"] == "active"
        assert isinstance(neuron["metadata"], dict)
    assert body["total_neurons"] == 5
    assert body["total_synapses"] == 4
    assert [synapse["id"] for synapse in body["synapses"]] == [
        "s-inside-heavy",
        "s-inside-light",
    ]
    assert body["synapses_truncated"] is False
    assert body["stats"]["neuron_count"] == 3
    assert body["stats"]["synapse_count"] == 2

    later = client.get("/api/graph?limit=2&offset=3", headers=headers)
    assert later.status_code == 200, later.text
    assert [neuron["id"] for neuron in later.json()["neurons"]] == ["a3", "b0"]


def test_graph_edges_returns_only_edges_inside_the_focus(client: TestClient) -> None:
    brain_id = client.post("/brain/create", json={"name": "edges"}).json()["id"]
    headers = {"X-Brain-ID": brain_id}
    for neuron_id in ("a", "b", "c"):
        _neuron(client, brain_id, neuron_id)
    _synapse(client, brain_id, "s-ab", "a", "b", 0.8)
    _synapse(client, brain_id, "s-bc", "b", "c", 0.4)

    response = client.post("/api/graph/edges", json={"neuron_ids": ["a", "b"]}, headers=headers)
    assert response.status_code == 200, response.text
    body = response.json()
    assert [row["id"] for row in body["synapses"]] == ["s-ab"]
    assert body["synapses_truncated"] is False


def test_recall_feedback_is_stored_without_changing_a_plain_neuron_rank(
    client: TestClient,
) -> None:
    brain_id = client.post("/brain/create", json={"name": "feedback"}).json()["id"]
    headers = {"X-Brain-ID": brain_id}
    _neuron(client, brain_id, "mem-1")

    response = client.post(
        "/api/dashboard/neuron/mem-1/recall-feedback",
        json={"verdict": "wrong"},
        headers=headers,
    )
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["verdict"] == "wrong"
    assert body["ranking"] == "stored_only"
    assert body["success_rate"] is None

    graph = client.get("/api/graph?limit=10", headers=headers)
    assert graph.status_code == 200
    neuron = next(row for row in graph.json()["neurons"] if row["id"] == "mem-1")
    assert neuron["metadata"]["recall_verdict"] == "wrong"


@pytest.mark.asyncio
async def test_synapses_among_orders_by_weight_and_limits(tmp_path: Path) -> None:
    from neural_memory.core.brain import Brain
    from neural_memory.core.neuron import Neuron, NeuronType
    from neural_memory.core.synapse import Synapse, SynapseType
    from neural_memory.storage.sql import SQLStorage
    from neural_memory.storage.sql.sqlite_dialect import SQLiteDialect

    storage = SQLStorage(SQLiteDialect(tmp_path / "cap.db"))
    await storage.initialize()
    brain = Brain.create(name="cap", brain_id="cap")
    await storage.save_brain(brain)
    storage.set_brain(brain.id)
    for neuron_id in ("n0", "n1", "n2"):
        await storage.add_neuron(
            Neuron.create(NeuronType.CONCEPT, f"memory {neuron_id}", neuron_id=neuron_id)
        )
    await storage.add_synapse(
        Synapse.create("n0", "n1", SynapseType.RELATED_TO, weight=0.2, synapse_id="light")
    )
    await storage.add_synapse(
        Synapse.create("n1", "n2", SynapseType.RELATED_TO, weight=0.8, synapse_id="heavy")
    )

    capped = await storage.get_synapses_among(["n0", "n1", "n2"], limit=1)
    assert [row.id for row in capped] == ["heavy"]
    outside = await storage.get_synapses_among(["n0"], limit=10)
    assert outside == []
    await storage.close()
