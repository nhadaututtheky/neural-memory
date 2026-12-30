"""Tests for dashboard API routes — timeline, fibers, fiber diagram endpoints."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any
from unittest.mock import AsyncMock

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from neural_memory.server.routes.dashboard_api import router


@dataclass
class FakeNeuron:
    """Minimal neuron for testing. Matches the Neuron fields the dashboard reads."""

    id: str
    content: str
    type: Any  # StrEnum-like with .value
    metadata: dict[str, Any] = field(default_factory=dict)
    created_at: str | None = None

    def is_currently_valid(self, now: Any) -> bool:
        """Dashboard timeline asks every neuron whether it is still current."""
        del now
        return True


@dataclass
class FakeFiber:
    """Minimal fiber for testing."""

    id: str
    summary: str = ""
    neuron_ids: list[str] = field(default_factory=list)


@dataclass
class FakeSynapse:
    """Minimal synapse for testing."""

    id: str
    source_id: str
    target_id: str
    type: Any
    weight: float = 1.0
    direction: Any = None


class FakeType:
    """Mimics a StrEnum with .value."""

    def __init__(self, value: str) -> None:
        self.value = value


class FakeDirection:
    """Mimics SynapseDirection."""

    def __init__(self, value: str) -> None:
        self.value = value


def _make_app() -> FastAPI:
    app = FastAPI()
    app.include_router(router)
    return app


@pytest.fixture()
def mock_storage() -> AsyncMock:
    storage = AsyncMock()
    storage.find_neurons = AsyncMock(return_value=[])
    storage.get_fibers = AsyncMock(return_value=[])
    storage.get_fiber = AsyncMock(return_value=None)
    storage.get_all_synapses = AsyncMock(return_value=[])
    storage.get_synapses_for_neurons = AsyncMock(return_value={})
    storage.get_neurons_batch = AsyncMock(return_value={})
    return storage


@pytest.fixture()
def client(mock_storage: AsyncMock) -> TestClient:
    app = _make_app()
    app.dependency_overrides = {}

    from neural_memory.server.routes.dashboard_api import get_storage

    app.dependency_overrides[get_storage] = lambda: mock_storage
    return TestClient(app)


class TestTimelineEndpoint:
    def test_empty_timeline(self, client: TestClient) -> None:
        resp = client.get("/api/dashboard/timeline")
        assert resp.status_code == 200
        data = resp.json()
        assert data["entries"] == []
        assert data["total"] == 0

    def test_timeline_with_neurons(self, client: TestClient, mock_storage: AsyncMock) -> None:
        neurons = [
            FakeNeuron(
                id="n1",
                content="Test memory",
                type=FakeType("concept"),
                metadata={"_created_at": "2026-02-10T10:00:00"},
            ),
            FakeNeuron(
                id="n2",
                content="Another memory",
                type=FakeType("entity"),
                metadata={"_created_at": "2026-02-11T12:00:00"},
            ),
        ]
        mock_storage.find_neurons.return_value = neurons

        resp = client.get("/api/dashboard/timeline")
        assert resp.status_code == 200
        data = resp.json()
        assert data["total"] == 2
        assert len(data["entries"]) == 2
        # Should be sorted descending by created_at
        assert data["entries"][0]["id"] == "n2"
        assert data["entries"][1]["id"] == "n1"

    def test_timeline_respects_limit(self, client: TestClient, mock_storage: AsyncMock) -> None:
        neurons = [
            FakeNeuron(
                id=f"n{i}",
                content=f"Memory {i}",
                type=FakeType("concept"),
                metadata={"_created_at": f"2026-02-{10 + i:02d}T10:00:00"},
            )
            for i in range(5)
        ]
        mock_storage.find_neurons.return_value = neurons

        resp = client.get("/api/dashboard/timeline?limit=2")
        assert resp.status_code == 200
        data = resp.json()
        assert len(data["entries"]) == 2

    def test_timeline_type_filter_in_response(
        self, client: TestClient, mock_storage: AsyncMock
    ) -> None:
        neurons = [
            FakeNeuron(
                id="n1",
                content="Concept memory",
                type=FakeType("concept"),
                metadata={"_created_at": "2026-02-10T10:00:00"},
            ),
        ]
        mock_storage.find_neurons.return_value = neurons

        resp = client.get("/api/dashboard/timeline")
        assert resp.status_code == 200
        entries = resp.json()["entries"]
        assert entries[0]["neuron_type"] == "concept"


class TestFibersEndpoint:
    def test_empty_fibers(self, client: TestClient) -> None:
        resp = client.get("/api/dashboard/fibers")
        assert resp.status_code == 200
        data = resp.json()
        assert data["fibers"] == []

    def test_fibers_list(self, client: TestClient, mock_storage: AsyncMock) -> None:
        fibers = [
            FakeFiber(id="f1", summary="Test fiber", neuron_ids=["n1", "n2"]),
            FakeFiber(id="f2", summary="Another fiber", neuron_ids=["n3"]),
        ]
        mock_storage.get_fibers.return_value = fibers

        resp = client.get("/api/dashboard/fibers")
        assert resp.status_code == 200
        data = resp.json()
        assert len(data["fibers"]) == 2
        assert data["fibers"][0]["id"] == "f1"
        assert data["fibers"][0]["neuron_count"] == 2
        assert data["fibers"][1]["neuron_count"] == 1

    def test_fibers_limit(self, client: TestClient, mock_storage: AsyncMock) -> None:
        fibers = [FakeFiber(id=f"f{i}", summary=f"Fiber {i}") for i in range(10)]
        mock_storage.get_fibers.return_value = fibers

        resp = client.get("/api/dashboard/fibers?limit=5")
        assert resp.status_code == 200
        # The endpoint passes limit to storage.get_fibers


class TestFiberDiagramEndpoint:
    def test_fiber_not_found(self, client: TestClient) -> None:
        resp = client.get("/api/dashboard/fiber/nonexistent/diagram")
        assert resp.status_code == 404

    def test_fiber_diagram_success(self, client: TestClient, mock_storage: AsyncMock) -> None:
        fiber = FakeFiber(id="f1", summary="Test", neuron_ids=["n1", "n2"])
        mock_storage.get_fiber.return_value = fiber

        n1 = FakeNeuron(id="n1", content="Node 1", type=FakeType("concept"))
        n2 = FakeNeuron(id="n2", content="Node 2", type=FakeType("entity"))
        mock_storage.get_neurons_batch.return_value = {"n1": n1, "n2": n2}

        syn = FakeSynapse(
            id="s1",
            source_id="n1",
            target_id="n2",
            type=FakeType("temporal"),
            weight=0.8,
            direction=FakeDirection("forward"),
        )
        mock_storage.get_synapses_for_neurons.return_value = {"n1": [syn], "n2": []}

        resp = client.get("/api/dashboard/fiber/f1/diagram")
        assert resp.status_code == 200
        data = resp.json()
        assert data["fiber_id"] == "f1"
        assert len(data["neurons"]) == 2
        assert len(data["synapses"]) == 1
        assert data["synapses"][0]["source_id"] == "n1"
        assert data["synapses"][0]["target_id"] == "n2"

    def test_fiber_diagram_no_synapses(self, client: TestClient, mock_storage: AsyncMock) -> None:
        fiber = FakeFiber(id="f1", summary="Test", neuron_ids=["n1"])
        mock_storage.get_fiber.return_value = fiber

        n1 = FakeNeuron(id="n1", content="Alone", type=FakeType("concept"))
        mock_storage.get_neurons_batch.return_value = {"n1": n1}
        mock_storage.get_synapses_for_neurons.return_value = {"n1": []}

        resp = client.get("/api/dashboard/fiber/f1/diagram")
        assert resp.status_code == 200
        data = resp.json()
        assert len(data["neurons"]) == 1
        assert len(data["synapses"]) == 0

    def test_fiber_diagram_filters_external_synapses(
        self, client: TestClient, mock_storage: AsyncMock
    ) -> None:
        """Synapses referencing external neurons should be excluded."""
        fiber = FakeFiber(id="f1", summary="Test", neuron_ids=["n1"])
        mock_storage.get_fiber.return_value = fiber

        n1 = FakeNeuron(id="n1", content="Inside", type=FakeType("concept"))
        mock_storage.get_neurons_batch.return_value = {"n1": n1}

        syn = FakeSynapse(
            id="s1",
            source_id="n1",
            target_id="n_external",  # not in fiber
            type=FakeType("related"),
            direction=FakeDirection("forward"),
        )
        mock_storage.get_synapses_for_neurons.return_value = {"n1": [syn]}

        resp = client.get("/api/dashboard/fiber/f1/diagram")
        assert resp.status_code == 200
        data = resp.json()
        assert len(data["synapses"]) == 0  # External synapse filtered


class TestVisualizeEndpoint:
    @pytest.mark.parametrize("bad_limit", ["abc", None, [1]])
    def test_non_integer_limit_returns_400(self, client: TestClient, bad_limit: Any) -> None:
        resp = client.post("/api/dashboard/visualize", json={"query": "x", "limit": bad_limit})
        assert resp.status_code == 400

    def test_overflowing_limit_returns_400(self, client: TestClient) -> None:
        # 1e400 is valid JSON; json.loads gives inf and int(inf) raises OverflowError
        resp = client.post(
            "/api/dashboard/visualize",
            content='{"query": "x", "limit": 1e400}',
            headers={"Content-Type": "application/json"},
        )
        assert resp.status_code == 400

    def test_numeric_string_limit_is_accepted(
        self, client: TestClient, mock_storage: AsyncMock
    ) -> None:
        resp = client.post("/api/dashboard/visualize", json={"query": "x", "limit": "7"})
        assert resp.status_code == 200
        mock_storage.find_neurons.assert_awaited_with(content_contains="x", limit=7)


# A GitHub-token-shaped literal (not a real credential) matched by a severity-3 pattern.
_FAKE_SECRET = "ghp_" + "a1B2c3D4e5F6g7H8i9J0k1L2m3N4o5P6q7R8"


class TestDashboardOutputMasking:
    """Memory text returned by dashboard routes must not leak stored secrets."""

    @pytest.fixture(autouse=True)
    def _isolated_config(self, tmp_path: Any, monkeypatch: pytest.MonkeyPatch) -> None:
        """Default safety config from an empty data dir (never the developer's own)."""
        import neural_memory.unified_config as uc

        monkeypatch.setenv("NEURALMEMORY_DIR", str(tmp_path))
        monkeypatch.setattr(uc, "_config", None)

    def test_timeline_masks_content_and_metadata(
        self, client: TestClient, mock_storage: AsyncMock
    ) -> None:
        mock_storage.find_neurons.return_value = [
            FakeNeuron(
                id="n1",
                content=f"deploy with token {_FAKE_SECRET} on friday",
                type=FakeType("concept"),
                metadata={"_created_at": "2026-02-10T10:00:00", "note": f"key {_FAKE_SECRET}"},
            ),
        ]

        resp = client.get("/api/dashboard/timeline")

        assert resp.status_code == 200
        assert _FAKE_SECRET not in resp.text
        entry = resp.json()["entries"][0]
        assert "[REDACTED]" in entry["content"]
        assert "deploy with token" in entry["content"]  # surrounding text stays readable
        assert entry["metadata"]["_created_at"] == "2026-02-10T10:00:00"  # untouched
        assert "[REDACTED]" in entry["metadata"]["note"]

    def test_fiber_list_masks_summary(self, client: TestClient, mock_storage: AsyncMock) -> None:
        mock_storage.get_fibers.return_value = [
            FakeFiber(id="f1", summary=f"rotate {_FAKE_SECRET} soon", neuron_ids=["n1"])
        ]

        resp = client.get("/api/dashboard/fibers")

        assert _FAKE_SECRET not in resp.text
        assert "[REDACTED]" in resp.json()["fibers"][0]["summary"]

    def test_fiber_diagram_masks_neuron_content(
        self, client: TestClient, mock_storage: AsyncMock
    ) -> None:
        mock_storage.get_fiber.return_value = FakeFiber(id="f1", neuron_ids=["n1"])
        mock_storage.get_neurons_batch.return_value = {
            "n1": FakeNeuron(
                id="n1",
                content=f"secret={_FAKE_SECRET} token: {_FAKE_SECRET}",
                type=FakeType("concept"),
            )
        }

        resp = client.get("/api/dashboard/fiber/f1/diagram")

        assert resp.status_code == 200
        assert _FAKE_SECRET not in resp.text
        assert "[REDACTED]" in resp.json()["neurons"][0]["content"]

    def test_plain_content_is_unchanged(self, client: TestClient, mock_storage: AsyncMock) -> None:
        mock_storage.find_neurons.return_value = [
            FakeNeuron(id="n1", content="Ordinary note about lunch", type=FakeType("concept"))
        ]
        resp = client.get("/api/dashboard/timeline")
        assert resp.json()["entries"][0]["content"] == "Ordinary note about lunch"

    def test_masking_can_be_disabled_via_safety_config(
        self, client: TestClient, mock_storage: AsyncMock, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from dataclasses import replace

        import neural_memory.unified_config as uc

        cfg = uc.get_config()
        monkeypatch.setattr(
            uc, "get_config", lambda: replace(cfg, safety=replace(cfg.safety, redact_output=False))
        )
        mock_storage.find_neurons.return_value = [
            FakeNeuron(id="n1", content=f"token {_FAKE_SECRET}", type=FakeType("concept"))
        ]

        resp = client.get("/api/dashboard/timeline")

        assert _FAKE_SECRET in resp.json()["entries"][0]["content"]
