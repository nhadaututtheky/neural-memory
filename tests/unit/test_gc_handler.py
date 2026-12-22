"""Tests for the nmem_gc MCP handler (Phase 5)."""

from __future__ import annotations

from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

from neural_memory.core.brain import Brain
from neural_memory.core.fiber import Fiber
from neural_memory.core.neuron import Neuron, NeuronType
from neural_memory.storage.memory_store import InMemoryStorage


async def _storage_with_tombstone() -> tuple[InMemoryStorage, Fiber]:
    storage = InMemoryStorage()
    brain = Brain.create(name="gc-handler")
    await storage.save_brain(brain)
    storage.set_brain(brain.id)
    neuron = Neuron(
        id="n1",
        type=NeuronType.CONCEPT,
        content="The deploy failed because the migration was not applied.",
    )
    await storage.add_neuron(neuron)
    fiber = Fiber(
        id="f-tomb",
        neuron_ids={neuron.id},
        synapse_ids=set(),
        anchor_neuron_id=neuron.id,
        metadata={"_tombstone": True},
    )
    await storage.add_fiber(fiber)
    return storage, fiber


def _server() -> Any:
    from neural_memory.mcp.server import MCPServer
    from neural_memory.unified_config import BudgetRetrievalConfig, EncryptionConfig, ToolTierConfig

    with patch("neural_memory.mcp.server.get_config") as mock_cfg:
        mock_cfg.return_value = MagicMock(
            current_brain="test",
            tool_tier=ToolTierConfig(tier="full"),
            budget=BudgetRetrievalConfig(),
            auto=MagicMock(enabled=False),
            encryption=EncryptionConfig(enabled=False),
            data_dir=MagicMock(),
        )
        return MCPServer()


class TestGCHandler:
    async def test_report_by_default(self) -> None:
        storage, _ = await _storage_with_tombstone()
        server = _server()
        with patch.object(server, "get_storage", return_value=storage):
            response = await server._gc({"query": "ignored"})
        assert response["action"] == "report"
        assert response["counts"]["tombstoned"] == 1
        assert response["items"][0]["class"] == "tombstoned"
        assert response["items"][0]["structural"] is True

    async def test_apply_is_capped(self) -> None:
        storage, fiber = await _storage_with_tombstone()
        server = _server()
        with patch.object(server, "get_storage", return_value=storage):
            zero = await server._gc({"action": "apply", "cap": 0})
            assert zero["applied"] == 0
            stored = await storage.get_fiber(fiber.id)
            assert stored is not None
            assert "_gc_archived" not in stored.metadata

            applied = await server._gc({"action": "apply", "cap": 10})
            assert applied["applied"] == 1
            assert applied["applied_ids"] == [fiber.id]
            stored = await storage.get_fiber(fiber.id)
            assert stored is not None
            assert stored.metadata["_gc_archived"] is True

    async def test_compact_drops_items(self) -> None:
        storage, _ = await _storage_with_tombstone()
        server = _server()
        with patch.object(server, "get_storage", return_value=storage):
            response = await server._gc({"compact": True})
        assert "items" not in response
        assert response["counts"]["tombstoned"] == 1

    async def test_invalid_arguments_are_errors(self) -> None:
        storage, _ = await _storage_with_tombstone()
        server = _server()
        with patch.object(server, "get_storage", return_value=storage):
            assert "error" in await server._gc({"action": "delete"})
            assert "error" in await server._gc({"classes": ["not-a-class"]})
            assert "error" in await server._gc({"cap": "many"})
            assert "error" in await server._gc({"classes": "tombstoned-nope"})

    async def test_storage_failure_is_reported_not_leaked(self) -> None:
        server = _server()
        broken = MagicMock()
        broken.brain_id = ""
        broken.get_fibers = AsyncMock(side_effect=RuntimeError("secret db path"))
        with patch.object(server, "get_storage", return_value=broken):
            response = await server._gc({})
        assert response == {"error": "GC failed; see server logs"}
        assert "secret" not in str(response)
