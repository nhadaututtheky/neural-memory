"""Tests for lazy rehydration wiring in the recall handler (P4-T5)."""

from __future__ import annotations

from contextlib import ExitStack
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from neural_memory.core.brain import BrainConfig
from neural_memory.engine.retrieval_types import DepthLevel, RetrievalResult, Subgraph
from neural_memory.mcp.recall_handler import _rehydration_pieces


def _fiber(*, compression_tier: int = 2) -> Any:
    return SimpleNamespace(
        id="fiber-1",
        compression_tier=compression_tier,
        neuron_ids=["n1"],
        anchor_neuron_id="n1",
        metadata={},
    )


def _storage(
    fiber: Any,
    backup: dict[str, Any] | None,
    snapshot: dict[str, Any] | None = None,
) -> Any:
    storage = AsyncMock()
    storage.get_fiber = AsyncMock(return_value=fiber)
    storage.get_compression_backup = AsyncMock(return_value=backup)
    storage.get_neuron_snapshot = AsyncMock(return_value=snapshot)
    return storage


def _result(
    *,
    confidence: float = 0.3,
    depth: DepthLevel = DepthLevel.DEEP,
    fiber_ids: list[str] | None = None,
    context: str = "- compressed summary",
) -> RetrievalResult:
    return RetrievalResult(
        answer=None,
        confidence=confidence,
        depth_used=depth,
        neurons_activated=3,
        fibers_matched=["fiber-1"] if fiber_ids is None else fiber_ids,
        subgraph=Subgraph(neuron_ids=[], synapse_ids=[], anchor_ids=[]),
        context=context,
        latency_ms=1.0,
        tokens_used=10,
        metadata={
            "query_intent": "recall",
            "recall_sufficient": True,
            "recall_anchor_count": 1,
            "recall_intersection_count": 1,
            "recall_exact_exit": False,
        },
    )


class TestRehydrationPieces:
    async def test_reads_backup_without_mutating_storage(self) -> None:
        storage = _storage(_fiber(), {"original_content": "the original evidence"})
        pieces = await _rehydration_pieces(storage, ["fiber-1"], max_tokens=100)
        assert len(pieces) == 1
        assert pieces[0].kind == "rehydrated"
        assert "the original evidence" in pieces[0].text
        storage.save_compression_backup.assert_not_called()
        storage.update_neuron.assert_not_called()
        storage.update_fiber.assert_not_called()

    async def test_uncompressed_fiber_is_skipped(self) -> None:
        storage = _storage(_fiber(compression_tier=0), {"original_content": "x"})
        assert await _rehydration_pieces(storage, ["fiber-1"], max_tokens=100) == []
        storage.get_compression_backup.assert_not_called()

    async def test_missing_backup_and_snapshot_returns_nothing(self) -> None:
        storage = _storage(_fiber(compression_tier=4), None, None)
        assert await _rehydration_pieces(storage, ["fiber-1"], max_tokens=100) == []

    async def test_output_is_token_bounded(self) -> None:
        storage = _storage(_fiber(), {"original_content": "word " * 5_000})
        pieces = await _rehydration_pieces(storage, ["fiber-1"], max_tokens=50)
        assert sum(piece.tokens for piece in pieces) <= 50

    async def test_zero_budget_does_nothing(self) -> None:
        storage = _storage(_fiber(), {"original_content": "x"})
        assert await _rehydration_pieces(storage, ["fiber-1"], max_tokens=0) == []
        storage.get_fiber.assert_not_called()


class TestRecallHandlerWiring:
    """Exercise the real _recall choke point with a stubbed pipeline."""

    def _server(self) -> Any:
        from neural_memory.mcp.server import MCPServer
        from neural_memory.unified_config import (
            BudgetRetrievalConfig,
            EncryptionConfig,
            ToolTierConfig,
        )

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

    async def _recall_with(
        self,
        *,
        result: RetrievalResult,
        args: dict[str, Any],
        storage: Any,
    ) -> dict[str, Any]:
        server = self._server()
        patches = (
            patch.object(server, "get_storage", return_value=storage),
            patch.object(server, "_get_active_session", return_value=None),
            patch.object(server, "_check_surface_depth", return_value=(None, None)),
            patch.object(server, "_build_project_scope", return_value=(None, None)),
            patch.object(server, "_passive_capture", return_value=None),
            patch.object(server, "_fire_eternal_trigger"),
            patch.object(server, "_check_maintenance", return_value=None),
            patch.object(server, "_get_maintenance_hint", return_value=None),
            patch.object(server, "get_update_hint", return_value=None),
            patch.object(server, "_check_onboarding", return_value=None),
            patch.object(server, "_check_cross_language_hint", return_value=None),
            patch.object(server, "_surface_pending_alerts", return_value={}),
            patch.object(server, "_record_tool_action"),
        )
        with ExitStack() as stack:
            for ctx in patches:
                stack.enter_context(ctx)
            pipeline_cls = stack.enter_context(
                patch("neural_memory.engine.retrieval.ReflexPipeline")
            )
            pipeline = AsyncMock()
            pipeline.query = AsyncMock(return_value=result)
            pipeline_cls.return_value = pipeline
            return await server._recall(args)

    def _storage(self, backup: dict[str, Any] | None = None) -> Any:
        if backup is None:
            backup = {"original_content": "recovered original evidence"}
        storage = _storage(_fiber(), backup)
        storage.brain_id = "brain-1"
        storage.get_brain = AsyncMock(return_value=MagicMock(id="brain-1", config=BrainConfig()))
        return storage

    @pytest.mark.asyncio
    async def test_deep_low_confidence_recall_rehydrates_into_context(self) -> None:
        response = await self._recall_with(
            result=_result(confidence=0.3),
            args={"query": "why did it break", "depth": 3},
            storage=self._storage(),
        )
        assert "recovered original evidence" in response["answer"]
        assert response["recall_mode"] == "deep"

    @pytest.mark.asyncio
    async def test_default_mode_does_not_rehydrate(self) -> None:
        response = await self._recall_with(
            result=_result(confidence=0.3, depth=DepthLevel.CONTEXT),
            args={"query": "status"},
            storage=self._storage(),
        )
        assert "recovered original evidence" not in response["answer"]
        assert response["recall_mode"] == "default"

    @pytest.mark.asyncio
    async def test_deep_high_confidence_does_not_rehydrate(self) -> None:
        response = await self._recall_with(
            result=_result(confidence=0.9),
            args={"query": "why did it break", "depth": 3},
            storage=self._storage(),
        )
        assert "recovered original evidence" not in response["answer"]
        assert response["recall_mode"] == "deep"
