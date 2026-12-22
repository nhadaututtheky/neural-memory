"""Tests for the opt-in event-driven micro-GC wiring (Phase 6)."""

from __future__ import annotations

from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

from neural_memory.engine.scheduler import TriggerType
from neural_memory.engine.scheduler_factory import TASK_DEFINITIONS, build_scheduler
from neural_memory.unified_config import MaintenanceConfig


def _server() -> Any:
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


def test_micro_gc_is_an_opt_in_op_counter_task() -> None:
    definition = TASK_DEFINITIONS["micro_gc"]
    assert definition["trigger_type"] is TriggerType.OP_COUNTER
    assert definition["config_key"] == "micro_gc_op_threshold"
    assert definition["config_enabled_key"] == "micro_gc_enabled"


async def test_scheduler_registers_micro_gc_disabled_by_default() -> None:
    async def _noop() -> None:
        return None

    scheduler = build_scheduler(tasks={"micro_gc": _noop}, config=MaintenanceConfig())
    assert "micro_gc" in scheduler.task_names
    info = {task["name"]: task for task in scheduler.get_task_info()}
    assert info["micro_gc"]["enabled"] is False
    assert info["micro_gc"]["op_threshold"] == 100


async def test_scheduler_registers_micro_gc_when_enabled() -> None:
    async def _noop() -> None:
        return None

    config = MaintenanceConfig(micro_gc_enabled=True, micro_gc_op_threshold=7)
    scheduler = build_scheduler(tasks={"micro_gc": _noop}, config=config)
    info = {task["name"]: task for task in scheduler.get_task_info()}
    assert info["micro_gc"]["enabled"] is True
    assert info["micro_gc"]["op_threshold"] == 7


def test_maintenance_config_round_trip() -> None:
    config = MaintenanceConfig(
        micro_gc_enabled=True,
        micro_gc_op_threshold=42,
        micro_gc_apply_cap=3,
    )
    restored = MaintenanceConfig.from_dict(config.to_dict())
    assert restored.micro_gc_enabled is True
    assert restored.micro_gc_op_threshold == 42
    assert restored.micro_gc_apply_cap == 3


class TestMicroGCTask:
    async def test_disabled_does_nothing(self) -> None:
        server = _server()
        with patch("neural_memory.utils.consolidation_lock.acquire_consolidation_lock") as acquire:
            await server._run_micro_gc(MaintenanceConfig(micro_gc_enabled=False))
        acquire.assert_not_called()

    async def test_lock_not_acquired_is_not_released(self) -> None:
        server = _server()
        storage = MagicMock()
        storage.brain_id = "brain-1"
        with (
            patch.object(server, "get_storage", return_value=storage),
            patch(
                "neural_memory.utils.consolidation_lock.acquire_consolidation_lock",
                return_value=False,
            ),
            patch("neural_memory.utils.consolidation_lock.release_consolidation_lock") as release,
            patch("neural_memory.engine.gc.run_gc", new_callable=AsyncMock) as run,
        ):
            await server._run_micro_gc(MaintenanceConfig(micro_gc_enabled=True))
        run.assert_not_awaited()
        release.assert_not_called()

    async def test_runs_capped_and_releases_when_acquired(self) -> None:
        server = _server()
        storage = MagicMock()
        storage.brain_id = "brain-1"
        with (
            patch.object(server, "get_storage", return_value=storage),
            patch(
                "neural_memory.utils.consolidation_lock.acquire_consolidation_lock",
                return_value=True,
            ),
            patch("neural_memory.utils.consolidation_lock.release_consolidation_lock") as release,
            patch("neural_memory.engine.gc.run_gc", new_callable=AsyncMock) as run,
        ):
            await server._run_micro_gc(
                MaintenanceConfig(micro_gc_enabled=True, micro_gc_apply_cap=7)
            )
        run.assert_awaited_once_with(storage, apply=True, cap=7)
        release.assert_called_once_with("brain-1")
