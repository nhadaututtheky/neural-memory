"""Regression tests: long-lived handlers must not clobber config.toml.

A stale in-memory UnifiedConfig (loaded at MCP/dashboard startup) saved
wholesale used to revert later external changes — e.g. a storage backend
switch or license activation done by another process — back to sqlite/free.
Write paths now reload from disk first via ``reload_config_from_disk``.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

from neural_memory.mcp.auto_handler import AutoHandler
from neural_memory.unified_config import (
    LicenseConfig,
    UnifiedConfig,
    reload_config_from_disk,
)


def _externally_switched_config(data_dir: Path) -> UnifiedConfig:
    """Simulate another process switching backend + activating Pro on disk."""
    on_disk = UnifiedConfig.load(data_dir / "config.toml")
    switched = replace(
        on_disk,
        storage_backend="infinitydb",
        license=LicenseConfig(tier="pro"),
    )
    switched.save()
    return switched


def test_auto_toggle_preserves_external_changes(tmp_path: Path) -> None:
    stale = UnifiedConfig(data_dir=tmp_path, current_brain="test-brain")
    stale.save()  # sqlite / free on disk initially
    _externally_switched_config(tmp_path)  # another process: infinitydb / pro

    handler = object.__new__(AutoHandler)
    handler.config = stale  # handler singleton loaded before the switch
    result = handler._auto_toggle(enabled=True)

    assert result["enabled"] is True
    final = UnifiedConfig.load(tmp_path / "config.toml")
    assert final.storage_backend == "infinitydb"
    assert final.license.tier == "pro"
    assert final.auto.enabled is True


def test_reload_config_from_disk_falls_back_on_corrupt_file(tmp_path: Path) -> None:
    config = UnifiedConfig(data_dir=tmp_path, current_brain="test-brain")
    (tmp_path / "config.toml").write_text("not valid toml [[[", encoding="utf-8")

    result = reload_config_from_disk(config)

    assert result is config
