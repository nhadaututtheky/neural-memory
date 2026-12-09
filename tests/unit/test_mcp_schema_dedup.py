"""Tests for the transport-aware ``parameters`` alias on MCP tool schemas.

JSON has no references, so emitting ``parameters`` as a copy of
``inputSchema`` duplicates every schema on the wire. These tests pin the
behaviour that MCP-native (stdio) clients get the lean payload while
OpenAI-compatible HTTP bridges keep working.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

import pytest

from neural_memory.mcp.server import MCPServer, handle_message
from neural_memory.mcp.tool_schemas import get_tool_schemas_for_tier
from neural_memory.unified_config import ToolTierConfig, UnifiedConfig


def _server(tier: str = "standard", parameters_alias: str = "auto") -> MCPServer:
    with patch("neural_memory.mcp.server.get_config") as mock_get_config:
        mock_get_config.return_value = MagicMock(
            current_brain="test",
            get_brain_db_path=MagicMock(return_value="/tmp/test.db"),
            tool_tier=ToolTierConfig(tier=tier, parameters_alias=parameters_alias),
        )
        return MCPServer()


def _tools_payload(tools: list[dict[str, Any]]) -> int:
    return len(json.dumps(tools))


class TestSchemaAlias:
    """Schema helper behaviour."""

    def test_alias_on_by_default(self) -> None:
        tools = get_tool_schemas_for_tier("standard")
        assert all("parameters" in t for t in tools)

    def test_alias_off_drops_parameters(self) -> None:
        tools = get_tool_schemas_for_tier("standard", parameters_alias=False)
        assert tools
        assert all("parameters" not in t for t in tools)

    def test_alias_off_preserves_input_schema(self) -> None:
        lean = get_tool_schemas_for_tier("standard", parameters_alias=False)
        full = get_tool_schemas_for_tier("standard")
        for lean_tool, full_tool in zip(lean, full, strict=True):
            assert lean_tool["inputSchema"] == full_tool["inputSchema"]
            assert lean_tool["name"] == full_tool["name"]

    def test_injected_params_survive_without_alias(self) -> None:
        tools = get_tool_schemas_for_tier("minimal", parameters_alias=False)
        for tool in tools:
            props = tool["inputSchema"]["properties"]
            assert "compact" in props
            assert "token_budget" in props

    def test_alias_off_saves_over_40_percent(self) -> None:
        full = get_tool_schemas_for_tier("standard")
        lean = get_tool_schemas_for_tier("standard", parameters_alias=False)
        assert _tools_payload(lean) < _tools_payload(full) * 0.6

    def test_inputs_not_mutated(self) -> None:
        """Building a lean payload must not strip the cached schema."""
        get_tool_schemas_for_tier("full", parameters_alias=False)
        again = get_tool_schemas_for_tier("full")
        assert all("parameters" in t for t in again)


class TestServerTransportResolution:
    """Transport + config decide whether the alias is emitted."""

    def test_stdio_is_lean_by_default(self) -> None:
        server = _server()
        with patch("neural_memory.plugins.get_plugin_tools", return_value=[]):
            tools = server.get_tools(transport="stdio")
        assert all("parameters" not in t for t in tools)

    def test_http_keeps_alias_by_default(self) -> None:
        server = _server()
        with patch("neural_memory.plugins.get_plugin_tools", return_value=[]):
            tools = server.get_tools(transport="http")
        assert all("parameters" in t for t in tools)

    def test_default_transport_is_stdio(self) -> None:
        server = _server()
        with patch("neural_memory.plugins.get_plugin_tools", return_value=[]):
            tools = server.get_tools()
        assert all("parameters" not in t for t in tools)

    def test_always_mode_overrides_stdio(self) -> None:
        server = _server(parameters_alias="always")
        with patch("neural_memory.plugins.get_plugin_tools", return_value=[]):
            tools = server.get_tools(transport="stdio")
        assert all("parameters" in t for t in tools)

    def test_never_mode_overrides_http(self) -> None:
        server = _server(parameters_alias="never")
        with patch("neural_memory.plugins.get_plugin_tools", return_value=[]):
            tools = server.get_tools(transport="http")
        assert all("parameters" not in t for t in tools)

    def test_legacy_mock_config_falls_back_to_auto(self) -> None:
        """Mocked configs without a real parameters_alias must not crash."""
        with patch("neural_memory.mcp.server.get_config") as mock_get_config:
            mock_get_config.return_value = MagicMock(
                current_brain="test",
                get_brain_db_path=MagicMock(return_value="/tmp/test.db"),
                tool_tier=MagicMock(tier="minimal"),
            )
            server = MCPServer()
        with patch("neural_memory.plugins.get_plugin_tools", return_value=[]):
            tools = server.get_tools(transport="stdio")
        assert len(tools) == 4
        assert all("parameters" not in t for t in tools)


class TestHandleMessageTransport:
    """tools/list over each transport."""

    @pytest.mark.asyncio
    async def test_stdio_tools_list_is_lean(self) -> None:
        server = _server()
        with patch("neural_memory.plugins.get_plugin_tools", return_value=[]):
            response = await handle_message(
                server, {"jsonrpc": "2.0", "id": 1, "method": "tools/list"}
            )
        tools = response["result"]["tools"]
        assert tools
        assert all("parameters" not in t for t in tools)

    @pytest.mark.asyncio
    async def test_http_tools_list_keeps_alias(self) -> None:
        server = _server()
        with patch("neural_memory.plugins.get_plugin_tools", return_value=[]):
            response = await handle_message(
                server,
                {"jsonrpc": "2.0", "id": 1, "method": "tools/list"},
                transport="http",
            )
        tools = response["result"]["tools"]
        assert tools
        assert all("parameters" in t for t in tools)


class TestToolTierConfigAlias:
    """Config parsing for the new key."""

    def test_default_is_auto(self) -> None:
        assert ToolTierConfig().parameters_alias == "auto"

    @pytest.mark.parametrize("mode", ["auto", "always", "never"])
    def test_valid_modes(self, mode: str) -> None:
        cfg = ToolTierConfig.from_dict({"tier": "standard", "parameters_alias": mode})
        assert cfg.parameters_alias == mode

    def test_case_and_whitespace_insensitive(self) -> None:
        cfg = ToolTierConfig.from_dict({"tier": "standard", "parameters_alias": "  ALWAYS  "})
        assert cfg.parameters_alias == "always"

    def test_invalid_falls_back_to_auto(self) -> None:
        cfg = ToolTierConfig.from_dict({"tier": "standard", "parameters_alias": "sometimes"})
        assert cfg.parameters_alias == "auto"

    def test_missing_key_is_auto(self) -> None:
        cfg = ToolTierConfig.from_dict({"tier": "standard"})
        assert cfg.parameters_alias == "auto"

    def test_legacy_missing_section_keeps_full_and_auto(self) -> None:
        cfg = ToolTierConfig.from_dict({})
        assert cfg.tier == "full"
        assert cfg.parameters_alias == "auto"

    def test_to_dict(self) -> None:
        cfg = ToolTierConfig(tier="standard", parameters_alias="never")
        assert cfg.to_dict() == {"tier": "standard", "parameters_alias": "never"}

    def test_save_load_roundtrip(self, tmp_path: Path) -> None:
        config = UnifiedConfig(
            data_dir=tmp_path,
            current_brain="default",
            tool_tier=ToolTierConfig(tier="standard", parameters_alias="always"),
        )
        config.save()

        loaded = UnifiedConfig.load(tmp_path / "config.toml")
        assert loaded.tool_tier.tier == "standard"
        assert loaded.tool_tier.parameters_alias == "always"
