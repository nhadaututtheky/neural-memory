"""Auto-capture must never re-encode the server's own output.

Regression tests for the self-pollution loop: recall/context/recap/explain
results were fed back into passive capture and stored as junk memories such
as ``Error: [src=mcp_tool · 2026-11-21 · conf=0``.
"""

from __future__ import annotations

import json
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from neural_memory.mcp.auto_capture import analyze_text_for_memories
from neural_memory.mcp.server import MCPServer
from neural_memory.safety.capture_hygiene import (
    clean_capture_input,
    strip_provenance_markers,
)
from neural_memory.unified_config import ResponseConfig, ToolTierConfig

# What nmem_recall returned in the original report (JSON-serialized, as
# server.handle_message hands it to _post_tool_capture).
_RECALL_RESULT = {
    "answer": (
        "## Relevant Memories\n\n"
        "- Fixed auth bug: JWT tokens expired early because server clock drift, "
        "solution was NTP sync on api-2\n\n"
        "## Related Information\n\n"
        "- [concept] fixed auth  [src=mcp_tool \u00b7 2026-11-21 \u00b7 conf=0.50]\n"
        "- [concept] auth bug  [src=mcp_tool \u00b7 2026-11-21 \u00b7 conf=0.50]"
    ),
    "confidence": 1.0,
    "neurons_activated": 3,
    "fibers_matched": ["309e7eeb-028e-40df-992b-a0ab5c1d6bd7"],
}


class TestProvenanceMarkers:
    def test_inline_tag_stripped(self) -> None:
        text = "We decided to use Redis because it is fast  [src=mcp_tool · 2026-11-21 · conf=0.50]"
        assert strip_provenance_markers(text) == "We decided to use Redis because it is fast"

    def test_json_escaped_and_truncated_tag_stripped(self) -> None:
        text = "Error: jwt  [src=mcp_tool \\u00b7 2026-11-21 \\u00b7 conf=0"
        assert strip_provenance_markers(text) == "Error: jwt"

    def test_plain_brackets_untouched(self) -> None:
        text = "See [docs] and arr[src] for details"
        assert strip_provenance_markers(text) == text


class TestHygieneSelfEcho:
    def test_json_envelope_rejected(self) -> None:
        d = clean_capture_input(json.dumps(_RECALL_RESULT), source="tool")
        assert d.accepted is False
        assert d.reason == "json_envelope"

    def test_non_json_brace_text_not_rejected_as_envelope(self) -> None:
        d = clean_capture_input("{draft} We decided to use Postgres because we need joins")
        assert d.reason != "json_envelope"

    def test_global_prefixed_rendered_block_stripped(self) -> None:
        raw = (
            "[global] ## Relevant Memories\n"
            "- [preference] pnpm over npm  [src=mcp_tool · 2026-11-21 · conf=0.50]\n"
            "We decided to switch CI to uv because installs are faster"
        )
        d = clean_capture_input(raw)
        assert d.accepted is True
        assert d.content == "We decided to switch CI to uv because installs are faster"


class TestAnalyzeIgnoresProvenance:
    def test_detected_content_has_no_provenance_tag(self) -> None:
        text = (
            "We decided to use PostgreSQL instead of MongoDB because we need "
            "transactions  [src=mcp_tool \u00b7 2026-11-21 \u00b7 conf=0.50]"
        )
        detected = analyze_text_for_memories(text)
        assert detected
        assert all("[src=" not in item["content"] for item in detected)
        assert all("conf=" not in item["content"] for item in detected)


class TestPostToolCaptureIgnoresResult:
    @pytest.fixture
    def server(self) -> MCPServer:
        with patch("neural_memory.mcp.server.get_config") as mock_get_config:
            cfg = MagicMock(
                current_brain="test-brain",
                get_brain_db_path=MagicMock(return_value="/tmp/test-brain.db"),
                tool_tier=ToolTierConfig(tier="full"),
                response=ResponseConfig(),
            )
            cfg.auto.min_confidence = 0.5
            mock_get_config.return_value = cfg
            return MCPServer()

    @pytest.mark.parametrize("tool", ["nmem_recall", "nmem_context", "nmem_recap", "nmem_explain"])
    async def test_result_text_never_analyzed(self, server: MCPServer, tool: str) -> None:
        analyzed: list[str] = []

        def _spy(text: str) -> list[dict[str, Any]]:
            analyzed.append(text)
            return []

        with (
            patch.object(server, "_run_detection", side_effect=_spy),
            patch.object(server, "_save_detected_memories", new_callable=AsyncMock) as save,
        ):
            await server._post_tool_capture(tool, {"query": "auth bug"}, json.dumps(_RECALL_RESULT))

        assert analyzed == []
        save.assert_not_called()

    async def test_long_query_still_analyzed(self, server: MCPServer) -> None:
        query = "We decided to use PostgreSQL for billing because we need transactions"
        analyzed: list[str] = []

        def _spy(text: str) -> list[dict[str, Any]]:
            analyzed.append(text)
            return []

        with patch.object(server, "_run_detection", side_effect=_spy):
            await server._post_tool_capture(
                "nmem_recall", {"query": query}, json.dumps(_RECALL_RESULT)
            )

        assert analyzed == [query]
        assert all("[src=" not in t for t in analyzed)

    async def test_passive_capture_rejects_pasted_recall_output(self, server: MCPServer) -> None:
        with (
            patch.object(server, "_run_detection", return_value=[]) as detect,
            patch.object(server, "_save_detected_memories", new_callable=AsyncMock) as save,
        ):
            await server._passive_capture(json.dumps(_RECALL_RESULT))

        detect.assert_not_called()
        save.assert_not_called()
