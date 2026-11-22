"""MCP-level regression: secrets stored before a detection pattern existed
(or via a path that skipped encode-time redaction) came back verbatim from
nmem_recall / nmem_context.

Drives the real JSON-RPC ``handle_message`` path against real SQLite brains
in a temp NEURALMEMORY_DIR.
"""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pytest_asyncio

import neural_memory.unified_config as uc
from neural_memory.engine.encoder import MemoryEncoder
from neural_memory.mcp.server import MCPServer, create_mcp_server, handle_message
from neural_memory.utils.timeutils import utcnow

if TYPE_CHECKING:
    import pytest

_FAKE_KEY = "sk-test-not-real-1234"
_LEGACY_SECRET_MEMORY = f"API key for staging is {_FAKE_KEY} (do not commit)."


@pytest_asyncio.fixture
async def mcp(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> AsyncIterator[MCPServer]:
    monkeypatch.setenv("NEURALMEMORY_DIR", str(tmp_path))
    monkeypatch.delenv("NMEM_PROJECT", raising=False)
    saved_cache = uc._storage_cache.copy()
    uc._storage_cache.clear()
    monkeypatch.setattr(uc, "_config", None)
    server = create_mcp_server()

    # Post-tool passive capture re-encodes recall output as new, project-less
    # memories (fixed separately in #229). Disable it so these tests only
    # measure the read path.
    async def _no_capture(*_args: Any, **_kwargs: Any) -> None:
        return None

    monkeypatch.setattr(server, "_post_tool_capture", _no_capture)
    await handle_message(
        server,
        {
            "jsonrpc": "2.0",
            "id": 0,
            "method": "initialize",
            "params": {"protocolVersion": "2024-11-05", "clientInfo": {"name": "pytest"}},
        },
    )
    try:
        yield server
    finally:
        for storage in uc._storage_cache.values():
            await storage.close()
        uc._storage_cache.clear()
        uc._storage_cache.update(saved_cache)


async def _call_raw(server: MCPServer, name: str, arguments: dict[str, Any]) -> str:
    response = await handle_message(
        server,
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {"name": name, "arguments": arguments},
        },
    )
    assert "result" in response, response
    text: str = response["result"]["content"][0]["text"]
    return text


async def _call(server: MCPServer, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
    result: dict[str, Any] = json.loads(await _call_raw(server, name, arguments))
    return result


async def _store_legacy_raw(server: MCPServer, content: str) -> None:
    """Store content the way pre-fix versions did: no redaction at all."""
    storage = await server.get_storage()
    brain = await storage.get_brain(storage.brain_id)
    assert brain is not None
    encoder = MemoryEncoder(storage, brain.config)
    await encoder.encode(content=content, timestamp=utcnow())


# ── Secret masking ────────────────────────────────────────────────


async def test_legacy_secret_is_masked_in_recall_and_context(mcp: MCPServer) -> None:
    await _store_legacy_raw(mcp, _LEGACY_SECRET_MEMORY)

    recall_text = await _call_raw(mcp, "nmem_recall", {"query": "API key for staging"})
    context_text = await _call_raw(mcp, "nmem_context", {})

    assert _FAKE_KEY not in recall_text
    assert _FAKE_KEY not in context_text
    assert "[REDACTED]" in recall_text
    assert "API key for staging" in recall_text  # the memory itself still recalls


async def test_redact_output_can_be_disabled(mcp: MCPServer) -> None:
    await _store_legacy_raw(mcp, _LEGACY_SECRET_MEMORY)
    mcp.config = replace(mcp.config, safety=replace(mcp.config.safety, redact_output=False))

    recall_text = await _call_raw(mcp, "nmem_recall", {"query": "API key for staging"})

    assert _FAKE_KEY in recall_text


async def test_prose_secret_is_redacted_at_encode_time(mcp: MCPServer, tmp_path: Path) -> None:
    import sqlite3

    result = await _call(mcp, "nmem_remember", {"content": _LEGACY_SECRET_MEMORY})
    assert result.get("success") is True, result
    assert result.get("auto_redacted") is True

    contents: list[str] = []
    for db in sorted((tmp_path / "brains").glob("*.db")):
        conn = sqlite3.connect(db)
        try:
            contents.extend(r[0] for r in conn.execute("SELECT content FROM neurons"))
        finally:
            conn.close()
    assert contents
    assert not any(_FAKE_KEY in c for c in contents)
