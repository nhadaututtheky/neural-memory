"""MCP-level regression: recalls must not create memories, and the README
outage example must recall the stored cause.

Drives the real JSON-RPC ``handle_message`` path (which runs post-tool
passive capture) against real SQLite brains in a temp NEURALMEMORY_DIR.
"""

from __future__ import annotations

import json
import sqlite3
from collections.abc import AsyncIterator
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pytest_asyncio

import neural_memory.unified_config as uc
from neural_memory.mcp.server import MCPServer, create_mcp_server, handle_message

if TYPE_CHECKING:
    import pytest

_MEMORIES = [
    "We decided to use PostgreSQL instead of MongoDB for the billing service "
    "because we need transactions",
    "Fixed auth bug: JWT tokens expired early because server clock drift, "
    "solution was NTP sync on api-2",
    "User prefers pnpm over npm for all JavaScript projects",
    "Deploy pipeline uses GitHub Actions and pushes Docker images to GHCR",
    "The outage on Tuesday was caused by JWT expiry after Alice's review "
    "changed token TTL to 5 minutes",
    "Chúng ta dùng Redis làm cache cho API thanh toán",
    "Rate limiter config lives in config/ratelimit.yaml, default 100 req/min",
]

_QUERIES = [
    "why did the outage happen",
    "which database for billing",
    "package manager preference",
    "authentication problems",
    "cache thanh toán",
    "login token issue",
]

# Fragments only the server's own rendered output contains.
_SELF_ECHO_MARKERS = (
    "[src=",
    "conf=0",
    "\\u00b7",
    "## related information",
    "## relevant memories",
)


@pytest_asyncio.fixture
async def mcp(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> AsyncIterator[MCPServer]:
    monkeypatch.setenv("NEURALMEMORY_DIR", str(tmp_path))
    saved_cache = uc._storage_cache.copy()
    uc._storage_cache.clear()
    monkeypatch.setattr(uc, "_config", None)
    server = create_mcp_server()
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


async def _call(server: MCPServer, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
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
    result: dict[str, Any] = json.loads(response["result"]["content"][0]["text"])
    return result


def _snapshot(data_dir: Path) -> tuple[set[str], list[str]]:
    """Return (fiber ids, neuron contents) across every brain db."""
    fiber_ids: set[str] = set()
    contents: list[str] = []
    for db in sorted((data_dir / "brains").glob("*.db")):
        conn = sqlite3.connect(db)
        try:
            fiber_ids.update(r[0] for r in conn.execute("SELECT id FROM fibers"))
            contents.extend(r[0] for r in conn.execute("SELECT content FROM neurons"))
        finally:
            conn.close()
    return fiber_ids, contents


async def test_recalls_create_no_fibers_and_no_junk(mcp: MCPServer, tmp_path: Path) -> None:
    for content in _MEMORIES:
        await _call(mcp, "nmem_remember", {"content": content})
    fibers_after_remember, _ = _snapshot(tmp_path)
    assert fibers_after_remember

    for query in _QUERIES:
        await _call(mcp, "nmem_recall", {"query": query})
    await _call(mcp, "nmem_context", {})
    await _call(mcp, "nmem_recap", {})

    fibers_after_recall, contents = _snapshot(tmp_path)
    assert fibers_after_recall == fibers_after_remember
    junk = [c for c in contents if any(m in c.lower() for m in _SELF_ECHO_MARKERS)]
    assert junk == []


async def test_readme_outage_example_recalls_cause(mcp: MCPServer) -> None:
    for content in _MEMORIES:
        await _call(mcp, "nmem_remember", {"content": content})

    result = await _call(mcp, "nmem_recall", {"query": "why did the outage happen"})

    answer = result.get("answer") or ""
    assert "JWT expiry" in answer
    assert "TTL" in answer
    assert result.get("fibers_matched")
