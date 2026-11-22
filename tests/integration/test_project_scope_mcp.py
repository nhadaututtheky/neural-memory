"""MCP-level regression: recall/context ignored project association, so
memories from another project surfaced in the current one.

Drives the real JSON-RPC ``handle_message`` path against real SQLite brains
in a temp NEURALMEMORY_DIR.
"""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pytest_asyncio

import neural_memory.unified_config as uc
from neural_memory.mcp.server import MCPServer, create_mcp_server, handle_message

if TYPE_CHECKING:
    import pytest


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


# ── Project scoping ───────────────────────────────────────────────

_SHOP = "Error: Stripe webhook signature verification failed in staging because the raw body was parsed as JSON"
_INFRA = "Error: Stripe webhook relay on vps-02 failed because the Caddy proxy dropped the signature header"
_UNSCOPED = "Stripe webhook secrets rotate every 90 days per the security checklist"


async def _seed_projects(mcp: MCPServer) -> None:
    for content, project in ((_SHOP, "shop-app"), (_INFRA, "infra")):
        res = await _call(mcp, "nmem_remember", {"content": content, "project": project})
        assert res.get("success") is True, res
    res = await _call(mcp, "nmem_remember", {"content": _UNSCOPED, "project": "*"})
    assert res.get("success") is True, res


async def test_recall_hides_other_projects(mcp: MCPServer) -> None:
    await _seed_projects(mcp)

    unscoped = await _call(mcp, "nmem_recall", {"query": "Stripe webhook failed", "project": "*"})
    assert "vps-02" in unscoped["answer"]  # repro: without scoping the infra memory leaks in
    assert "project_scope" not in unscoped

    scoped = await _call(
        mcp, "nmem_recall", {"query": "Stripe webhook failed", "project": "shop-app"}
    )
    assert "raw body" in scoped["answer"]
    assert "vps-02" not in scoped["answer"]
    assert "Caddy" not in scoped["answer"]
    assert scoped["project_scope"]["project"] == "shop-app"
    assert scoped["project_scope"]["hidden_other_projects"] >= 1


async def test_memories_without_project_stay_visible(mcp: MCPServer) -> None:
    await _seed_projects(mcp)

    scoped = await _call(
        mcp, "nmem_recall", {"query": "Stripe webhook secrets rotate", "project": "infra"}
    )

    assert "rotate every 90 days" in scoped["answer"]


async def test_current_project_from_env(mcp: MCPServer, monkeypatch: pytest.MonkeyPatch) -> None:
    await _seed_projects(mcp)
    monkeypatch.setenv("NMEM_PROJECT", "infra")

    scoped = await _call(mcp, "nmem_recall", {"query": "Stripe webhook failed"})

    assert "vps-02" in scoped["answer"]
    assert "raw body" not in scoped["answer"]
    assert scoped["project_scope"]["source"] == "env"


async def test_context_is_project_scoped(mcp: MCPServer) -> None:
    await _seed_projects(mcp)

    ctx = await _call(mcp, "nmem_context", {"project": "shop-app"})

    assert "raw body" in ctx["context"]
    assert "vps-02" not in ctx["context"]
    assert ctx["project_scope"]["project"] == "shop-app"

    everything = await _call(mcp, "nmem_context", {"project": "*"})
    assert "vps-02" in everything["context"]


async def test_unknown_explicit_project_is_an_error(mcp: MCPServer) -> None:
    await _seed_projects(mcp)

    res = await _call(mcp, "nmem_recall", {"query": "Stripe webhook", "project": "nope"})

    assert "not found" in res.get("error", "")
