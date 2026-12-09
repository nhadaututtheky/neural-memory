"""MCP-level regression: ``nmem_recall`` ``min_trust`` / ``tier`` were no-ops.

The filter ran but its result was dropped (``result._replace`` does not exist on
the ``RetrievalResult`` dataclass) and the answer text was never rebuilt.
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
    # A project-level ``.neuralmemory/surface.nm`` found from the cwd would
    # short-circuit recall with a stale knowledge surface; run from a clean dir.
    monkeypatch.chdir(tmp_path)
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


# ── Fixtures ──────────────────────────────────────────────────────

_TRUSTED = "Zebrafish tank alpha runs pgbouncer on port 6432"
_UNTRUSTED = "Zebrafish tank beta reportedly uses pgcat on port 7777"
_UNSCORED = "Zebrafish tank gamma needs max_client_conn raised before close"


async def _seed(mcp: MCPServer) -> None:
    for content, extra in (
        (_TRUSTED, {"trust_score": 0.95, "tier": "hot"}),
        (_UNTRUSTED, {"trust_score": 0.1, "tier": "cold"}),
        (_UNSCORED, {}),
    ):
        res = await _call(mcp, "nmem_remember", {"content": content, "project": "*", **extra})
        assert res.get("success") is True, res


# Recall surfaces the best-matching memory, so each test targets one memory
# precisely and asserts whether the filter keeps or removes it. The memories
# are written by ``nmem_remember``, which attaches the typed-memory row (trust,
# tier) to the primary fiber while recall often matches its session-column twin.
_Q_TRUSTED = {"query": "Zebrafish tank alpha pgbouncer", "project": "*", "layer": "project"}
_Q_UNTRUSTED = {"query": "Zebrafish tank beta pgcat", "project": "*", "layer": "project"}
_Q_UNSCORED = {"query": "Zebrafish tank gamma max_client_conn", "project": "*", "layer": "project"}


async def test_unfiltered_recall_finds_each_memory(mcp: MCPServer) -> None:
    await _seed(mcp)
    assert "pgbouncer" in (await _call(mcp, "nmem_recall", _Q_TRUSTED))["answer"]
    assert "pgcat" in (await _call(mcp, "nmem_recall", _Q_UNTRUSTED))["answer"]
    assert "max_client_conn" in (await _call(mcp, "nmem_recall", _Q_UNSCORED))["answer"]


async def test_min_trust_removes_low_trust_memory(mcp: MCPServer) -> None:
    await _seed(mcp)
    res = await _call(mcp, "nmem_recall", {**_Q_UNTRUSTED, "min_trust": 0.5})

    # Other, trusted memories sharing the "Zebrafish tank" words may still match;
    # the low-trust one must be gone from both the ids and the rendered answer.
    assert "pgcat" not in res["answer"]
    assert (
        len(res["fibers_matched"])
        <= len((await _call(mcp, "nmem_recall", _Q_UNTRUSTED))["fibers_matched"]) - 1
    )


async def test_min_trust_keeps_high_trust_and_unscored(mcp: MCPServer) -> None:
    await _seed(mcp)
    trusted = await _call(mcp, "nmem_recall", {**_Q_TRUSTED, "min_trust": 0.5})
    assert "pgbouncer" in trusted["answer"]
    assert trusted["fibers_matched"]

    unscored = await _call(mcp, "nmem_recall", {**_Q_UNSCORED, "min_trust": 0.5})
    assert "max_client_conn" in unscored["answer"]  # NULL trust is always included


async def test_tier_filter_keeps_matching_tier_only(mcp: MCPServer) -> None:
    await _seed(mcp)
    hot_hit = await _call(mcp, "nmem_recall", {**_Q_TRUSTED, "tier": "hot"})
    assert "pgbouncer" in hot_hit["answer"]

    cold_vs_hot = await _call(mcp, "nmem_recall", {**_Q_UNTRUSTED, "tier": "hot"})
    assert "pgcat" not in cold_vs_hot["answer"]

    cold_hit = await _call(mcp, "nmem_recall", {**_Q_UNTRUSTED, "tier": "cold"})
    assert "pgcat" in cold_hit["answer"]


async def test_tier_warm_includes_default_tier_memories(mcp: MCPServer) -> None:
    await _seed(mcp)
    warm = await _call(mcp, "nmem_recall", {**_Q_UNSCORED, "tier": "warm"})
    assert "max_client_conn" in warm["answer"]

    not_hot = await _call(mcp, "nmem_recall", {**_Q_UNSCORED, "tier": "hot"})
    assert "max_client_conn" not in not_hot["answer"]


async def test_invalid_tier_is_rejected(mcp: MCPServer) -> None:
    await _seed(mcp)
    res = await _call(mcp, "nmem_recall", {**_Q_TRUSTED, "tier": "lukewarm"})
    assert "error" in res
