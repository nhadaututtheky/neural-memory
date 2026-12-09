"""The OpenClaw plugin (TypeScript) hard-codes a few tools; keep them real.

The plugin cannot import the Python schemas, so this test reads its source and
checks every tool it registers or calls still exists in the MCP server, and that
the manifest/package versions agree (``release.yml`` publishes package.json as is).
"""

from __future__ import annotations

import json
import re
from pathlib import Path

from neural_memory.mcp.tool_schemas import get_tool_schemas_for_tier

PLUGIN = Path(__file__).resolve().parents[2] / "integrations" / "neuralmemory"


def _server_tools() -> dict[str, dict[str, object]]:
    return {t["name"]: t for t in get_tool_schemas_for_tier("full")}


def test_every_nmem_tool_the_plugin_names_exists_on_the_server() -> None:
    server = _server_tools()
    seen: set[str] = set()
    for ts in (PLUGIN / "src").glob("*.ts"):
        seen |= set(re.findall(r'["`\']((?:nmem)_[a-z_]+)["`\']', ts.read_text(encoding="utf-8")))
    assert {"nmem_remember", "nmem_recall", "nmem_auto", "nmem_consolidate"} <= seen
    assert seen - set(server) == set(), f"plugin references unknown tools: {seen - set(server)}"


def test_fallback_tool_params_are_declared_by_the_server() -> None:
    """Every property of a hard-coded fallback schema is a real server parameter."""
    server = _server_tools()
    tools_ts = (PLUGIN / "src" / "tools.ts").read_text(encoding="utf-8").replace("\r\n", "\n")
    body = tools_ts[tools_ts.index("export function createFallbackTools") :]
    body = body[: body.index("export function createCompatibilityTools")]

    blocks = re.split(r'\n    \{\n      name: "', body)[1:]
    assert len(blocks) >= 8
    for block in blocks:
        name = block.split('"', 1)[0]
        props_src = block.split("properties: {", 1)[1]
        # top-level property keys are indented exactly 10 spaces
        declared = set(re.findall(r"^ {10}(\w+):", props_src.split("required:")[0], re.M))
        schema = server[name]["inputSchema"]
        real = set(schema["properties"])  # type: ignore[index]
        assert declared <= real, f"{name}: plugin declares unknown params {declared - real}"


def test_plugin_versions_agree() -> None:
    pkg = json.loads((PLUGIN / "package.json").read_text(encoding="utf-8"))["version"]
    manifest = json.loads((PLUGIN / "openclaw.plugin.json").read_text(encoding="utf-8"))["version"]
    index_ts = (PLUGIN / "src" / "index.ts").read_text(encoding="utf-8")
    m = re.search(r'^\s*version: "([^"]+)",', index_ts, re.M)
    assert m is not None
    assert pkg == manifest == m.group(1)
