"""Agent client registry and config writers for ``nmem setup``.

One table describes every agent client NeuralMemory knows how to wire up:
where its user-level MCP config lives, which key the servers sit under, how a
stdio entry is shaped, which rules file it reads, and whether it supports
lifecycle hooks. ``nmem setup mcp|hooks|rules --client <key>`` and the
generated ``docs/guides/clients.md`` page both read from this table, so the
CLI and the docs can't drift apart.

Writers never clobber a file they can't parse: JSONC with comments, YAML they
can't place safely, or corrupt JSON all return ``"manual"`` and the CLI prints
the snippet to paste instead.
"""

from __future__ import annotations

import json
import os
import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

SERVER_NAME = "neural-memory"

# Status values returned by every writer.
ADDED = "added"
EXISTS = "exists"
NOT_FOUND = "not_found"
MANUAL = "manual"
FAILED = "failed"


# -- Paths -----------------------------------------------------------------------


def _home() -> Path:
    return Path.home()


def _appdata() -> Path:
    return Path(os.environ.get("APPDATA") or (_home() / "AppData" / "Roaming"))


def _app_support() -> Path:
    """Per-user application config dir: macOS, Windows, or XDG."""
    if sys.platform == "darwin":
        return _home() / "Library" / "Application Support"
    if sys.platform == "win32":
        return _appdata()
    return Path(os.environ.get("XDG_CONFIG_HOME") or (_home() / ".config"))


def _xdg_config() -> Path:
    return Path(os.environ.get("XDG_CONFIG_HOME") or (_home() / ".config"))


def _codex_home() -> Path:
    return Path(os.environ.get("CODEX_HOME") or (_home() / ".codex"))


# -- Entry shapes -----------------------------------------------------------------


def base_command() -> tuple[str, list[str]]:
    """The command + args that start ``nmem-mcp`` on this machine."""
    from neural_memory.cli.setup import find_nmem_command

    entry = find_nmem_command()
    command = str(entry["command"]).strip('"')  # JSON/TOML need no shell quoting
    return command, [str(a) for a in entry.get("args", [])]


def _entry_standard(cmd: str, args: list[str]) -> dict[str, Any]:
    entry: dict[str, Any] = {"command": cmd}
    if args:
        entry["args"] = args
    return entry


def _entry_vscode(cmd: str, args: list[str]) -> dict[str, Any]:
    return {"type": "stdio", "command": cmd, "args": args}


def _entry_copilot_cli(cmd: str, args: list[str]) -> dict[str, Any]:
    return {"type": "local", "command": cmd, "args": args, "tools": ["*"]}


def _entry_opencode(cmd: str, args: list[str]) -> dict[str, Any]:
    return {"type": "local", "command": [cmd, *args]}


def _entry_zed(cmd: str, args: list[str]) -> dict[str, Any]:
    return {"command": cmd, "args": args, "env": {}}


@dataclass(frozen=True)
class ClientSpec:
    """How one agent client loads MCP servers, rules, and hooks."""

    key: str
    name: str
    # "json" | "toml" | "yaml" | "special" (custom writer) | "print" (UI only)
    fmt: str
    # Candidate user-level config files; the first whose parent dir exists wins.
    paths: tuple[Callable[[], Path], ...] = ()
    # Dict keys leading to the servers map, e.g. ("mcp", "servers").
    container: tuple[str, ...] = ("mcpServers",)
    entry: Callable[[str, list[str]], dict[str, Any]] = _entry_standard
    # Shown in docs: the documented location, independent of this OS.
    config_doc: str = ""
    # Project-level config file (docs only).
    project_doc: str = ""
    # IDE rules target key in ide_rules.IDE_TARGETS, if any.
    rules: str | None = None
    # Lifecycle hooks NeuralMemory can install for this client.
    hooks: tuple[str, ...] = ()
    hooks_doc: str = ""
    # Format details NeuralMemory could not confirm against vendor docs.
    unverified: str = ""
    notes: str = ""
    # Custom snippet renderer for "print" clients.
    snippet: Callable[[str, list[str]], str] | None = None


def _grok_snippet(cmd: str, args: list[str]) -> str:
    return (
        f"Command: {cmd}\nArguments: {' '.join(args) if args else '(none)'}\n"
        "Then paste the connector instruction from "
        "https://neuralmemory.theio.vn/guides/grok-bot/"
    )


def _continue_snippet(cmd: str, args: list[str]) -> str:
    lines = [
        "# .continue/mcpServers/neural-memory.yaml",
        "name: Neural Memory",
        "version: 0.0.1",
        "schema: v1",
        "mcpServers:",
        "  - name: neural-memory",
        "    type: stdio",
        f"    command: {json.dumps(cmd)}",
    ]
    if args:
        lines.append(f"    args: {json.dumps(args)}")
    return "\n".join(lines)


def _vscode_user_mcp() -> Path:
    return _app_support() / "Code" / "User" / "mcp.json"


def _cline_settings() -> Path:
    return (
        _app_support()
        / "Code"
        / "User"
        / "globalStorage"
        / "saoudrizwan.claude-dev"
        / "settings"
        / "cline_mcp_settings.json"
    )


def _goose_config() -> Path:
    if sys.platform == "win32":
        return _appdata() / "Block" / "goose" / "config" / "config.yaml"
    return _xdg_config() / "goose" / "config.yaml"


def _zed_settings() -> Path:
    if sys.platform == "win32":
        return _appdata() / "Zed" / "settings.json"
    return _xdg_config() / "zed" / "settings.json"


def _claude_desktop() -> Path:
    if sys.platform == "linux":
        return _xdg_config() / "Claude" / "claude_desktop_config.json"
    return _app_support() / "Claude" / "claude_desktop_config.json"


CLIENTS: dict[str, ClientSpec] = {
    spec.key: spec
    for spec in (
        ClientSpec(
            key="claude",
            name="Claude Code",
            fmt="special",
            config_doc="`~/.claude.json` (via `claude mcp add --scope user`)",
            project_doc="`.mcp.json`",
            rules="claude",
            hooks=("SessionStart", "PreCompact", "Stop", "PostToolUse"),
            hooks_doc="`~/.claude/settings.json`, or the `neural-memory` plugin",
        ),
        ClientSpec(
            key="claude-desktop",
            name="Claude Desktop",
            fmt="json",
            paths=(_claude_desktop,),
            config_doc="`claude_desktop_config.json` (Settings → Developer → Edit Config)",
        ),
        ClientSpec(
            key="cursor",
            name="Cursor (IDE + CLI)",
            fmt="json",
            paths=(lambda: _home() / ".cursor" / "mcp.json",),
            config_doc="`~/.cursor/mcp.json`",
            project_doc="`.cursor/mcp.json`",
            rules="cursor",
            hooks=("sessionStart", "preCompact", "stop", "postToolUse"),
            hooks_doc="`~/.cursor/hooks.json` (Cursor also runs Claude Code hooks by default)",
            unverified="Cursor transcript format read by the stop/preCompact hooks",
        ),
        ClientSpec(
            key="codex",
            name="OpenAI Codex CLI",
            fmt="toml",
            paths=(lambda: _codex_home() / "config.toml",),
            container=("mcp_servers",),
            config_doc="`~/.codex/config.toml` → `[mcp_servers.neural-memory]`",
            project_doc="`.codex/config.toml` (trusted projects)",
            rules="codex",
            hooks=("SessionStart", "PostToolUse", "PreCompact", "Stop"),
            hooks_doc="`~/.codex/config.toml` → `[[hooks.<Event>]]` (trust once via `/hooks`)",
            unverified="Codex rollout transcript format (documented as unstable)",
        ),
        ClientSpec(
            key="gemini",
            name="Gemini CLI",
            fmt="json",
            paths=(lambda: _home() / ".gemini" / "settings.json",),
            config_doc="`~/.gemini/settings.json`",
            project_doc="`.gemini/settings.json`",
            rules="gemini",
            hooks=("SessionStart", "SessionEnd", "PreCompress", "AfterTool"),
            hooks_doc="`~/.gemini/settings.json` → `hooks`",
            unverified="Gemini CLI chat transcript format read by the session-end hook",
        ),
        ClientSpec(
            key="vscode",
            name="VS Code (GitHub Copilot agent mode)",
            fmt="json",
            paths=(_vscode_user_mcp,),
            container=("servers",),
            entry=_entry_vscode,
            config_doc="user `mcp.json` (*MCP: Open User Configuration*)",
            project_doc="`.vscode/mcp.json`",
            rules="copilot",
        ),
        ClientSpec(
            key="copilot-cli",
            name="GitHub Copilot CLI",
            fmt="json",
            paths=(lambda: _home() / ".copilot" / "mcp-config.json",),
            entry=_entry_copilot_cli,
            config_doc="`~/.copilot/mcp-config.json`",
            rules="agents",
        ),
        ClientSpec(
            key="windsurf",
            name="Devin Desktop (formerly Windsurf)",
            fmt="json",
            paths=(
                lambda: _xdg_config() / "devin" / "mcp_config.json",
                lambda: _home() / ".codeium" / "windsurf" / "mcp_config.json",
            ),
            config_doc=(
                "`~/.config/devin/mcp_config.json` (legacy Windsurf: "
                "`~/.codeium/windsurf/mcp_config.json`)"
            ),
            project_doc="`.devin/mcp_config.json`",
            rules="windsurf",
        ),
        ClientSpec(
            key="cline",
            name="Cline",
            fmt="json",
            paths=(_cline_settings,),
            config_doc="`cline_mcp_settings.json` (Cline → MCP Servers → Configure)",
            rules="cline",
            unverified="settings path inside VS Code globalStorage (not in Cline's docs)",
        ),
        ClientSpec(
            key="kiro",
            name="Kiro",
            fmt="json",
            paths=(lambda: _home() / ".kiro" / "settings" / "mcp.json",),
            config_doc="`~/.kiro/settings/mcp.json`",
            project_doc="`.kiro/settings/mcp.json`",
            rules="kiro",
        ),
        ClientSpec(
            key="opencode",
            name="OpenCode",
            fmt="json",
            paths=(
                lambda: _xdg_config() / "opencode" / "opencode.json",
                lambda: _xdg_config() / "opencode" / "opencode.jsonc",
            ),
            container=("mcp", "servers"),
            entry=_entry_opencode,
            config_doc="`~/.config/opencode/opencode.json` → `mcp.servers` (V2)",
            project_doc="`opencode.json`",
            rules="agents",
            notes="V1 configs (servers directly under `mcp`) are detected and kept in V1 shape.",
        ),
        ClientSpec(
            key="goose",
            name="Goose",
            fmt="yaml",
            paths=(_goose_config,),
            container=("extensions",),
            config_doc="`~/.config/goose/config.yaml` → `extensions`",
            rules="agents",
        ),
        ClientSpec(
            key="zed",
            name="Zed",
            fmt="json",
            paths=(_zed_settings,),
            container=("context_servers",),
            entry=_entry_zed,
            config_doc="Zed `settings.json` → `context_servers`",
            rules="agents",
            notes="settings.json with comments is left untouched; paste the snippet instead.",
        ),
        ClientSpec(
            key="antigravity",
            name="Google Antigravity",
            fmt="json",
            paths=(lambda: _home() / ".gemini" / "config" / "mcp_config.json",),
            config_doc="`~/.gemini/config/mcp_config.json`",
            project_doc="`.agents/mcp_config.json`",
            rules="gemini",
            unverified="which rules file Antigravity loads (GEMINI.md assumed)",
        ),
        ClientSpec(
            key="amp",
            name="Amp",
            fmt="json",
            paths=(lambda: _xdg_config() / "amp" / "settings.json",),
            container=("amp.mcpServers",),
            config_doc='`~/.config/amp/settings.json` → `"amp.mcpServers"`',
            project_doc="`.amp/settings.json`",
            rules="agents",
            unverified="config path and key (from third-party references, not Amp's manual)",
        ),
        ClientSpec(
            key="continue",
            name="Continue",
            fmt="print",
            config_doc="`.continue/mcpServers/neural-memory.yaml` (agent mode)",
            snippet=_continue_snippet,
        ),
        ClientSpec(
            key="grok-bot",
            name="Grok Bot",
            fmt="print",
            config_doc="Connectors → add a local (stdio) MCP server",
            notes="No lifecycle hooks: paste the connector instruction from the Grok Bot guide.",
            snippet=_grok_snippet,
        ),
    )
}

HOOK_CLIENTS: tuple[str, ...] = tuple(k for k, s in CLIENTS.items() if s.hooks)


# -- Helpers ---------------------------------------------------------------------


def resolve_config_path(spec: ClientSpec) -> Path | None:
    """First candidate path whose parent directory exists (client installed)."""
    for candidate in spec.paths:
        path = candidate()
        if path.exists() or path.parent.exists():
            return path
    return None


def detect_installed() -> list[str]:
    """Keys of clients whose config directory exists on this machine."""
    found: list[str] = []
    for key, spec in CLIENTS.items():
        if key == "claude":
            if (_home() / ".claude").exists():
                found.append(key)
        elif spec.fmt != "print" and resolve_config_path(spec) is not None:
            found.append(key)
    return found


def render_snippet(spec: ClientSpec, cmd: str | None = None, args: list[str] | None = None) -> str:
    """Copy-paste config snippet for ``spec``."""
    if cmd is None or args is None:
        cmd, args = base_command()
    if spec.key == "claude":
        return " ".join(["claude", "mcp", "add", "--scope", "user", SERVER_NAME, "--", cmd, *args])
    if spec.snippet is not None:
        return spec.snippet(cmd, args)
    if spec.fmt == "toml":
        lines = [f"[mcp_servers.{SERVER_NAME}]", f"command = {json.dumps(cmd)}"]
        if args:
            lines.append(f"args = {json.dumps(args)}")
        return "\n".join(lines)
    if spec.fmt == "yaml":
        return _goose_block(cmd, args, indent="")
    doc: Any = {SERVER_NAME: spec.entry(cmd, args)}
    for key in reversed(spec.container):
        doc = {key: doc}
    return json.dumps(doc, indent=2)


def _goose_block(cmd: str, args: list[str], indent: str = "  ") -> str:
    body = [
        f"{indent}{SERVER_NAME}:",
        f"{indent}  name: Neural Memory",
        f"{indent}  type: stdio",
        f"{indent}  cmd: {json.dumps(cmd)}",
        f"{indent}  args: {json.dumps(args)}",
        f"{indent}  enabled: true",
        f"{indent}  timeout: 300",
    ]
    if not indent:
        return "extensions:\n" + "\n".join("  " + line for line in body)
    return "\n".join(body)


def _has_jsonc_syntax(raw: str) -> bool:
    """Rough check for comments that ``json`` can't round-trip."""
    in_string = False
    escaped = False
    for i, ch in enumerate(raw):
        if in_string:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_string = False
            continue
        if ch == '"':
            in_string = True
        elif ch == "/" and raw[i + 1 : i + 2] in ("/", "*"):
            return True
    return False


def _load_json(path: Path) -> dict[str, Any] | None:
    """Parsed JSON object, ``{}`` for a missing/empty file, None if unsafe to edit."""
    if not path.exists():
        return {}
    try:
        raw = path.read_text(encoding="utf-8")
    except OSError:
        return None
    if not raw.strip():
        return {}
    if _has_jsonc_syntax(raw):
        return None
    try:
        data = json.loads(raw)
    except ValueError:
        return None
    return data if isinstance(data, dict) else None


def _write_atomic(path: Path, text: str) -> bool:
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + ".nmem-tmp")
        tmp.write_text(text, encoding="utf-8")
        os.replace(tmp, path)
        return True
    except OSError:
        return False


def _write_json(path: Path, data: dict[str, Any]) -> bool:
    return _write_atomic(path, json.dumps(data, indent=2, ensure_ascii=False) + "\n")


def _container(data: dict[str, Any], keys: tuple[str, ...]) -> dict[str, Any] | None:
    node: Any = data
    for key in keys:
        child = node.get(key)
        if child is None:
            child = {}
            node[key] = child
        if not isinstance(child, dict):
            return None
        node = child
    return node if isinstance(node, dict) else None


# -- MCP writers -----------------------------------------------------------------


def _write_mcp_json(spec: ClientSpec, path: Path, cmd: str, args: list[str]) -> str:
    data = _load_json(path)
    if data is None:
        return MANUAL
    container = spec.container
    entry = spec.entry(cmd, args)
    if spec.key == "opencode":
        mcp = data.get("mcp")
        if isinstance(mcp, dict) and mcp and "servers" not in mcp:
            # OpenCode V1: servers sit directly under "mcp".
            container = ("mcp",)
            entry = {**entry, "enabled": True}
    servers = _container(data, container)
    if servers is None:
        return MANUAL
    if SERVER_NAME in servers:
        return EXISTS
    servers[SERVER_NAME] = entry
    return ADDED if _write_json(path, data) else FAILED


def _write_mcp_toml(path: Path, cmd: str, args: list[str]) -> str:
    try:
        text = path.read_text(encoding="utf-8") if path.exists() else ""
    except OSError:
        return FAILED
    if text.strip():
        try:
            import tomllib

            parsed = tomllib.loads(text)
        except ValueError:
            return MANUAL
        servers = parsed.get("mcp_servers", {})
        if isinstance(servers, dict) and SERVER_NAME in servers:
            return EXISTS
    block = render_snippet(CLIENTS["codex"], cmd, args)
    if text and not text.endswith("\n"):
        text += "\n"
    if text:
        text += "\n"
    return ADDED if _write_atomic(path, text + block + "\n") else FAILED


def _write_mcp_yaml(path: Path, cmd: str, args: list[str]) -> str:
    """Add a Goose extension by text edit (no YAML dependency)."""
    try:
        text = path.read_text(encoding="utf-8") if path.exists() else ""
    except OSError:
        return FAILED
    lines = text.splitlines()
    ext_idx = next((i for i, line in enumerate(lines) if line.rstrip() == "extensions:"), None)
    if any(line.strip() == f"{SERVER_NAME}:" for line in lines):
        return EXISTS
    if ext_idx is None:
        if any(line.startswith("extensions:") for line in lines):
            return MANUAL  # inline/flow-style mapping we won't rewrite
        new_text = text + ("\n" if text and not text.endswith("\n") else "")
        new_text += _goose_block(cmd, args, indent="") + "\n"
    else:
        # Match the indentation of the first existing child, default 2 spaces.
        indent = "  "
        for line in lines[ext_idx + 1 :]:
            if line.strip():
                stripped = line.lstrip(" ")
                if len(line) - len(stripped) > 0:
                    indent = line[: len(line) - len(stripped)]
                break
        block = _goose_block(cmd, args, indent=indent).splitlines()
        lines[ext_idx + 1 : ext_idx + 1] = block
        new_text = "\n".join(lines) + "\n"
    return ADDED if _write_atomic(path, new_text) else FAILED


def setup_mcp_client(key: str) -> tuple[str, str]:
    """Register the MCP server with one client. Returns ``(status, detail)``."""
    spec = CLIENTS[key]
    if spec.fmt == "print":
        return MANUAL, render_snippet(spec)
    if key == "claude":
        from neural_memory.cli.setup import setup_mcp_claude

        status = setup_mcp_claude()
        return status, "~/.claude.json"
    path = resolve_config_path(spec)
    if path is None:
        return NOT_FOUND, f"{spec.name} not detected"
    cmd, args = base_command()
    if spec.fmt == "toml":
        status = _write_mcp_toml(path, cmd, args)
    elif spec.fmt == "yaml":
        status = _write_mcp_yaml(path, cmd, args)
    else:
        status = _write_mcp_json(spec, path, cmd, args)
    if status == MANUAL:
        return MANUAL, f"could not safely edit {path}; add this:\n{render_snippet(spec, cmd, args)}"
    return status, str(path)


# -- Hook writers ----------------------------------------------------------------


def _hook_commands() -> dict[str, str]:
    from neural_memory.cli.setup import (
        _find_post_tool_use_command,
        _find_pre_compact_command,
        _find_session_start_command,
        _find_stop_command,
    )

    return {
        "session_start": _find_session_start_command(),
        "pre_compact": _find_pre_compact_command(),
        "stop": _find_stop_command(),
        "post_tool_use": _find_post_tool_use_command(),
    }


def _is_nmem_command(cmd: Any) -> bool:
    text = str(cmd)
    return "neural_memory" in text or "nmem" in text


def _claude_has_nmem_hooks() -> bool:
    data = _load_json(_home() / ".claude" / "settings.json") or {}
    hooks = data.get("hooks", {})
    if not isinstance(hooks, dict):
        return False
    for groups in hooks.values():
        for group in groups if isinstance(groups, list) else []:
            for handler in group.get("hooks", []) if isinstance(group, dict) else []:
                if isinstance(handler, dict) and _is_nmem_command(handler.get("command")):
                    return True
    return False


def setup_hooks_gemini() -> str:
    """Install NM hooks into ``~/.gemini/settings.json`` (timeouts in ms)."""
    gemini_dir = _home() / ".gemini"
    if not gemini_dir.exists():
        return NOT_FOUND
    path = gemini_dir / "settings.json"
    data = _load_json(path)
    if data is None:
        return MANUAL
    hooks = _container(data, ("hooks",))
    if hooks is None:
        return MANUAL
    cmds = _hook_commands()
    specs = [
        ("SessionStart", "nmem-session-start", cmds["session_start"], 10_000),
        ("SessionEnd", "nmem-session-end", cmds["stop"], 30_000),
        ("PreCompress", "nmem-pre-compress", cmds["pre_compact"], 30_000),
        ("AfterTool", "nmem-after-tool", cmds["post_tool_use"], 5_000),
    ]
    added = 0
    for event, name, command, timeout_ms in specs:
        groups = hooks.setdefault(event, [])
        if not isinstance(groups, list):
            return MANUAL
        present = any(
            isinstance(g, dict)
            and any(
                isinstance(h, dict) and _is_nmem_command(h.get("command"))
                for h in g.get("hooks", [])
            )
            for g in groups
        )
        if present:
            continue
        groups.append(
            {
                "hooks": [
                    {
                        "type": "command",
                        "name": name,
                        "command": command,
                        "timeout": timeout_ms,
                    }
                ]
            }
        )
        added += 1
    if not added:
        return EXISTS
    return ADDED if _write_json(path, data) else FAILED


def setup_hooks_cursor() -> str:
    """Install NM hooks into ``~/.cursor/hooks.json``.

    Cursor also runs Claude Code hooks from ``~/.claude/settings.json`` by
    default (Settings → Agents → Third-Party Imports), so when those already
    include NeuralMemory we skip Cursor's own file to avoid double capture.
    """
    cursor_dir = _home() / ".cursor"
    if not cursor_dir.exists():
        return NOT_FOUND
    if _claude_has_nmem_hooks():
        return "via-claude"
    path = cursor_dir / "hooks.json"
    data = _load_json(path)
    if data is None:
        return MANUAL
    data.setdefault("version", 1)
    hooks = _container(data, ("hooks",))
    if hooks is None:
        return MANUAL
    cmds = _hook_commands()
    specs = [
        ("sessionStart", cmds["session_start"]),
        ("preCompact", cmds["pre_compact"]),
        ("stop", cmds["stop"]),
        ("postToolUse", cmds["post_tool_use"]),
    ]
    added = 0
    for event, command in specs:
        entries = hooks.setdefault(event, [])
        if not isinstance(entries, list):
            return MANUAL
        if any(isinstance(e, dict) and _is_nmem_command(e.get("command")) for e in entries):
            continue
        entries.append({"command": command})
        added += 1
    if not added:
        return EXISTS
    return ADDED if _write_json(path, data) else FAILED


def setup_hooks_client(key: str) -> str:
    """Install lifecycle hooks for ``key``; returns a status string."""
    if key == "claude":
        from neural_memory.cli.setup import setup_hooks_claude

        return setup_hooks_claude()
    if key == "codex":
        from neural_memory.cli.setup import setup_hooks_codex

        return setup_hooks_codex()
    if key == "gemini":
        return setup_hooks_gemini()
    if key == "cursor":
        return setup_hooks_cursor()
    return "unsupported"
