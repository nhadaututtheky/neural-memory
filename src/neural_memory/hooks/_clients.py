"""Client adapters shared by the lifecycle hooks.

NeuralMemory's hook entry points (``nmem-hook-session-start``,
``nmem-hook-stop``, ``nmem-hook-pre-compact``, ``nmem-hook-post-tool-use``)
are invoked by several agent clients. Each client sends a slightly different
JSON payload on stdin, writes its transcript in a different format, and
expects a different response shape on stdout. This module normalises the
differences so the hooks themselves stay client-agnostic.

Supported clients:

* ``claude`` — Claude Code (``~/.claude/settings.json`` or the plugin)
* ``codex`` — OpenAI Codex CLI (``~/.codex/config.toml``)
* ``gemini`` — Gemini CLI (``~/.gemini/settings.json``)
* ``cursor`` — Cursor IDE / CLI (``~/.cursor/hooks.json``)

Stdlib-only: imported by the SessionStart hook, which must stay light.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any

CLIENTS: tuple[str, ...] = ("claude", "codex", "gemini", "cursor")

# Text blocks that clients inject as "user" messages but are not the user's words.
_INJECTED_PREFIXES: tuple[str, ...] = (
    "<environment_context>",
    "<user_instructions>",
    "# AGENTS.md instructions",
    "<permissions instructions>",
    "<system-reminder>",
)

_TEXT_ITEM_TYPES = frozenset({"text", "input_text", "output_text"})
_TOOL_ITEM_TYPES = frozenset(
    {
        "tool_use",
        "tool_result",
        "function_call",
        "function_call_output",
        "custom_tool_call",
        "custom_tool_call_output",
        "local_shell_call",
        "reasoning",
    }
)


def _argv_client(argv: list[str]) -> str | None:
    for i, arg in enumerate(argv):
        if arg == "--client" and i + 1 < len(argv):
            return argv[i + 1].strip().lower()
        if arg.startswith("--client="):
            return arg.split("=", 1)[1].strip().lower()
    return None


def detect_client(hook_input: dict[str, Any], argv: list[str] | None = None) -> str:
    """Work out which agent client invoked the hook.

    Precedence: ``--client`` argument (written by ``nmem setup hooks``), then
    the ``NMEM_HOOK_CLIENT`` env var, then payload / environment sniffing.
    Falls back to ``claude`` — the historical default.
    """
    explicit = _argv_client(sys.argv[1:] if argv is None else argv)
    if not explicit:
        explicit = os.environ.get("NMEM_HOOK_CLIENT", "").strip().lower() or None
    if explicit in CLIENTS:
        return explicit

    if "cursor_version" in hook_input or "workspace_roots" in hook_input:
        return "cursor"
    if os.environ.get("GEMINI_SESSION_ID") or os.environ.get("GEMINI_PROJECT_DIR"):
        return "gemini"
    transcript = str(hook_input.get("transcript_path") or "")
    if transcript and _is_under(Path(transcript), _codex_home()):
        return "codex"
    if transcript and _is_under(Path(transcript), Path.home() / ".gemini"):
        return "gemini"
    if "turn_id" in hook_input and "model" in hook_input:
        return "codex"
    return "claude"


def _codex_home() -> Path:
    return Path(os.environ.get("CODEX_HOME") or (Path.home() / ".codex"))


def _is_under(path: Path, root: Path) -> bool:
    try:
        return path.resolve().is_relative_to(root.resolve())
    except (OSError, ValueError):
        return False


def allowed_transcript_roots() -> list[Path]:
    """Directories a hook may read a stdin-supplied transcript from.

    Hooks only trust ``transcript_path`` values that live inside a known
    client data directory, so a crafted payload can't make NeuralMemory
    ingest arbitrary files.
    """
    home = Path.home()
    roots = [
        home / ".claude",
        _codex_home(),
        home / ".gemini",
        home / ".cursor",
    ]
    claude_cfg = os.environ.get("CLAUDE_CONFIG_DIR")
    if claude_cfg:
        roots.append(Path(claude_cfg))
    return roots


def is_allowed_transcript(transcript_path: str) -> bool:
    """Return True when ``transcript_path`` is inside a known client data dir."""
    if not transcript_path:
        return False
    path = Path(transcript_path)
    return any(_is_under(path, root) for root in allowed_transcript_roots())


def context_response(client: str, event: str, text: str) -> dict[str, Any]:
    """Build the stdout JSON that injects ``text`` into the model's context.

    ``systemMessage`` is only shown to the user by Claude Code, Codex and
    Gemini CLI; the model sees ``hookSpecificOutput.additionalContext``.
    Cursor uses a flat ``additional_context`` key on ``sessionStart``.
    """
    if client == "cursor":
        return {"additional_context": text}
    return {"hookSpecificOutput": {"hookEventName": event, "additionalContext": text}}


# -- Transcript normalisation ---------------------------------------------------


def _normalise_content(content: Any) -> Any:
    """Map client-specific content items onto ``{"type": "text", "text": ...}``."""
    if isinstance(content, list):
        items: list[Any] = []
        for item in content:
            if isinstance(item, dict):
                item_type = item.get("type")
                if item_type in _TEXT_ITEM_TYPES or (item_type is None and "text" in item):
                    text = item.get("text")
                    if isinstance(text, str):
                        items.append({"type": "text", "text": text})
                    continue
                items.append(item)
            elif isinstance(item, str):
                items.append({"type": "text", "text": item})
        return items
    return content


def normalise_entry(entry: dict[str, Any]) -> dict[str, Any]:
    """Normalise one transcript entry to the Claude-style shape the hooks parse.

    * Codex rollout lines wrap the message in ``{"type": ..., "payload": {...}}``.
    * Gemini CLI uses ``{"type": "user" | "gemini", "content": ...}``.
    * Content items such as ``input_text`` / ``output_text`` become ``text``.
    """
    payload = entry.get("payload")
    if isinstance(payload, dict) and "content" not in entry and "message" not in entry:
        entry = payload

    result = dict(entry)
    entry_type = result.get("type")
    if entry_type in _TOOL_ITEM_TYPES:
        result["role"] = "tool"
        return result

    role = result.get("role")
    if not role and entry_type in ("gemini", "model", "assistant"):
        result["role"] = "assistant"
    elif not role and entry_type in ("user", "human"):
        result["role"] = "user"
    elif role == "model":
        result["role"] = "assistant"

    if "content" in result:
        result["content"] = _normalise_content(result["content"])
    message = result.get("message")
    if isinstance(message, dict) and "content" in message:
        result["message"] = {**message, "content": _normalise_content(message["content"])}
    return result


def is_injected_text(text: str) -> bool:
    """True for client-injected context blocks (env info, AGENTS.md echoes)."""
    stripped = text.lstrip()
    return any(stripped.startswith(prefix) for prefix in _INJECTED_PREFIXES)


def load_transcript_entries(transcript_path: str, max_lines: int) -> list[dict[str, Any]]:
    """Return the last ``max_lines`` normalised entries of a transcript.

    Accepts JSONL (Claude Code, Codex, Cursor) and whole-file JSON with a
    ``messages`` array (Gemini CLI chat files).
    """
    path = Path(transcript_path)
    if not path.exists() or not path.is_file():
        return []
    try:
        raw = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return []

    stripped = raw.lstrip()
    if stripped.startswith(("{", "[")):
        try:
            whole = json.loads(raw)
        except ValueError:
            whole = None
        messages: Any = None
        if isinstance(whole, dict):
            messages = whole.get("messages")
        elif isinstance(whole, list):
            messages = whole
        if isinstance(messages, list):
            return [normalise_entry(m) for m in messages[-max_lines:] if isinstance(m, dict)]

    entries: list[dict[str, Any]] = []
    for line in raw.splitlines()[-max_lines:]:
        line = line.strip()
        if not line:
            continue
        try:
            entry = json.loads(line)
        except ValueError:
            continue
        if isinstance(entry, dict):
            entries.append(normalise_entry(entry))
    return entries
