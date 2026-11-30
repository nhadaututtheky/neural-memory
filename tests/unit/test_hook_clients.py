"""Tests for hook client adapters: detection, transcript parsing, output shape."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from neural_memory.hooks import _clients
from neural_memory.hooks._clients import (
    context_response,
    detect_client,
    is_allowed_transcript,
    is_injected_text,
    load_transcript_entries,
)


@pytest.fixture()
def home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setattr(_clients.Path, "home", lambda: tmp_path)
    for var in ("CODEX_HOME", "CLAUDE_CONFIG_DIR", "GEMINI_SESSION_ID", "GEMINI_PROJECT_DIR"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.delenv("NMEM_HOOK_CLIENT", raising=False)
    return tmp_path


class TestDetectClient:
    def test_explicit_flag_wins(self, home: Path) -> None:
        assert detect_client({}, ["--client", "gemini"]) == "gemini"
        assert detect_client({}, ["--client=cursor"]) == "cursor"

    def test_env_var(self, home: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("NMEM_HOOK_CLIENT", "codex")
        assert detect_client({}, []) == "codex"

    def test_cursor_payload(self, home: Path) -> None:
        assert detect_client({"cursor_version": "2.0", "workspace_roots": ["/x"]}, []) == "cursor"

    def test_gemini_env(self, home: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("GEMINI_SESSION_ID", "abc")
        assert detect_client({}, []) == "gemini"

    def test_codex_transcript(self, home: Path) -> None:
        path = home / ".codex" / "sessions" / "r.jsonl"
        assert detect_client({"transcript_path": str(path)}, []) == "codex"

    def test_default_claude(self, home: Path) -> None:
        assert detect_client({"transcript_path": "/x/.claude/p.jsonl"}, []) == "claude"


class TestContextResponse:
    @pytest.mark.parametrize("client", ["claude", "codex", "gemini"])
    def test_hook_specific_output(self, client: str) -> None:
        out = context_response(client, "SessionStart", "ctx")
        assert out == {
            "hookSpecificOutput": {"hookEventName": "SessionStart", "additionalContext": "ctx"}
        }

    def test_cursor_flat(self) -> None:
        assert context_response("cursor", "SessionStart", "ctx") == {"additional_context": "ctx"}


class TestAllowedTranscript:
    @pytest.mark.parametrize("sub", [".claude", ".codex", ".gemini", ".cursor"])
    def test_client_dirs_allowed(self, home: Path, sub: str) -> None:
        assert is_allowed_transcript(str(home / sub / "x" / "t.jsonl"))

    def test_outside_rejected(self, home: Path) -> None:
        assert not is_allowed_transcript(str(home / "Documents" / "secrets.txt"))
        assert not is_allowed_transcript("")

    def test_traversal_rejected(self, home: Path) -> None:
        assert not is_allowed_transcript(str(home / ".claude" / ".." / "notes.txt"))

    def test_codex_home_env(self, home: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("CODEX_HOME", str(home / "alt"))
        assert is_allowed_transcript(str(home / "alt" / "sessions" / "r.jsonl"))


class TestTranscriptParsing:
    def test_codex_rollout(self, tmp_path: Path) -> None:
        lines = [
            {"type": "session_meta", "payload": {"id": "s1"}},
            {
                "type": "response_item",
                "payload": {
                    "type": "message",
                    "role": "user",
                    "content": [{"type": "input_text", "text": "Fix the auth bug please"}],
                },
            },
            {
                "type": "response_item",
                "payload": {"type": "function_call", "name": "shell", "arguments": "{}"},
            },
            {
                "type": "response_item",
                "payload": {
                    "type": "message",
                    "role": "assistant",
                    "content": [{"type": "output_text", "text": "Root cause was X"}],
                },
            },
        ]
        path = tmp_path / "rollout.jsonl"
        path.write_text("\n".join(json.dumps(line) for line in lines))
        entries = load_transcript_entries(str(path), 50)
        roles = [e.get("role") for e in entries]
        assert roles == [None, "user", "tool", "assistant"]
        assert entries[1]["content"] == [{"type": "text", "text": "Fix the auth bug please"}]

    def test_gemini_chat_json(self, tmp_path: Path) -> None:
        doc = {
            "sessionId": "g1",
            "messages": [
                {"type": "user", "content": "We chose Postgres because of ACID"},
                {"type": "gemini", "content": [{"text": "Noted, decided on Postgres"}]},
            ],
        }
        path = tmp_path / "session.json"
        path.write_text(json.dumps(doc))
        entries = load_transcript_entries(str(path), 50)
        assert [e["role"] for e in entries] == ["user", "assistant"]
        assert entries[1]["content"] == [{"type": "text", "text": "Noted, decided on Postgres"}]

    def test_claude_jsonl_unchanged(self, tmp_path: Path) -> None:
        entry = {"type": "user", "message": {"role": "user", "content": "hello there"}}
        path = tmp_path / "t.jsonl"
        path.write_text(json.dumps(entry) + "\n")
        assert load_transcript_entries(str(path), 10)[0]["message"]["content"] == "hello there"

    def test_missing_file(self, tmp_path: Path) -> None:
        assert load_transcript_entries(str(tmp_path / "nope.jsonl"), 10) == []

    def test_injected_text(self) -> None:
        assert is_injected_text("<environment_context>cwd=/x</environment_context>")
        assert is_injected_text("# AGENTS.md instructions for /repo")
        assert not is_injected_text("We decided to use Redis")


class TestStopHookReadsCodexTranscript:
    def test_stop_extracts_user_and_marked_assistant_text(self, tmp_path: Path) -> None:
        from neural_memory.hooks.stop import read_transcript_tail

        lines = [
            {
                "type": "response_item",
                "payload": {
                    "type": "message",
                    "role": "user",
                    "content": [
                        {
                            "type": "input_text",
                            "text": "<environment_context>cwd</environment_context>",
                        }
                    ],
                },
            },
            {
                "type": "response_item",
                "payload": {
                    "type": "message",
                    "role": "user",
                    "content": [{"type": "input_text", "text": "Please switch the cache to Redis"}],
                },
            },
            {
                "type": "response_item",
                "payload": {
                    "type": "message",
                    "role": "assistant",
                    "content": [
                        {"type": "output_text", "text": "Decided on Redis because TTL support"}
                    ],
                },
            },
        ]
        path = tmp_path / "rollout.jsonl"
        path.write_text("\n".join(json.dumps(line) for line in lines))
        text = read_transcript_tail(str(path))
        assert "switch the cache to Redis" in text
        assert "Decided on Redis" in text
        assert "environment_context" not in text

    def test_pre_compact_reads_gemini_chat(self, tmp_path: Path) -> None:
        from neural_memory.hooks.pre_compact import read_transcript_tail

        doc = {"messages": [{"type": "user", "content": "Remember the deploy runs on Fridays"}]}
        path = tmp_path / "s.json"
        path.write_text(json.dumps(doc))
        assert "deploy runs on Fridays" in read_transcript_tail(str(path))
