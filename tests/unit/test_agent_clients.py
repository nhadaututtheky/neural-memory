"""Tests for the agent client registry and config writers (nmem setup mcp/hooks)."""

from __future__ import annotations

import json
import tomllib
from pathlib import Path
from unittest.mock import patch

import pytest

from neural_memory.cli import clients
from neural_memory.cli.clients import (
    ADDED,
    CLIENTS,
    EXISTS,
    MANUAL,
    NOT_FOUND,
    SERVER_NAME,
    render_snippet,
    setup_hooks_client,
    setup_mcp_client,
)


@pytest.fixture()
def home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Isolated home with XDG paths and a fixed nmem-mcp command."""
    monkeypatch.setattr(clients, "_home", lambda: tmp_path)
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / ".config"))
    monkeypatch.setenv("APPDATA", str(tmp_path / "AppData"))
    monkeypatch.delenv("CODEX_HOME", raising=False)
    monkeypatch.setattr(clients, "base_command", lambda: ("nmem-mcp", []))
    monkeypatch.setattr(clients.sys, "platform", "linux")
    return tmp_path


class TestRegistry:
    def test_every_client_documents_its_config(self) -> None:
        for key, spec in CLIENTS.items():
            assert spec.name, key
            assert spec.config_doc, key

    def test_rules_targets_exist(self) -> None:
        from neural_memory.cli.ide_rules import IDE_TARGETS

        for key, spec in CLIENTS.items():
            if spec.rules:
                assert spec.rules in IDE_TARGETS, key

    def test_hook_clients(self) -> None:
        assert set(clients.HOOK_CLIENTS) == {"claude", "cursor", "codex", "gemini"}

    def test_grok_bot_is_print_only(self) -> None:
        spec = CLIENTS["grok-bot"]
        assert spec.fmt == "print"
        status, detail = setup_mcp_client("grok-bot")
        assert status == MANUAL
        assert "Command:" in detail


class TestSnippets:
    @pytest.mark.parametrize(
        ("key", "path"),
        [
            ("cursor", ("mcpServers", SERVER_NAME, "command")),
            ("vscode", ("servers", SERVER_NAME, "type")),
            ("opencode", ("mcp", "servers", SERVER_NAME, "type")),
            ("zed", ("context_servers", SERVER_NAME, "command")),
            ("amp", ("amp.mcpServers", SERVER_NAME, "command")),
        ],
    )
    def test_json_snippet_shapes(self, key: str, path: tuple[str, ...]) -> None:
        node = json.loads(render_snippet(CLIENTS[key], "nmem-mcp", []))
        for part in path:
            node = node[part]
        assert node

    def test_vscode_entry_is_stdio(self) -> None:
        doc = json.loads(render_snippet(CLIENTS["vscode"], "nmem-mcp", []))
        assert doc["servers"][SERVER_NAME]["type"] == "stdio"

    def test_copilot_cli_entry(self) -> None:
        doc = json.loads(render_snippet(CLIENTS["copilot-cli"], "nmem-mcp", []))
        entry = doc["mcpServers"][SERVER_NAME]
        assert entry["type"] == "local"
        assert entry["tools"] == ["*"]

    def test_opencode_command_is_array(self) -> None:
        doc = json.loads(render_snippet(CLIENTS["opencode"], "uvx", ["--from", "x", "nmem-mcp"]))
        assert doc["mcp"]["servers"][SERVER_NAME]["command"] == ["uvx", "--from", "x", "nmem-mcp"]

    def test_codex_snippet_is_toml(self) -> None:
        text = render_snippet(CLIENTS["codex"], "uvx", ["--from", "neural-memory", "nmem-mcp"])
        parsed = tomllib.loads(text)
        assert parsed["mcp_servers"][SERVER_NAME]["command"] == "uvx"
        assert parsed["mcp_servers"][SERVER_NAME]["args"][-1] == "nmem-mcp"

    def test_goose_snippet(self) -> None:
        text = render_snippet(CLIENTS["goose"], "nmem-mcp", [])
        assert text.startswith("extensions:\n  neural-memory:")
        assert "type: stdio" in text
        assert 'cmd: "nmem-mcp"' in text

    def test_claude_snippet_uses_cli(self) -> None:
        text = render_snippet(CLIENTS["claude"], "nmem-mcp", [])
        assert text == "claude mcp add --scope user neural-memory -- nmem-mcp"


class TestJsonWriter:
    def test_not_found_when_client_missing(self, home: Path) -> None:
        assert setup_mcp_client("kiro")[0] == NOT_FOUND

    def test_adds_and_is_idempotent(self, home: Path) -> None:
        (home / ".kiro" / "settings").mkdir(parents=True)
        status, detail = setup_mcp_client("kiro")
        assert status == ADDED
        data = json.loads(Path(detail).read_text())
        assert data["mcpServers"][SERVER_NAME] == {"command": "nmem-mcp"}
        assert setup_mcp_client("kiro")[0] == EXISTS

    def test_preserves_other_keys(self, home: Path) -> None:
        cfg = home / ".gemini" / "settings.json"
        cfg.parent.mkdir()
        cfg.write_text(json.dumps({"theme": "dark", "mcpServers": {"other": {"command": "x"}}}))
        assert setup_mcp_client("gemini")[0] == ADDED
        data = json.loads(cfg.read_text())
        assert data["theme"] == "dark"
        assert set(data["mcpServers"]) == {"other", SERVER_NAME}

    def test_corrupt_json_is_never_overwritten(self, home: Path) -> None:
        cfg = home / ".cursor" / "mcp.json"
        cfg.parent.mkdir()
        cfg.write_text("{not json")
        status, detail = setup_mcp_client("cursor")
        assert status == MANUAL
        assert "mcpServers" in detail  # snippet printed instead
        assert cfg.read_text() == "{not json"

    def test_jsonc_comments_are_never_overwritten(self, home: Path) -> None:
        cfg = home / ".config" / "zed" / "settings.json"
        cfg.parent.mkdir(parents=True)
        original = '{\n  // my theme\n  "theme": "One Dark"\n}\n'
        cfg.write_text(original)
        assert setup_mcp_client("zed")[0] == MANUAL
        assert cfg.read_text() == original

    def test_url_with_slashes_is_not_mistaken_for_comment(self, home: Path) -> None:
        cfg = home / ".config" / "zed" / "settings.json"
        cfg.parent.mkdir(parents=True)
        cfg.write_text('{"context_servers": {"r": {"url": "https://x.example/mcp"}}}')
        assert setup_mcp_client("zed")[0] == ADDED
        entry = json.loads(cfg.read_text())["context_servers"][SERVER_NAME]
        assert entry["command"] == "nmem-mcp"

    def test_windsurf_prefers_devin_path(self, home: Path) -> None:
        (home / ".config" / "devin").mkdir(parents=True)
        (home / ".codeium" / "windsurf").mkdir(parents=True)
        status, detail = setup_mcp_client("windsurf")
        assert status == ADDED
        assert "devin" in detail

    def test_windsurf_legacy_path(self, home: Path) -> None:
        (home / ".codeium" / "windsurf").mkdir(parents=True)
        status, detail = setup_mcp_client("windsurf")
        assert status == ADDED
        assert detail.endswith("mcp_config.json") and "codeium" in detail

    def test_vscode_user_mcp(self, home: Path) -> None:
        (home / ".config" / "Code" / "User").mkdir(parents=True)
        status, detail = setup_mcp_client("vscode")
        assert status == ADDED
        assert json.loads(Path(detail).read_text())["servers"][SERVER_NAME]["type"] == "stdio"

    def test_opencode_v2_shape(self, home: Path) -> None:
        (home / ".config" / "opencode").mkdir(parents=True)
        _, detail = setup_mcp_client("opencode")
        data = json.loads(Path(detail).read_text())
        assert data["mcp"]["servers"][SERVER_NAME] == {"type": "local", "command": ["nmem-mcp"]}

    def test_opencode_v1_config_keeps_v1_shape(self, home: Path) -> None:
        cfg = home / ".config" / "opencode" / "opencode.json"
        cfg.parent.mkdir(parents=True)
        cfg.write_text(json.dumps({"mcp": {"old": {"type": "local", "command": ["x"]}}}))
        assert setup_mcp_client("opencode")[0] == ADDED
        mcp = json.loads(cfg.read_text())["mcp"]
        assert "servers" not in mcp
        assert mcp[SERVER_NAME]["enabled"] is True


class TestTomlWriter:
    def test_codex_appends_table(self, home: Path) -> None:
        cfg = home / ".codex" / "config.toml"
        cfg.parent.mkdir()
        cfg.write_text('model = "gpt-5"\n')
        assert setup_mcp_client("codex")[0] == ADDED
        parsed = tomllib.loads(cfg.read_text())
        assert parsed["model"] == "gpt-5"
        assert parsed["mcp_servers"][SERVER_NAME]["command"] == "nmem-mcp"
        assert setup_mcp_client("codex")[0] == EXISTS

    def test_codex_respects_codex_home(self, home: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        alt = home / "alt-codex"
        alt.mkdir()
        monkeypatch.setenv("CODEX_HOME", str(alt))
        _, detail = setup_mcp_client("codex")
        assert Path(detail) == alt / "config.toml"

    def test_invalid_toml_is_manual(self, home: Path) -> None:
        cfg = home / ".codex" / "config.toml"
        cfg.parent.mkdir()
        cfg.write_text("not = = toml")
        assert setup_mcp_client("codex")[0] == MANUAL
        assert cfg.read_text() == "not = = toml"


class TestYamlWriter:
    def test_new_file(self, home: Path) -> None:
        (home / ".config" / "goose").mkdir(parents=True)
        status, detail = setup_mcp_client("goose")
        assert status == ADDED
        text = Path(detail).read_text()
        assert text.startswith("extensions:\n  neural-memory:\n")

    def test_inserts_under_existing_extensions_with_same_indent(self, home: Path) -> None:
        cfg = home / ".config" / "goose" / "config.yaml"
        cfg.parent.mkdir(parents=True)
        cfg.write_text("GOOSE_MODEL: x\nextensions:\n    developer:\n      enabled: true\n")
        assert setup_mcp_client("goose")[0] == ADDED
        lines = cfg.read_text().splitlines()
        assert lines[2] == "    neural-memory:"
        assert lines[3] == "      name: Neural Memory"
        assert "    developer:" in lines
        assert setup_mcp_client("goose")[0] == EXISTS

    def test_flow_style_extensions_is_manual(self, home: Path) -> None:
        cfg = home / ".config" / "goose" / "config.yaml"
        cfg.parent.mkdir(parents=True)
        cfg.write_text("extensions: {}\n")
        assert setup_mcp_client("goose")[0] == MANUAL


class TestHookWriters:
    @pytest.fixture(autouse=True)
    def _cmds(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(
            clients,
            "_hook_commands",
            lambda: {
                "session_start": "nmem-hook-session-start",
                "pre_compact": "nmem-hook-pre-compact",
                "stop": "nmem-hook-stop",
                "post_tool_use": "nmem-hook-post-tool-use",
            },
        )

    def test_gemini_hooks(self, home: Path) -> None:
        cfg = home / ".gemini" / "settings.json"
        cfg.parent.mkdir()
        cfg.write_text(json.dumps({"hooks": {"SessionStart": [{"hooks": [{"command": "mine"}]}]}}))
        assert setup_hooks_client("gemini") == ADDED
        hooks = json.loads(cfg.read_text())["hooks"]
        assert set(hooks) == {"SessionStart", "SessionEnd", "PreCompress", "AfterTool"}
        assert len(hooks["SessionStart"]) == 2  # user's hook kept
        handler = hooks["SessionEnd"][0]["hooks"][0]
        assert handler == {
            "type": "command",
            "name": "nmem-session-end",
            "command": "nmem-hook-stop",
            "timeout": 30_000,  # Gemini timeouts are milliseconds
        }
        assert setup_hooks_client("gemini") == EXISTS

    def test_gemini_not_found(self, home: Path) -> None:
        assert setup_hooks_client("gemini") == NOT_FOUND

    def test_cursor_hooks(self, home: Path) -> None:
        (home / ".cursor").mkdir()
        assert setup_hooks_client("cursor") == ADDED
        data = json.loads((home / ".cursor" / "hooks.json").read_text())
        assert data["version"] == 1
        assert data["hooks"]["sessionStart"] == [{"command": "nmem-hook-session-start"}]
        assert set(data["hooks"]) == {"sessionStart", "preCompact", "stop", "postToolUse"}
        assert setup_hooks_client("cursor") == EXISTS

    def test_cursor_skips_when_claude_hooks_present(self, home: Path) -> None:
        """Cursor runs ~/.claude/settings.json hooks by default — don't double-fire."""
        (home / ".cursor").mkdir()
        claude = home / ".claude" / "settings.json"
        claude.parent.mkdir()
        claude.write_text(
            json.dumps({"hooks": {"Stop": [{"hooks": [{"command": "nmem-hook-stop"}]}]}})
        )
        assert setup_hooks_client("cursor") == "via-claude"
        assert not (home / ".cursor" / "hooks.json").exists()

    def test_unsupported_client(self) -> None:
        assert setup_hooks_client("zed") == "unsupported"


class TestDetectInstalled:
    def test_detects_by_config_dir(self, home: Path) -> None:
        (home / ".gemini").mkdir()
        (home / ".claude").mkdir()
        found = clients.detect_installed()
        assert "gemini" in found and "claude" in found
        assert "grok-bot" not in found


class TestSetupMcpCursorWrapper:
    def test_corrupt_file_reports_failed_and_keeps_file(self, home: Path) -> None:
        from neural_memory.cli.setup import setup_mcp_cursor

        cfg = home / ".cursor" / "mcp.json"
        cfg.parent.mkdir()
        cfg.write_text("{broken")
        with patch("neural_memory.cli.clients._home", return_value=home):
            assert setup_mcp_cursor() == "failed"
        assert cfg.read_text() == "{broken"
