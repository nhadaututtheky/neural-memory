"""Tests for setup_hooks_codex() — Codex CLI hook installation."""

from __future__ import annotations

import tomllib
from pathlib import Path
from unittest.mock import patch

from neural_memory.cli.setup import (
    _CODEX_POSTTOOL_REGEX,
    _CODEX_POSTTOOL_REGEX_LEGACY,
    _codex_command_is_nmem,
    _codex_event_has_nmem_hook,
    _codex_load_toml,
    _render_codex_hook_entry,
    _toml_escape,
    migrate_codex_flat_hooks,
    repair_codex_legacy_matcher,
    setup_hooks_codex,
)


class TestTomlEscape:
    def test_plain_string(self) -> None:
        assert _toml_escape("hello") == "hello"

    def test_escapes_quotes(self) -> None:
        assert _toml_escape('a"b') == 'a\\"b'

    def test_escapes_backslash(self) -> None:
        assert _toml_escape("a\\b") == "a\\\\b"

    def test_escapes_newline(self) -> None:
        assert _toml_escape("a\nb") == "a\\nb"


class TestRenderEntry:
    def test_with_matcher(self) -> None:
        text = _render_codex_hook_entry("PostToolUse", "^Bash$", "nmem-hook-post-tool-use", 5)
        assert "[[hooks.PostToolUse]]" in text
        assert 'matcher = "^Bash$"' in text
        assert "[[hooks.PostToolUse.hooks]]" in text
        assert 'type = "command"' in text
        assert 'command = "nmem-hook-post-tool-use"' in text
        assert "timeout = 5" in text
        assert "timeout_secs" not in text

    def test_without_matcher(self) -> None:
        text = _render_codex_hook_entry("Stop", None, "nmem-hook-stop", 30)
        assert "[[hooks.Stop]]" in text
        assert "matcher" not in text
        assert 'command = "nmem-hook-stop"' in text
        assert "timeout = 30" in text

    def test_renders_valid_toml(self) -> None:
        text = _render_codex_hook_entry("PostToolUse", "^Bash$", "nmem-hook-post-tool-use", 5)
        # Round-trip via tomllib
        parsed = tomllib.loads(text)
        group = parsed["hooks"]["PostToolUse"][0]
        assert group["matcher"] == "^Bash$"
        # Codex's three-level shape: event -> matcher group -> handlers
        assert group["hooks"] == [
            {"type": "command", "command": "nmem-hook-post-tool-use", "timeout": 5}
        ]


class TestCommandIsNmem:
    def test_entry_point_match(self) -> None:
        assert _codex_command_is_nmem("nmem-hook-post-tool-use") is True

    def test_python_module_match(self) -> None:
        assert _codex_command_is_nmem("python -m neural_memory.hooks.post_tool_use") is True

    def test_nmem_cli_match(self) -> None:
        assert _codex_command_is_nmem("nmem post-tool-use-hook") is True

    def test_unrelated_no_match(self) -> None:
        assert _codex_command_is_nmem("/usr/bin/some-other-tool") is False


class TestEventHasNmemHook:
    def test_empty_config(self) -> None:
        assert _codex_event_has_nmem_hook({}, "PostToolUse") is False

    def test_other_event_doesnt_interfere(self) -> None:
        cfg = {"hooks": {"SessionStart": [{"command": "nmem-hook-session-start"}]}}
        assert _codex_event_has_nmem_hook(cfg, "PostToolUse") is False

    def test_nmem_command_detected(self) -> None:
        cfg = {"hooks": {"PostToolUse": [{"command": "nmem-hook-post-tool-use"}]}}
        assert _codex_event_has_nmem_hook(cfg, "PostToolUse") is True

    def test_nested_nmem_handler_detected(self) -> None:
        cfg = {"hooks": {"Stop": [{"hooks": [{"type": "command", "command": "nmem-hook-stop"}]}]}}
        assert _codex_event_has_nmem_hook(cfg, "Stop") is True

    def test_user_custom_hook_not_detected_as_nmem(self) -> None:
        cfg = {"hooks": {"PostToolUse": [{"command": "/path/to/my-custom-hook"}]}}
        assert _codex_event_has_nmem_hook(cfg, "PostToolUse") is False


class TestSetupHooksCodex:
    def test_no_codex_dir_returns_not_found(self, tmp_path: Path) -> None:
        with patch("neural_memory.cli.setup.Path.home", return_value=tmp_path):
            assert setup_hooks_codex() == "not_found"

    def test_writes_fresh_config(self, tmp_path: Path) -> None:
        codex_dir = tmp_path / ".codex"
        codex_dir.mkdir()
        with patch("neural_memory.cli.setup.Path.home", return_value=tmp_path):
            result = setup_hooks_codex()
        assert result == "added"
        cfg = codex_dir / "config.toml"
        assert cfg.exists()
        parsed = tomllib.loads(cfg.read_text(encoding="utf-8"))
        for event in ("SessionStart", "PostToolUse", "PreCompact", "Stop"):
            assert event in parsed["hooks"], event
            handler = parsed["hooks"][event][0]["hooks"][0]
            assert handler["type"] == "command"
            assert "timeout" in handler

    def test_appends_to_existing_config(self, tmp_path: Path) -> None:
        codex_dir = tmp_path / ".codex"
        codex_dir.mkdir()
        existing = codex_dir / "config.toml"
        existing.write_text('[general]\nmodel = "o1"\n', encoding="utf-8")
        with patch("neural_memory.cli.setup.Path.home", return_value=tmp_path):
            result = setup_hooks_codex()
        assert result == "added"
        text = existing.read_text(encoding="utf-8")
        # User's config preserved
        assert 'model = "o1"' in text
        # NM hooks appended
        parsed = tomllib.loads(text)
        assert parsed["general"]["model"] == "o1"
        assert "PostToolUse" in parsed["hooks"]

    def test_idempotent_on_rerun(self, tmp_path: Path) -> None:
        codex_dir = tmp_path / ".codex"
        codex_dir.mkdir()
        with patch("neural_memory.cli.setup.Path.home", return_value=tmp_path):
            first = setup_hooks_codex()
            second = setup_hooks_codex()
        assert first == "added"
        assert second == "exists"

    def test_user_existing_hook_not_overwritten(self, tmp_path: Path) -> None:
        codex_dir = tmp_path / ".codex"
        codex_dir.mkdir()
        # User already has a custom Stop hook — should NOT be replaced
        existing = codex_dir / "config.toml"
        existing.write_text(
            '[[hooks.Stop]]\ncommand = "/usr/local/bin/my-custom"\ntimeout_secs = 5\n',
            encoding="utf-8",
        )
        with patch("neural_memory.cli.setup.Path.home", return_value=tmp_path):
            result = setup_hooks_codex()
        assert result == "added"
        parsed = tomllib.loads(existing.read_text(encoding="utf-8"))
        # Both the user's Stop AND our SessionStart/PostToolUse should be present
        stop_entries = parsed["hooks"]["Stop"]
        assert any("my-custom" in e.get("command", "") for e in stop_entries)
        # NM added SessionStart and PostToolUse but NOT Stop (user has one)
        assert "SessionStart" in parsed["hooks"]
        assert "PostToolUse" in parsed["hooks"]

    def test_corrupt_toml_recovers(self, tmp_path: Path) -> None:
        codex_dir = tmp_path / ".codex"
        codex_dir.mkdir()
        (codex_dir / "config.toml").write_text("not = = valid toml", encoding="utf-8")
        with patch("neural_memory.cli.setup.Path.home", return_value=tmp_path):
            result = setup_hooks_codex()
        # We treat unreadable existing config as empty and still write hooks
        assert result in {"added", "failed"}


class TestCodexMatcherRegex:
    """Codex compiles matchers with the Rust regex crate — no look-around."""

    def test_posttool_matcher_has_no_lookaround(self) -> None:
        assert "(?!" not in _CODEX_POSTTOOL_REGEX
        assert "(?=" not in _CODEX_POSTTOOL_REGEX
        assert "(?<" not in _CODEX_POSTTOOL_REGEX

    def test_posttool_matcher_matches_real_tool_names(self) -> None:
        import re

        pattern = re.compile(_CODEX_POSTTOOL_REGEX)
        for tool in ("shell_command", "exec", "apply_patch", "Edit", "TodoWrite"):
            assert pattern.match(tool), tool


class TestRepairLegacyMatcher:
    def test_rewrites_the_legacy_lookaround_line(self) -> None:
        text = (
            "[[hooks.PostToolUse]]\n"
            f'matcher = "{_toml_escape(_CODEX_POSTTOOL_REGEX_LEGACY)}"\n'
            'command = "nmem-hook-post-tool-use"\n'
        )
        fixed, changed = repair_codex_legacy_matcher(text)
        assert changed is True
        assert "(?!" not in fixed
        assert f'matcher = "{_CODEX_POSTTOOL_REGEX}"' in fixed
        assert tomllib.loads(fixed)["hooks"]["PostToolUse"][0]["matcher"] == _CODEX_POSTTOOL_REGEX

    def test_leaves_an_already_valid_config_alone(self) -> None:
        text = '[[hooks.PostToolUse]]\nmatcher = ".+"\ncommand = "nmem-hook-post-tool-use"\n'
        fixed, changed = repair_codex_legacy_matcher(text)
        assert changed is False
        assert fixed == text

    def test_rerun_repairs_an_existing_install_in_place(self, tmp_path: Path) -> None:
        codex_dir = tmp_path / ".codex"
        codex_dir.mkdir()
        config = codex_dir / "config.toml"
        # An install from before the fix: all three NM hooks present, but the
        # PostToolUse matcher is the look-around form Codex rejects.
        config.write_text(
            '# user comment kept\n[[hooks.SessionStart]]\ncommand = "nmem-hook-session-start"\n\n'
            "[[hooks.PostToolUse]]\n"
            f'matcher = "{_toml_escape(_CODEX_POSTTOOL_REGEX_LEGACY)}"\n'
            'command = "nmem-hook-post-tool-use"\n\n'
            '[[hooks.Stop]]\ncommand = "nmem-hook-stop"\n',
            encoding="utf-8",
        )
        with patch("neural_memory.cli.setup.Path.home", return_value=tmp_path):
            result = setup_hooks_codex()
        text = config.read_text(encoding="utf-8")
        # PreCompact is new since that install, so it is appended too.
        assert result == "added"
        assert "(?!" not in text
        assert "# user comment kept" in text, "raw-text repair must preserve comments"
        # No duplicate hook entries were appended.
        parsed = tomllib.loads(text)
        assert len(parsed["hooks"]["PostToolUse"]) == 1
        # The flat legacy handlers were migrated to the nested shape.
        assert parsed["hooks"]["Stop"][0]["hooks"][0]["command"] == "nmem-hook-stop"

    def test_repair_is_idempotent(self, tmp_path: Path) -> None:
        codex_dir = tmp_path / ".codex"
        codex_dir.mkdir()
        with patch("neural_memory.cli.setup.Path.home", return_value=tmp_path):
            assert setup_hooks_codex() == "added"
            assert setup_hooks_codex() == "exists"


class TestLoadToml:
    def test_missing_file(self, tmp_path: Path) -> None:
        assert _codex_load_toml(tmp_path / "missing.toml") == {}

    def test_valid_toml(self, tmp_path: Path) -> None:
        p = tmp_path / "c.toml"
        p.write_text('[a]\nb = "c"\n', encoding="utf-8")
        assert _codex_load_toml(p) == {"a": {"b": "c"}}

    def test_corrupt_toml(self, tmp_path: Path) -> None:
        p = tmp_path / "c.toml"
        p.write_text("not valid =", encoding="utf-8")
        assert _codex_load_toml(p) == {}


class TestMigrateFlatHooks:
    def test_migrates_flat_nm_block(self) -> None:
        text = '# keep me\n[[hooks.Stop]]\ncommand = "nmem-hook-stop"\ntimeout_secs = 30\n'
        fixed, changed = migrate_codex_flat_hooks(text)
        assert changed is True
        assert "# keep me" in fixed
        parsed = tomllib.loads(fixed)
        assert parsed["hooks"]["Stop"][0]["hooks"][0] == {
            "type": "command",
            "command": "nmem-hook-stop",
            "timeout": 30,
        }

    def test_leaves_user_flat_block_alone(self) -> None:
        text = '[[hooks.Stop]]\ncommand = "/usr/local/bin/mine"\ntimeout_secs = 5\n'
        fixed, changed = migrate_codex_flat_hooks(text)
        assert changed is False
        assert fixed == text

    def test_rerun_on_flat_install_reports_repaired(self, tmp_path: Path) -> None:
        codex_dir = tmp_path / ".codex"
        codex_dir.mkdir()
        config = codex_dir / "config.toml"
        blocks = [
            ("SessionStart", 'matcher = "startup|resume"\n', "nmem-hook-session-start"),
            ("PostToolUse", 'matcher = ".+"\n', "nmem-hook-post-tool-use"),
            ("PreCompact", "", "nmem-hook-pre-compact"),
            ("Stop", "", "nmem-hook-stop"),
        ]
        config.write_text(
            "\n".join(
                f'[[hooks.{ev}]]\n{m}command = "{cmd}"\ntimeout_secs = 5\n' for ev, m, cmd in blocks
            ),
            encoding="utf-8",
        )
        with patch("neural_memory.cli.setup.Path.home", return_value=tmp_path):
            assert setup_hooks_codex() == "repaired"
            assert setup_hooks_codex() == "exists"
        parsed = tomllib.loads(config.read_text(encoding="utf-8"))
        assert all("hooks" in parsed["hooks"][ev][0] for ev, _, _ in blocks)
