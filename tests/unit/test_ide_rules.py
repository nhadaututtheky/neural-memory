"""Tests for IDE rules generator."""

from __future__ import annotations

from pathlib import Path

from neural_memory.cli.ide_rules import (
    IDE_TARGETS,
    SECTION_END,
    SECTION_START,
    _get_codex_rules_content,
    _get_rules_content,
    generate_rules_file,
)


class TestGetRulesContent:
    """Tests for rules content generation."""

    def test_content_not_empty(self) -> None:
        content = _get_rules_content()
        assert len(content) > 100

    def test_content_has_recall_instruction(self) -> None:
        content = _get_rules_content()
        assert "nmem_recall" in content

    def test_content_has_remember_instruction(self) -> None:
        content = _get_rules_content()
        assert "nmem_remember" in content

    def test_content_has_quality_tips(self) -> None:
        content = _get_rules_content()
        assert "quality" in content.lower()

    def test_content_has_context_dict(self) -> None:
        content = _get_rules_content()
        assert "context" in content

    def test_content_has_memory_types(self) -> None:
        content = _get_rules_content()
        for mem_type in ["decision", "error", "insight", "workflow"]:
            assert mem_type in content


class TestIdeTargets:
    """Tests for IDE target configuration."""

    def test_all_targets_have_required_keys(self) -> None:
        for ide, info in IDE_TARGETS.items():
            assert "file" in info, f"{ide} missing 'file'"
            assert "name" in info, f"{ide} missing 'name'"
            assert "description" in info, f"{ide} missing 'description'"

    def test_known_ides_present(self) -> None:
        assert "cursor" in IDE_TARGETS
        assert "windsurf" in IDE_TARGETS
        assert "cline" in IDE_TARGETS
        assert "gemini" in IDE_TARGETS
        assert "codex" in IDE_TARGETS
        assert "agents" in IDE_TARGETS

    def test_file_names_correct(self) -> None:
        assert IDE_TARGETS["cursor"]["file"] == ".cursor/rules/neural-memory.mdc"
        assert IDE_TARGETS["windsurf"]["file"] == ".windsurf/rules/neural-memory.md"
        assert IDE_TARGETS["cline"]["file"] == ".clinerules/neural-memory.md"
        assert IDE_TARGETS["kiro"]["file"] == ".kiro/steering/neural-memory.md"
        assert IDE_TARGETS["copilot"]["file"] == ".github/copilot-instructions.md"
        assert IDE_TARGETS["gemini"]["file"] == "GEMINI.md"
        assert IDE_TARGETS["agents"]["file"] == "AGENTS.md"
        # Codex reads AGENTS.md; codex.md is not loaded by current Codex CLI.
        assert IDE_TARGETS["codex"]["file"] == "AGENTS.md"


class TestGenerateRulesFile:
    """Tests for generate_rules_file()."""

    def test_creates_file(self, tmp_path: Path) -> None:
        status = generate_rules_file(tmp_path, "cursor")
        assert status == "created"
        path = tmp_path / ".cursor" / "rules" / "neural-memory.mdc"
        content = path.read_text(encoding="utf-8")
        assert content.startswith("---\n")
        assert "alwaysApply: true" in content
        assert "nmem_recall" in content
        assert "nmem_remember" in content

    def test_kiro_steering_frontmatter(self, tmp_path: Path) -> None:
        generate_rules_file(tmp_path, "kiro")
        content = (tmp_path / ".kiro" / "steering" / "neural-memory.md").read_text()
        assert content.startswith("---\ninclusion: always\n---")

    def test_exists_without_force(self, tmp_path: Path) -> None:
        path = tmp_path / ".cursor" / "rules" / "neural-memory.mdc"
        path.parent.mkdir(parents=True)
        path.write_text("existing", encoding="utf-8")
        assert generate_rules_file(tmp_path, "cursor") == "exists"
        assert path.read_text(encoding="utf-8") == "existing"

    def test_force_overwrites(self, tmp_path: Path) -> None:
        path = tmp_path / ".cursor" / "rules" / "neural-memory.mdc"
        path.parent.mkdir(parents=True)
        path.write_text("old", encoding="utf-8")
        assert generate_rules_file(tmp_path, "cursor", force=True) == "created"
        assert path.read_text(encoding="utf-8") != "old"

    def test_unknown_ide(self, tmp_path: Path) -> None:
        assert generate_rules_file(tmp_path, "vscode") == "unknown"

    def test_all_ides_generate(self, tmp_path: Path) -> None:
        for ide, info in IDE_TARGETS.items():
            status = generate_rules_file(tmp_path, ide)
            assert status in ("created", "exists"), f"Failed for {ide}"
            assert (tmp_path / info["file"]).exists(), f"File missing for {ide}"

    def test_shared_file_gets_appended_section(self, tmp_path: Path) -> None:
        """AGENTS.md usually exists already — keep the user's content."""
        agents = tmp_path / "AGENTS.md"
        agents.write_text("# My project\n\nRun make test.\n", encoding="utf-8")
        assert generate_rules_file(tmp_path, "agents") == "appended"
        text = agents.read_text(encoding="utf-8")
        assert text.startswith("# My project\n\nRun make test.\n")
        assert SECTION_START in text and SECTION_END in text
        # Idempotent: a second run doesn't duplicate the section
        assert generate_rules_file(tmp_path, "agents") == "exists"
        assert agents.read_text(encoding="utf-8").count(SECTION_START) == 1

    def test_force_refreshes_only_the_section(self, tmp_path: Path) -> None:
        agents = tmp_path / "AGENTS.md"
        agents.write_text(
            f"intro\n\n{SECTION_START}\nold rules\n{SECTION_END}\n\noutro\n", encoding="utf-8"
        )
        assert generate_rules_file(tmp_path, "agents", force=True) == "updated"
        text = agents.read_text(encoding="utf-8")
        assert "old rules" not in text
        assert text.startswith("intro\n") and text.rstrip().endswith("outro")
        assert "nmem_recall" in text

    def test_legacy_clinerules_file_is_appended(self, tmp_path: Path) -> None:
        (tmp_path / ".clinerules").write_text("be nice\n", encoding="utf-8")
        assert generate_rules_file(tmp_path, "cline") == "appended"
        assert "nmem_recall" in (tmp_path / ".clinerules").read_text(encoding="utf-8")

    def test_codex_shares_agents_md_content(self) -> None:
        assert _get_codex_rules_content() == _get_rules_content()

    def test_instructions_use_valid_nmem_auto_params(self) -> None:
        """nmem_auto takes `text`, not `summary` (the schema has no summary field)."""
        content = _get_rules_content()
        assert 'nmem_auto(action="process", text=' in content
        assert "summary=" not in content

    def test_immutability_of_targets(self, tmp_path: Path) -> None:
        import copy

        original = copy.deepcopy(IDE_TARGETS)
        generate_rules_file(tmp_path, "cursor")
        assert original == IDE_TARGETS
