"""The docs changelog is generated from the root CHANGELOG.md, not a hand copy."""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def test_no_hand_copied_docs_changelog() -> None:
    assert not (ROOT / "docs" / "changelog.md").exists()
    assert not (ROOT / "mkdocs.yml").exists()


def test_site_build_reads_root_changelog() -> None:
    script = (ROOT / "website" / "scripts" / "prepare-content.mjs").read_text(encoding="utf-8")
    assert "CHANGELOG.md" in script
    assert "renderChangelog" in script
    assert "EXCLUDE_FILE" in script and '"changelog.md"' in script
    root = (ROOT / "CHANGELOG.md").read_text(encoding="utf-8")
    assert root.count("\n## [") >= 1
