"""The docs changelog page is generated from the root CHANGELOG.md.

The generator lives in the Astro site build (`website/scripts/prepare-content.mjs`).
There is no MkDocs hook and no checked-in copy under docs/. The rewrite itself
is one substitution; this test applies that same substitution and checks the
build script still contains it, without spawning a process.
"""

from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
_DOCS_LINK = re.compile(r"\]\(docs/")
_JS_REWRITE = 'replace(/\\]\\(docs\\//g, "](")'


def _render(text: str) -> str:
    return _DOCS_LINK.sub("](", text)


def test_render_rewrites_repo_root_docs_links() -> None:
    out = _render("see [setup](docs/guides/clients.md) and [site](https://x.dev/docs/a)")
    assert "(guides/clients.md)" in out
    assert "https://x.dev/docs/a" in out  # absolute URLs untouched


def test_render_keeps_every_release_of_the_root_changelog() -> None:
    root = (ROOT / "CHANGELOG.md").read_text(encoding="utf-8")
    out = _render(root)
    assert out.count("\n## [") == root.count("\n## [")


def test_site_build_uses_the_same_rewrite() -> None:
    generator = (ROOT / "website" / "scripts" / "prepare-content.mjs").read_text(encoding="utf-8")
    assert _JS_REWRITE in generator


def test_no_stale_hand_copied_docs_changelog() -> None:
    """A checked-in docs/changelog.md would drift again (it once stopped at 4.48.0)."""
    assert not (ROOT / "docs" / "changelog.md").exists()
    assert not (ROOT / "mkdocs.yml").exists()
    assert not (ROOT / "mkdocs_hooks" / "changelog.py").exists()
    generator = (ROOT / "website" / "scripts" / "prepare-content.mjs").read_text(encoding="utf-8")
    assert "CHANGELOG.md" in generator
    assert "renderChangelog" in generator
