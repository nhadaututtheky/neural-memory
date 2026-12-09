"""The docs site's changelog page is generated from the root CHANGELOG.md."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from types import ModuleType

ROOT = Path(__file__).resolve().parents[2]


def _load_hook() -> ModuleType:
    spec = importlib.util.spec_from_file_location(
        "nm_changelog_hook", ROOT / "mkdocs_hooks" / "changelog.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_render_rewrites_repo_root_docs_links() -> None:
    hook = _load_hook()
    out = hook.render("see [setup](docs/guides/clients.md) and [site](https://x.dev/docs/a)")
    assert "(guides/clients.md)" in out
    assert "https://x.dev/docs/a" in out  # absolute URLs untouched


def test_render_keeps_every_release_of_the_root_changelog() -> None:
    hook = _load_hook()
    root = (ROOT / "CHANGELOG.md").read_text(encoding="utf-8")
    out = hook.render(root)
    assert out.count("\n## [") == root.count("\n## [")


def test_no_stale_hand_copied_docs_changelog() -> None:
    """A checked-in docs/changelog.md would drift again (it once stopped at 4.48.0)."""
    assert not (ROOT / "docs" / "changelog.md").exists()
    assert "mkdocs_hooks/changelog.py" in (ROOT / "mkdocs.yml").read_text(encoding="utf-8")
