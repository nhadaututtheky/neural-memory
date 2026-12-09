"""MkDocs hook: publish the root ``CHANGELOG.md`` as the docs ``changelog.md`` page.

``CHANGELOG.md`` is the single source of truth. The docs site used to carry its
own hand-copied ``docs/changelog.md`` that silently fell behind (it stopped at
4.48.0). Generating the page at build time means there is nothing to keep in
sync: every release entry shows up on the site as soon as it is in the root file.

The page is added as ``changelog.md`` (the nav entry and every existing link keep
working). Links written for the repo root (``docs/guides/x.md``) are rewritten to
be relative to the docs directory so ``mkdocs build --strict`` stays green.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

_PAGE = "changelog.md"
# Markdown links that point into docs/ from the repo root: [x](docs/guides/a.md)
_DOCS_LINK = re.compile(r"\]\(docs/")


def render(root_changelog: str) -> str:
    """Return the docs-site version of the root changelog text."""
    return _DOCS_LINK.sub("](", root_changelog)


def on_files(files: Any, config: Any) -> Any:
    from mkdocs.structure.files import File

    source = Path(config["config_file_path"]).resolve().parent / "CHANGELOG.md"
    content = render(source.read_text(encoding="utf-8"))

    existing = files.get_file_from_path(_PAGE)
    if existing is not None:  # a stale hand-copied file must never shadow the real one
        files.remove(existing)
    files.append(File.generated(config, _PAGE, content=content))
    return files
