"""docs/guides/clients.md must match the client registry."""

from __future__ import annotations

import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def test_client_docs_up_to_date() -> None:
    spec = importlib.util.spec_from_file_location(
        "gen_client_docs", ROOT / "scripts" / "gen_client_docs.py"
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    current = (ROOT / "docs" / "guides" / "clients.md").read_text(encoding="utf-8")
    assert current == mod.render(), "Regenerate with: python scripts/gen_client_docs.py"
