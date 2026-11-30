"""Output-side secret masking: detection of prose secrets and payload redaction."""

from __future__ import annotations

import json
import os
from io import StringIO
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest

from neural_memory.hooks.session_start import _emit_context
from neural_memory.safety.sensitive import check_sensitive_content, redact_payload, redact_text

# ── Provider-prefixed key detection (root cause of the leak) ──────


@pytest.mark.parametrize(
    "text",
    [
        "API key for staging is sk-test-not-real-1234 (do not commit).",
        "use sk-proj-AbCdEf0123456789xyz for the eval runner",
        "stripe " + "sk_" + "live_51HxAbCdEfGh012345 in prod",
        "token " + "gh" + "p_abcdefghijklmnopqrstuvwxyz0123456789 expired",
        "slack bot " + "xo" + "xb-1234567890-abcdefghij works",
        "maps key " + "AI" + "zaSyA1234567890abcdefghijklmnopqrstuv",
        "found " + "AK" + "IAIOSFODNN7EXAMPLE in the logs",
        "curl -H 'Authorization: Bearer abcdefghijklmnopqrstuvwxyz123'",
    ],
)
def test_prose_secrets_are_detected_high_severity(text: str) -> None:
    matches = check_sensitive_content(text, min_severity=3)
    assert matches, text


@pytest.mark.parametrize(
    "text",
    [
        "We use sk-learn and scikit-learn for the baseline model",
        "pip install sk-video",
        "fiber 3c6da839-c34e-4574-ba1f-bb8ebfe0cfbb was merged",
        "The bearer of bad news was the CI job",
        "Decided to use Caddy instead of Nginx for automatic HTTPS",
    ],
)
def test_ordinary_text_is_not_flagged(text: str) -> None:
    assert check_sensitive_content(text, min_severity=3) == []


def test_redact_text_keeps_surrounding_words() -> None:
    out = redact_text("API key for staging is sk-test-not-real-1234 (do not commit).")
    assert out == "API key for staging is [REDACTED] (do not commit)."


def test_redact_payload_is_recursive_and_pure() -> None:
    payload: dict[str, Any] = {
        "answer": "key sk-test-not-real-1234",
        "memories": [{"content": "gh" + "p_abcdefghijklmnopqrstuvwxyz0123456789"}, 3, None],
        "tuple": ("xo" + "xb-1234567890-abcdefghij",),
        "sk-test-not-real-1234": "keys are not rewritten",
    }
    snapshot = json.dumps(payload, default=list)

    out = redact_payload(payload)

    assert json.dumps(payload, default=list) == snapshot  # input untouched
    assert out["answer"] == "key [REDACTED]"
    assert out["memories"][0]["content"] == "[REDACTED]"
    assert out["memories"][1:] == [3, None]
    assert out["tuple"] == ("[REDACTED]",)
    assert "sk-test-not-real-1234" in out
    json.dumps(out, default=list)  # still serialisable


def test_redact_respects_min_severity() -> None:
    # Long hex is severity 1: kept at the default threshold, masked at 1.
    text = "digest " + "a" * 64
    assert redact_text(text) == text
    assert "[REDACTED]" in redact_text(text, min_severity=1)


# ── Session-start hook ────────────────────────────────────────────


def test_session_start_hook_masks_surface(tmp_path: Path) -> None:
    buf = StringIO()
    with patch.dict(os.environ, {"NEURALMEMORY_DIR": str(tmp_path)}), patch("sys.stdout", buf):
        _emit_context("! API key for staging is sk-test-not-real-1234", 10_000)
    message = json.loads(buf.getvalue())["hookSpecificOutput"]["additionalContext"]
    assert "sk-test-not-real-1234" not in message
    assert "[REDACTED]" in message


def test_session_start_hook_respects_opt_out(tmp_path: Path) -> None:
    (tmp_path / "config.toml").write_text("[safety]\nredact_output = false\n")
    buf = StringIO()
    with patch.dict(os.environ, {"NEURALMEMORY_DIR": str(tmp_path)}), patch("sys.stdout", buf):
        _emit_context("key sk-test-not-real-1234", 10_000)
    assert (
        "sk-test-not-real-1234"
        in json.loads(buf.getvalue())["hookSpecificOutput"]["additionalContext"]
    )
