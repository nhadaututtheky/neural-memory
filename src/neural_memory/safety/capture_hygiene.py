"""Capture hygiene — strip harness/tool noise before memory detection.

Gate 0 in the capture pipeline (before input_firewall and pattern detection).
Keeps human intent and curated conclusions; rejects fully synthetic dumps.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass

from neural_memory.utils.metrics import record_encoding_rejection

# Max cleaned content length returned to callers
_MAX_CLEAN_CHARS = 20_000

# Block markers that wrap agent harness / tool output
_WRAPPER_BLOCK_RE = re.compile(
    r"```(?:json|xml|html|tool|output|result|console|bash|shell|log)?\s*\n"
    r"[\s\S]*?```",
    re.IGNORECASE,
)

_SYSTEM_REMINDER_RE = re.compile(
    r"(?:^|\n)\s*(?:system\s*reminder|system\s*prompt|internal\s*prompt|"
    r"<\s*system(?:-reminder)?\s*>[\s\S]*?<\s*/\s*system(?:-reminder)?\s*>|"
    r"\[SYSTEM\][\s\S]*?(?=\[(?:USER|HUMAN|ASSISTANT)\]|\Z))",
    re.IGNORECASE,
)

_TOOL_RESULT_RE = re.compile(
    r"(?:^|\n)\s*(?:tool\s*result|function\s*response|tool_output|"
    r"<\s*tool_result\s*>[\s\S]*?<\s*/\s*tool_result\s*>|"
    r"\[Tool\s*(?:Result|Output|Response)\][\s\S]*?(?=\n\[|\Z))",
    re.IGNORECASE,
)

_HARNESS_DUMP_RE = re.compile(
    r"(?:^|\n)\s*(?:file\s*dump|harness\s*output|raw\s*stdout|"
    r"command\s*output\s*:|"
    r"={3,}\s*(?:BEGIN|END)\s+(?:DUMP|OUTPUT|LOG)\s*={3,})",
    re.IGNORECASE,
)

_REPEATED_WRAPPER_RE = re.compile(
    r"(?:\[(?:USER|ASSISTANT|SYSTEM|HUMAN|BOT)\]\s*){3,}",
    re.IGNORECASE,
)

# Lines that are pure structural noise
_NOISE_LINE_RE = re.compile(
    r"^\s*(?:\[global\]\s*)?(?:"
    r"#{1,6}\s*(?:Relevant Memories|Related Information|Neural Memory)\b.*"
    r"|-\s*\[(?:concept|entity|decision|error|preference|insight|memory|fact|"
    r"workflow|instruction|pattern)\]\s.*"
    r"|\[NeuralMemory\s*[\u2014\u2013\-].*\]"
    r"|\[src=.*?conf=.*?\]"
    r"|tokens?\s*used\s*[:=]\s*\d+"
    r"|neurons?\s*activated\s*[:=]\s*\d+"
    r")\s*$",
    re.IGNORECASE | re.MULTILINE,
)

# Provenance tag the recall formatter appends to every rendered memory, e.g.
# ``[src=mcp_tool · 2026-11-21 · conf=0.50]``. Matched anywhere in a line, in
# its JSON-escaped form (``\u00b7``), and when truncated before the ``]``.
_PROVENANCE_TAG_RE = re.compile(r"[ \t]*\[src=[^\]\n]*(?:\]|$)", re.MULTILINE)

_MIN_HUMAN_CHARS = 20

# ─── Encoding damage detection ──────────────────────────────────────────────
# Content piped through a mis-encoded shell reaches storage silently damaged:
# PowerShell 5.1 defaults $OutputEncoding to ASCII, so non-ASCII collapses to
# "?". These thresholds keep the check from firing on legitimate "?" usage
# such as the C#/JS null-coalescing operator or optional chaining.
_MIN_QUESTION_LEN = 8
_MAX_QUESTION_RATIO = 0.3

# Two or more consecutive literal escapes indicate undecoded \uXXXX text
_LITERAL_UNICODE_ESCAPE_RE = re.compile(r"(?:\\u[0-9a-fA-F]{4}){2,}")
_REPLACEMENT_CHAR_RE = re.compile("\ufffd")


@dataclass(frozen=True)
class CaptureDecision:
    """Result of capture hygiene cleaning.

    Attributes:
        content: Cleaned text (empty when rejected).
        accepted: Whether content is suitable for detection/persistence.
        reason: Machine-readable reason code.
        source: Capture source label (passive, explicit, hook, etc.).
    """

    content: str
    accepted: bool
    reason: str
    source: str


def strip_provenance_markers(text: str) -> str:
    """Remove Neural Memory's own ``[src=… · conf=…]`` provenance tags.

    These tags only ever appear in text the server rendered itself, so text
    carrying them is an echo of stored memories, never new information.
    """
    return _PROVENANCE_TAG_RE.sub("", text)


def _is_json_envelope(text: str) -> bool:
    """Return True when ``text`` is a serialized JSON object or array.

    Tool results reach capture as ``json.dumps`` output: one line, with the
    rendered markdown escaped inside string values, so the line-based noise
    filters below cannot see it. A whole JSON document is never human intent.
    """
    stripped = text.strip()
    if not stripped or stripped[0] not in "{[":
        return False
    try:
        parsed = json.loads(stripped)
    except ValueError:
        return False
    return isinstance(parsed, (dict, list))


def clean_capture_input(raw: str, source: str = "passive") -> CaptureDecision:
    """Clean raw capture input and decide whether to accept it.

    Args:
        raw: Raw text from hooks, passive capture, or explicit remember.
        source: Origin label (``passive``, ``explicit``, ``hook``, ``tool``).

    Returns:
        ``CaptureDecision`` with cleaned content or a rejection reason.
    """
    if raw is None:
        return CaptureDecision(content="", accepted=False, reason="empty_input", source=source)

    text = str(raw)
    if not text.strip():
        return CaptureDecision(content="", accepted=False, reason="empty_input", source=source)

    original_len = len(text)

    # Reject serialized tool envelopes (e.g. a recall result as JSON)
    if _is_json_envelope(text):
        return CaptureDecision(content="", accepted=False, reason="json_envelope", source=source)

    # Strip fenced tool/output blocks
    text = _WRAPPER_BLOCK_RE.sub("\n", text)
    # Strip system reminders / internal prompts
    text = _SYSTEM_REMINDER_RE.sub("\n", text)
    # Strip tool result wrappers
    text = _TOOL_RESULT_RE.sub("\n", text)
    # Strip harness dump markers (keep surrounding human text)
    text = _HARNESS_DUMP_RE.sub("\n", text)
    # Collapse repeated role wrappers
    text = _REPEATED_WRAPPER_RE.sub("\n", text)
    # Drop Neural Memory self-echo lines
    text = _NOISE_LINE_RE.sub("", text)
    # Drop inline provenance tags left on otherwise human lines
    text = strip_provenance_markers(text)

    # Normalize whitespace
    text = re.sub(r"[ \t]+\n", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = text.strip()

    if len(text) > _MAX_CLEAN_CHARS:
        text = text[:_MAX_CLEAN_CHARS].rstrip()

    if not text or len(text) < _MIN_HUMAN_CHARS:
        # Fully stripped → synthetic/noise only
        if original_len >= _MIN_HUMAN_CHARS:
            return CaptureDecision(
                content="",
                accepted=False,
                reason="synthetic_noise",
                source=source,
            )
        return CaptureDecision(content="", accepted=False, reason="too_short", source=source)

    # High ratio of stripping may still leave junk — check remaining signal
    remaining_ratio = len(text) / max(original_len, 1)
    if remaining_ratio < 0.05 and original_len > 500:
        return CaptureDecision(
            content="",
            accepted=False,
            reason="mostly_noise",
            source=source,
        )

    return CaptureDecision(
        content=text,
        accepted=True,
        reason="ok",
        source=source,
    )


def _inspect_encoding_damage(text: str) -> tuple[str, str] | None:
    """Return ``(damage_type, reason)`` when ``text`` looks encoding-damaged."""
    if _REPLACEMENT_CHAR_RE.search(text):
        return (
            "replacement_char",
            "content contains U+FFFD replacement characters",
        )

    if _LITERAL_UNICODE_ESCAPE_RE.search(text):
        return (
            "unicode_escape",
            "content contains literal \\uXXXX escapes that were never decoded",
        )

    stripped = text.strip()
    if len(stripped) >= _MIN_QUESTION_LEN:
        # Optional chaining (a?.b?.c) is legitimate TypeScript/JavaScript, not
        # damage: each "?." pair contributes a question mark every three
        # characters, so a long chain alone can cross the ratio threshold.
        # Count only question marks that do not introduce a property access.
        suspicious = stripped.replace("?.", "")
        ratio = suspicious.count("?") / len(stripped)
        if ratio >= _MAX_QUESTION_RATIO:
            return (
                "question_mark_flood",
                (
                    f"{ratio:.0%} of the content is '?' — this usually means the text "
                    "was collapsed by a non-UTF-8 shell pipe (on Windows, PowerShell "
                    "defaults $OutputEncoding to ASCII)"
                ),
            )
    return None


def detect_encoding_damage(text: str) -> str | None:
    """Detect content damaged by a mis-encoded shell before it is persisted.

    Damage happens upstream of the encoder — the bytes have already been
    replaced by the time Python sees them — so the only defence is to refuse
    the write and tell the user how to inject text safely.

    Args:
        text: Candidate content, already whitespace-trimmed by the caller.

    Returns:
        A human-readable reason when damage is detected, otherwise ``None``.
    """
    found = _inspect_encoding_damage(text)
    if found is None:
        return None
    return found[1]


def encoding_rejection(text: str, *, command: str, force: bool) -> str | None:
    """Return the reason to refuse ``text``, and count that refusal.

    ``force`` stores the text and does not count as a rejection. ``command``
    is kept to ``remember``, ``forget``, or ``list`` when it is recorded.
    """
    found = _inspect_encoding_damage(text)
    if found is None or force:
        return None
    damage_type, reason = found
    record_encoding_rejection(command, damage_type)
    return reason
