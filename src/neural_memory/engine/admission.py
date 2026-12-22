"""Write-time admission policy: permanent memory vs 24h ephemeral scratch.

Deterministic and zero-LLM. Explicit durable intent always wins; otherwise a
content signal score decides. The policy never rejects a memory - it only
chooses between the permanent store and the ephemeral layer.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from enum import StrEnum
from typing import Any

_DURABLE_TYPES = frozenset(
    {
        "decision",
        "error",
        "instruction",
        "preference",
        "boundary",
        "workflow",
        "insight",
        "reference",
    }
)

_CAUSAL_RE = re.compile(
    r"\b(because|since|so that|caused|root cause|fixed by|leads to|results in|"
    r"vì|nguyên nhân|do đó)\b",
    re.IGNORECASE,
)
_DECISION_RE = re.compile(
    r"\b(chose|chosen|decided|rejected|preferred|instead of|trade-?off|"
    r"quyết định|chọn|thay vì)\b",
    re.IGNORECASE,
)
_INSTRUCTION_RE = re.compile(
    r"\b(always|never|must|should|do not|don't|convention|rule|luôn|không bao giờ|phải)\b",
    re.IGNORECASE,
)
_SPECIFIC_RE = re.compile(r"(?:[A-Za-z]:\\|/[\w.-]+/|\.\w{1,6}\b|v?\d+\.\d+|#\d+|[A-Z]{2,}[_-]\w+)")
_SCRATCH_RE = re.compile(
    r"\b(todo|fixme|debug|temporary|scratch|wip|hack|just testing|tạm thời)\b",
    re.IGNORECASE,
)
_QUESTION_RE = re.compile(r"\?\s*$")

_BASE_SCORE = 0.10
_CAUSAL_BONUS = 0.35
_DECISION_BONUS = 0.35
_INSTRUCTION_BONUS = 0.20
_SPECIFIC_BONUS = 0.20
_SUBSTANTIVE_BONUS = 0.15
_SCRATCH_PENALTY = 0.40
_QUESTION_PENALTY = 0.30
_QUALITY_BONUS = 0.20
_TYPE_BONUS = 0.15
_MIN_SUBSTANTIVE_WORDS = 8


class AdmissionAction(StrEnum):
    """What to do with an incoming memory."""

    ACCEPT = "accept"
    EPHEMERAL = "ephemeral"


@dataclass(frozen=True)
class AdmissionDecision:
    """Outcome of the write-time admission policy."""

    action: AdmissionAction
    score: float
    reasons: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "action": self.action.value,
            "score": round(self.score, 4),
            "reasons": list(self.reasons),
        }


def assess_admission(
    content: str,
    *,
    memory_type: str | None = None,
    explicit_type: bool = False,
    tags: list[str] | None = None,
    context: dict[str, object] | None = None,
    priority: int | None = None,
    tier: str | None = None,
    expires_days: int | None = None,
    quality_score: int | None = None,
    min_score: float = 0.35,
) -> AdmissionDecision:
    """Decide whether a memory is permanent or ephemeral.

    Explicit durable intent (a structured context, a hot/cold tier, or an
    expiry) is always accepted. An explicitly typed durable memory is a scoring
    bonus, not a bypass, because the MCP prompt mandates ``type``. Otherwise the
    content must carry enough signal to be worth keeping; scratch notes,
    acknowledgements and bare questions go ephemeral.
    """
    if not content or not content.strip():
        return AdmissionDecision(action=AdmissionAction.EPHEMERAL, score=0.0, reasons=("empty",))

    explicit = bool(context) or tier in ("hot", "cold") or expires_days is not None
    if explicit:
        return AdmissionDecision(
            action=AdmissionAction.ACCEPT,
            score=1.0,
            reasons=("explicit_durable_intent",),
        )

    text = content.strip()
    reasons: list[str] = []
    score = _BASE_SCORE

    has_causal = _CAUSAL_RE.search(text) is not None
    has_decision = _DECISION_RE.search(text) is not None
    if explicit_type and memory_type in _DURABLE_TYPES:
        # Type is prompt-mandated, so it is evidence, not a bypass.
        score += _TYPE_BONUS
        reasons.append("explicit_type")
    if has_causal:
        score += _CAUSAL_BONUS
        reasons.append("causal")
    if has_decision:
        score += _DECISION_BONUS
        reasons.append("decision")
    if _INSTRUCTION_RE.search(text):
        score += _INSTRUCTION_BONUS
        reasons.append("instruction")
    if _SPECIFIC_RE.search(text):
        score += _SPECIFIC_BONUS
        reasons.append("specific")
    if len(set(text.lower().split())) >= _MIN_SUBSTANTIVE_WORDS:
        score += _SUBSTANTIVE_BONUS
        reasons.append("substantive")
    if _SCRATCH_RE.search(text):
        score -= _SCRATCH_PENALTY
        reasons.append("scratch")
    if _QUESTION_RE.search(text) and not (has_causal or has_decision):
        score -= _QUESTION_PENALTY
        reasons.append("question_only")
    if quality_score is not None:
        bounded = max(0, min(10, quality_score))
        score += _QUALITY_BONUS * (bounded / 10.0)
        reasons.append("quality")

    score = max(0.0, min(1.0, score))
    action = AdmissionAction.ACCEPT if score >= min_score else AdmissionAction.EPHEMERAL
    reasons.append(action.value)
    return AdmissionDecision(action=action, score=score, reasons=tuple(reasons))
