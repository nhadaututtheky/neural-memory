"""Unified memory value: one score for compression, eviction and tier decisions.

Three layers, all deterministic and zero-LLM:

1. ``structural_prior`` - a usable value from metadata alone (pinned, grounded,
   causal, type, priority, salience, access) so decisions work with no feedback.
2. ``utility_posterior`` - a Beta-style update from delivered/used/wasted
   counters. With no feedback it returns the prior unchanged.
3. ``net_value`` - posterior minus a bounded token-cost penalty; the single
   number read at decision points. ``value_per_token`` is the budget ranking.

The old heat/tier scores may still be computed for compatibility, but at a
decision point they are inputs to this module, not competing decisions.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

from neural_memory.utils.timeutils import ensure_naive_utc, utcnow

_HIGH_SIGNAL_TYPES = frozenset({"instruction", "preference", "boundary", "decision"})
_MEDIUM_SIGNAL_TYPES = frozenset({"error", "insight", "workflow", "reference"})
_EPHEMERAL_TYPES = frozenset({"todo", "context"})

_PRIOR_STRENGTH = 6.0
_COST_WEIGHT = 0.15
_COST_REFERENCE_TOKENS = 1000


@dataclass(frozen=True)
class ValueSignals:
    """Inputs to the unified value score."""

    memory_type: str | None = None
    priority: int = 5
    salience: float = 0.0
    access_count: int = 0
    days_since_access: float | None = None
    pinned: bool = False
    grounded: bool = False
    causal_degree: int = 0
    delivered: int = 0
    used: int = 0
    wasted: int = 0
    quality: float | None = None


def structural_prior(signals: ValueSignals) -> float:
    """Value from metadata alone, in [0.05, 0.95].

    This is the deliverable that keeps Phase 3 usable when agents never call
    ``nmem_report_outcome``.
    """
    prior = 0.40
    if signals.pinned or signals.grounded:
        prior += 0.20
    if signals.causal_degree > 0:
        prior += 0.15
    if signals.memory_type in _HIGH_SIGNAL_TYPES:
        prior += 0.12
    elif signals.memory_type in _MEDIUM_SIGNAL_TYPES:
        prior += 0.08
    elif signals.memory_type in _EPHEMERAL_TYPES:
        prior -= 0.10
    prior += 0.10 * max(0.0, min(1.0, signals.salience))
    prior += 0.10 * (max(0, min(10, signals.priority)) / 10.0)
    prior += 0.05 * (max(0, min(10, signals.access_count)) / 10.0)
    if signals.quality is not None:
        prior += 0.08 * (max(0.0, min(10.0, signals.quality)) / 10.0)
    if (
        signals.days_since_access is not None
        and signals.days_since_access > 30
        and signals.access_count == 0
    ):
        prior -= 0.15
    return max(0.05, min(0.95, prior))


def utility_posterior(signals: ValueSignals, *, prior: float | None = None) -> float:
    """Beta-style posterior mean of usefulness.

    ``used`` is evidence for, ``wasted`` is evidence against. ``delivered``
    without an outcome stays neutral (no implicit punishment). With no
    feedback this equals the prior.
    """
    base = structural_prior(signals) if prior is None else max(0.0, min(1.0, prior))
    used = max(0, signals.used)
    wasted = max(0, signals.wasted)
    return (base * _PRIOR_STRENGTH + used) / (_PRIOR_STRENGTH + used + wasted)


def confidence_width(signals: ValueSignals, *, prior: float | None = None) -> float:
    """Width of the credible interval; shrinks as feedback accumulates."""
    p = utility_posterior(signals, prior=prior)
    n = max(0, signals.used) + max(0, signals.wasted) + _PRIOR_STRENGTH + 1
    return math.sqrt(max(0.0, p * (1.0 - p)) / n)


def net_value(signals: ValueSignals, *, token_cost: int = 0) -> float:
    """One decision score in [0, 1]: posterior value minus carrying cost."""
    value = utility_posterior(signals)
    cost = math.log1p(max(0, token_cost)) / math.log1p(_COST_REFERENCE_TOKENS)
    return max(0.0, min(1.0, value - _COST_WEIGHT * cost))


def value_per_token(value: float, tokens: int) -> float:
    """Value per 1K tokens for budget ranking (sanitized)."""
    if not math.isfinite(value):
        return 0.0
    return max(0.0, value) / max(1, min(int(tokens), 1_000_000)) * 1000.0


def signals_from_fiber(fiber: Any) -> ValueSignals:
    """Build signals from a Fiber without touching storage."""
    metadata = getattr(fiber, "metadata", {}) or {}

    def _int(key: str, default: int = 0) -> int:
        raw = metadata.get(key, default)
        if isinstance(raw, bool) or not isinstance(raw, (int, float)):
            return default
        if not math.isfinite(raw):
            return default
        return max(0, min(int(raw), 1_000_000))

    def _float(key: str) -> float | None:
        raw = metadata.get(key)
        if isinstance(raw, bool) or not isinstance(raw, (int, float)):
            return None
        if not math.isfinite(raw):
            return None
        return float(raw)

    last_seen = getattr(fiber, "last_conducted", None) or getattr(fiber, "created_at", None)
    days_since_access = (
        (utcnow() - ensure_naive_utc(last_seen)).total_seconds() / 86400.0
        if last_seen is not None
        else None
    )
    memory_type = metadata.get("type")
    return ValueSignals(
        memory_type=memory_type if isinstance(memory_type, str) else None,
        priority=_int("priority", 5),
        salience=float(getattr(fiber, "salience", 0.0) or 0.0),
        access_count=int(getattr(fiber, "frequency", 0) or 0),
        days_since_access=days_since_access,
        pinned=bool(getattr(fiber, "pinned", False)),
        grounded=bool(metadata.get("_grounded", False)),
        causal_degree=_int("_causal_degree"),
        delivered=_int("_delivered"),
        used=_int("_used"),
        wasted=_int("_wasted"),
        quality=_float("_quality_score"),
    )


def fiber_value(fiber: Any, *, token_cost: int = 0) -> float:
    """Net value of a fiber from its own fields and metadata."""
    return net_value(signals_from_fiber(fiber), token_cost=token_cost)


def record_outcome(metadata: dict[str, Any], *, success: bool) -> dict[str, Any]:
    """Return a copy of metadata with the additive used/wasted counters bumped.

    Never removes existing keys; a failure is evidence against usefulness,
    not an implicit deletion.
    """
    updated = dict(metadata)
    if success:
        updated["_used"] = _counter(updated.get("_used")) + 1
    else:
        updated["_wasted"] = _counter(updated.get("_wasted")) + 1
    return updated


def _counter(value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return 0
    if not math.isfinite(value):
        return 0
    return max(0, min(int(value), 1_000_000))
