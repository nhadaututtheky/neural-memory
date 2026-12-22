"""Rule distillation from recurring evidence (Phase 7).

Deterministic and zero-LLM:

- mine candidates by grouping durable memories that share a tag;
- accept a candidate only when its label beats the baseline on a held-out
  split (strict gain, no external target numbers);
- store accepted rules as ordinary memories with ``_rule`` metadata;
- decay unreinforced rules every pass and drop them below a floor.

Distillation is opt-in at the consolidation layer; this module is pure policy.
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import datetime
from typing import TYPE_CHECKING, Any

from neural_memory.utils.timeutils import ensure_naive_utc, utcnow

if TYPE_CHECKING:
    from neural_memory.core.fiber import Fiber
    from neural_memory.core.memory_types import TypedMemory

MAX_ADVICE_CHARS = 200
MAX_SUPPORT = 1_000_000
MAX_CANDIDATES = 100
_RULE_KEY = "_rule"
_DEFAULT_LABEL = "context"


@dataclass(frozen=True)
class RuleCandidate:
    """A mined pattern that may become a rule."""

    topic: str
    tags: frozenset[str]
    label: str
    advice: str
    support_ids: tuple[str, ...]
    held_out_ids: tuple[str, ...]


@dataclass(frozen=True)
class Rule:
    """A stored rule read back from a fiber."""

    fiber_id: str
    topic: str
    advice: str
    support: int
    accuracy: float
    strength: float
    last_reinforced_at: datetime


def _clamp_int(value: Any, high: int) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return 0
    if not math.isfinite(value):
        return 0
    return max(0, min(int(value), high))


def _clamp_float(value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return 0.0
    if not math.isfinite(value):
        return 0.0
    return max(0.0, min(float(value), 1.0))


def _as_datetime(value: Any) -> datetime | None:
    if isinstance(value, datetime):
        return ensure_naive_utc(value)
    if isinstance(value, str) and value:
        try:
            return ensure_naive_utc(datetime.fromisoformat(value))
        except ValueError:
            return None
    return None


def _label_of(typed: TypedMemory | None) -> str:
    if typed is None:
        return ""
    memory_type = getattr(typed, "memory_type", None)
    return memory_type.value if memory_type is not None else ""


def _flag(metadata: dict[str, Any], key: str) -> bool:
    """Read a boolean-ish metadata flag without trusting its type."""
    value = metadata.get(key)
    if value is True:
        return True
    if isinstance(value, str):
        return value.strip().lower() in ("true", "1", "yes")
    if isinstance(value, int) and not isinstance(value, bool):
        return value != 0
    return False


def mine_rule_candidates(
    fibers: Sequence[Fiber],
    typed_by_fiber: Mapping[str, TypedMemory],
    *,
    min_support: int = 3,
    max_candidates: int = 20,
) -> tuple[RuleCandidate, ...]:
    """Group durable memories by shared tag and emit bounded candidates.

    The label comes from the support split only (never the held-out split), and
    ``min_support`` counts support examples, not total members. The split is
    deterministic: the last quarter of the sorted ids is held out (at least one,
    at most half).
    """
    bounded_support = max(1, min(int(min_support), MAX_SUPPORT))
    bounded_max = max(0, min(int(max_candidates), MAX_CANDIDATES))
    if bounded_max == 0:
        return ()

    groups: dict[str, list[tuple[str, TypedMemory]]] = {}
    for fiber in fibers:
        typed = typed_by_fiber.get(fiber.id)
        if typed is None:
            continue
        for tag in sorted(fiber.tags):
            if tag:
                groups.setdefault(tag, []).append((fiber.id, typed))

    candidates: list[RuleCandidate] = []
    for topic, members in groups.items():
        if len(members) < 2:
            continue
        members.sort(key=lambda pair: pair[0])
        ids = [fiber_id for fiber_id, _ in members]
        held_out_count = max(1, min(len(ids) // 4, len(ids) // 2))
        held_out_ids = tuple(ids[-held_out_count:])
        support_ids = tuple(ids[:-held_out_count])
        if len(support_ids) < bounded_support:
            continue
        support_set = set(support_ids)
        support_typed = [typed for fiber_id, typed in members if fiber_id in support_set]
        labels = Counter(_label_of(typed) for typed in support_typed)
        label = min(labels.items(), key=lambda pair: (-pair[1], pair[0]))[0] or _DEFAULT_LABEL
        advice = (
            f"When a memory is tagged '{topic}', treat it as {label}: "
            "check the supporting evidence before acting."
        )[:MAX_ADVICE_CHARS]
        candidates.append(
            RuleCandidate(
                topic=topic,
                tags=frozenset({topic}),
                label=label,
                advice=advice,
                support_ids=support_ids,
                held_out_ids=held_out_ids,
            )
        )

    candidates.sort(key=lambda c: (-len(c.support_ids), c.topic))
    return tuple(candidates[:bounded_max])


def baseline_label(typed_by_fiber: Mapping[str, TypedMemory]) -> str:
    """Majority label over the whole dataset: the no-rule predictor."""
    labels = Counter(_label_of(typed) for typed in typed_by_fiber.values())
    labels.pop("", None)
    if not labels:
        return _DEFAULT_LABEL
    return min(labels.items(), key=lambda pair: (-pair[1], pair[0]))[0]


def held_out_accuracy(
    candidate: RuleCandidate,
    typed_by_fiber: Mapping[str, TypedMemory],
    *,
    baseline_label: str,
) -> tuple[float, float]:
    """Return (no-rule accuracy, rule accuracy) on the held-out set.

    The baseline is the global majority label, evaluated on the held-out set.
    Using the held-out majority instead would peek at the test labels and
    make every homogeneous held-out split unbeatably perfect.
    """
    held = [typed_by_fiber[fid] for fid in candidate.held_out_ids if fid in typed_by_fiber]
    if not held:
        return 0.0, 0.0
    baseline_correct = sum(1 for typed in held if _label_of(typed) == baseline_label)
    rule_correct = sum(1 for typed in held if _label_of(typed) == candidate.label)
    return baseline_correct / len(held), rule_correct / len(held)


def accept_candidate(
    candidate: RuleCandidate,
    *,
    baseline: float,
    held_out: float,
    min_gain: float = 0.0,
) -> bool:
    """Accept only with a non-empty held-out split and a strict accuracy gain."""
    if not candidate.held_out_ids:
        return False
    gain = max(0.0, min(float(min_gain), 1.0))
    return held_out > baseline and held_out >= baseline + gain


def rule_from_fiber(fiber: Fiber) -> Rule | None:
    """Read a rule from fiber metadata; malformed or expired rules return None."""
    metadata = fiber.metadata if isinstance(fiber.metadata, dict) else {}
    if _flag(metadata, "_rule_expired"):
        return None
    raw = metadata.get(_RULE_KEY)
    if not isinstance(raw, dict):
        return None
    topic = raw.get("topic")
    advice = raw.get("advice")
    if not isinstance(topic, str) or not topic.strip():
        return None
    if not isinstance(advice, str) or not advice.strip():
        return None
    reinforced = _as_datetime(raw.get("last_reinforced_at"))
    if reinforced is None:
        created = getattr(fiber, "created_at", None)
        reinforced = ensure_naive_utc(created) if isinstance(created, datetime) else utcnow()
    return Rule(
        fiber_id=fiber.id,
        topic=topic[:MAX_ADVICE_CHARS],
        advice=advice[:MAX_ADVICE_CHARS],
        support=_clamp_int(raw.get("support"), MAX_SUPPORT),
        accuracy=_clamp_float(raw.get("accuracy")),
        strength=_clamp_float(raw.get("strength")),
        last_reinforced_at=reinforced,
    )


def rule_metadata(rule: Rule) -> dict[str, Any]:
    """Bounded metadata payload for a rule fiber."""
    return {
        "topic": rule.topic[:MAX_ADVICE_CHARS],
        "advice": rule.advice[:MAX_ADVICE_CHARS],
        "support": _clamp_int(rule.support, MAX_SUPPORT),
        "accuracy": _clamp_float(rule.accuracy),
        "strength": _clamp_float(rule.strength),
        "last_reinforced_at": ensure_naive_utc(rule.last_reinforced_at).isoformat(),
    }


def reinforce_rule(rule: Rule, *, reference_time: datetime | None = None) -> Rule:
    """Bump strength and reset the decay clock."""
    ref = ensure_naive_utc(reference_time) if reference_time else utcnow()
    return replace(rule, strength=min(1.0, rule.strength + 0.2), last_reinforced_at=ref)


def decay_rules(
    rules: Sequence[Rule],
    *,
    reference_time: datetime,
    half_life_days: float = 30.0,
    min_strength: float = 0.2,
) -> tuple[Rule, ...]:
    """Exponentially decay each rule and drop it below *min_strength*.

    Future timestamps (clock skew) are clamped to zero age instead of
    strengthening the rule.
    """
    ref = ensure_naive_utc(reference_time)
    half_life = max(0.1, float(half_life_days))
    floor = max(0.0, min(float(min_strength), 1.0))
    kept: list[Rule] = []
    for rule in rules:
        age_days = max(
            0.0, (ref - ensure_naive_utc(rule.last_reinforced_at)).total_seconds() / 86400.0
        )
        decayed = rule.strength * (0.5 ** (age_days / half_life))
        if decayed >= floor:
            kept.append(replace(rule, strength=decayed))
    return tuple(kept)
