"""Opt-in memory budget planner (Phase 6).

Pure policy: rank stored memories by net value per token and decide what to
keep, what to evict and whether an incoming memory is worth admitting. Nothing
here mutates storage; the consolidation strategy executes a plan only when the
budget is explicitly enabled.

The planner is deterministic and zero-LLM. Protected memories (pinned, HOT,
high-value) are never eviction candidates.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import Any

from neural_memory.engine.memory_value import value_per_token

MIN_TOKENS = 0
MAX_TOKENS = 100_000_000
MIN_FIBERS = 0
MAX_FIBERS = 10_000_000


class BudgetReason(StrEnum):
    """Why a budget decision was made."""

    DISABLED = "budget_disabled"
    WITHIN_BUDGET = "within_budget"
    EVICTION_PLAN = "eviction_plan"
    ADMIT_AND_EVICT = "admit_and_evict"
    NO_EVICTABLE_CAPACITY = "no_evictable_capacity"
    INCOMING_BELOW_EVICTION_VALUE = "incoming_below_eviction_value"
    INCOMING_BELOW_MIN_VALUE = "incoming_below_min_value"


@dataclass(frozen=True)
class BudgetLimits:
    """Bounds for the store. ``enabled`` is the only switch that matters."""

    enabled: bool = False
    max_fibers: int = 10_000
    max_tokens: int = 2_000_000
    min_value: float = 0.05
    eviction_ratio: float = 0.10

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "max_fibers", _clamp_int(self.max_fibers, MIN_FIBERS, MAX_FIBERS, 10_000)
        )
        object.__setattr__(
            self, "max_tokens", _clamp_int(self.max_tokens, MIN_TOKENS, MAX_TOKENS, 2_000_000)
        )
        object.__setattr__(self, "min_value", _clamp_float(self.min_value, 0.0, 1.0, 0.05))
        object.__setattr__(
            self, "eviction_ratio", _clamp_float(self.eviction_ratio, 0.0, 1.0, 0.10)
        )


@dataclass(frozen=True)
class StoredMemory:
    """One memory as the budget planner sees it."""

    fiber_id: str
    tokens: int
    value: float
    protected: bool = False

    @property
    def value_per_token(self) -> float:
        return value_per_token(self.value, self.tokens)


@dataclass(frozen=True)
class BudgetDecision:
    """Outcome of one budget plan."""

    admit: bool
    evict_ids: tuple[str, ...]
    reason: BudgetReason
    reclaimed_tokens: int


def _clamp_int(value: Any, low: int, high: int, default: int) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return default
    if not math.isfinite(value):
        return default
    return max(low, min(int(value), high))


def _clamp_float(value: Any, low: float, high: float, default: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return default
    if not math.isfinite(value):
        return default
    return max(low, min(float(value), high))


def _stat_int(stats: Mapping[str, Any], key: str) -> tuple[int, bool]:
    """Return (bounded value, known?). Invalid values are unknown, not zero."""
    raw = stats.get(key)
    if isinstance(raw, bool) or not isinstance(raw, (int, float)) or not math.isfinite(raw):
        return 0, False
    return max(0, min(int(raw), MAX_FIBERS)), True


def _sanitize(memory: StoredMemory) -> StoredMemory:
    """Bound one memory: garbage counters become 0, values stay in [0, 1]."""
    tokens = _clamp_int(memory.tokens, 0, MAX_TOKENS, 0)
    value = _clamp_float(memory.value, 0.0, 1.0, 0.0)
    fiber_id = memory.fiber_id if isinstance(memory.fiber_id, str) else ""
    return StoredMemory(
        fiber_id=fiber_id,
        tokens=tokens,
        value=value,
        protected=bool(memory.protected),
    )


def _eviction_key(memory: StoredMemory) -> tuple[float, float, int, str]:
    """Cheapest first: lowest value per token, then lowest value, then biggest."""
    return (memory.value_per_token, memory.value, -memory.tokens, memory.fiber_id)


def _count_eviction_key(memory: StoredMemory) -> tuple[float, float, int, str]:
    """Count-only overflow: lowest value first, tokens are irrelevant."""
    return (memory.value, memory.value_per_token, -memory.tokens, memory.fiber_id)


def _select_evictions(
    items: Sequence[StoredMemory],
    *,
    overflow_tokens: int,
    overflow_count: int,
    headroom_tokens: int,
) -> tuple[StoredMemory, ...]:
    key = _eviction_key if overflow_tokens > 0 else _count_eviction_key
    candidates = sorted((m for m in items if not m.protected), key=key)
    target_tokens = max(0, overflow_tokens, headroom_tokens if overflow_tokens > 0 else 0)
    selected: list[StoredMemory] = []
    reclaimed = 0
    for candidate in candidates:
        if reclaimed >= target_tokens and len(selected) >= overflow_count:
            break
        selected.append(candidate)
        reclaimed += candidate.tokens
    return tuple(selected)


_DEFAULT_LIMITS = BudgetLimits()


def plan_budget(
    stored: Sequence[StoredMemory],
    *,
    incoming: StoredMemory | None = None,
    limits: BudgetLimits = _DEFAULT_LIMITS,
) -> BudgetDecision:
    """Plan keep/evict/admit for one store state.

    Disabled budget always admits and never evicts. When enabled, evictions are
    chosen by lowest value per token among unprotected memories; an incoming
    memory is rejected when the store is full and nothing can be reclaimed, or
    when it is worth less than the most valuable memory it would evict.
    """
    if not limits.enabled:
        return BudgetDecision(
            admit=True,
            evict_ids=(),
            reason=BudgetReason.DISABLED,
            reclaimed_tokens=0,
        )

    items = [_sanitize(m) for m in stored]
    incoming_item = _sanitize(incoming) if incoming is not None else None
    total_tokens = sum(m.tokens for m in items)
    count = len(items)

    incoming_tokens = incoming_item.tokens if incoming_item is not None else 0
    incoming_count = 1 if incoming_item is not None else 0
    overflow_tokens = total_tokens + incoming_tokens - limits.max_tokens
    overflow_count = count + incoming_count - limits.max_fibers

    if overflow_tokens <= 0 and overflow_count <= 0:
        return BudgetDecision(
            admit=True,
            evict_ids=(),
            reason=BudgetReason.WITHIN_BUDGET,
            reclaimed_tokens=0,
        )

    headroom = int(limits.max_tokens * limits.eviction_ratio)
    selected = _select_evictions(
        items,
        overflow_tokens=max(0, overflow_tokens),
        overflow_count=max(0, overflow_count),
        headroom_tokens=headroom,
    )
    reclaimed = sum(m.tokens for m in selected)
    enough = reclaimed >= overflow_tokens and len(selected) >= overflow_count

    if incoming_item is None:
        return BudgetDecision(
            admit=True,
            evict_ids=tuple(m.fiber_id for m in selected),
            reason=BudgetReason.EVICTION_PLAN,
            reclaimed_tokens=reclaimed,
        )

    if not enough:
        return BudgetDecision(
            admit=False,
            evict_ids=(),
            reason=BudgetReason.NO_EVICTABLE_CAPACITY,
            reclaimed_tokens=0,
        )
    if incoming_item.value < limits.min_value:
        return BudgetDecision(
            admit=False,
            evict_ids=(),
            reason=BudgetReason.INCOMING_BELOW_MIN_VALUE,
            reclaimed_tokens=0,
        )
    strongest = max((m.value_per_token for m in selected), default=1.0)
    if incoming_item.value_per_token <= strongest:
        return BudgetDecision(
            admit=False,
            evict_ids=(),
            reason=BudgetReason.INCOMING_BELOW_EVICTION_VALUE,
            reclaimed_tokens=0,
        )
    return BudgetDecision(
        admit=True,
        evict_ids=tuple(m.fiber_id for m in selected),
        reason=BudgetReason.ADMIT_AND_EVICT,
        reclaimed_tokens=reclaimed,
    )


def select_evictions(
    stored: Sequence[StoredMemory], *, limits: BudgetLimits
) -> tuple[StoredMemory, ...]:
    """Eviction candidates for the current store, cheapest first (no incoming)."""
    if not limits.enabled:
        return ()
    items = [_sanitize(m) for m in stored]
    total_tokens = sum(m.tokens for m in items)
    overflow_tokens = max(0, total_tokens - limits.max_tokens)
    overflow_count = max(0, len(items) - limits.max_fibers)
    if overflow_tokens == 0 and overflow_count == 0:
        return ()
    return _select_evictions(
        items,
        overflow_tokens=overflow_tokens,
        overflow_count=overflow_count,
        headroom_tokens=int(limits.max_tokens * limits.eviction_ratio),
    )


def select_strategies(stats: Mapping[str, Any], *, enabled: bool = False) -> list[Any]:
    """Pick consolidation strategies from a brain-stats snapshot.

    Disabled (or no stats at all) returns the full list, so a missing signal
    never silently drops work. Enabled removes a strategy only when the stats
    positively say it has nothing to do.
    """
    from neural_memory.engine.consolidation import ConsolidationStrategy

    every = [s for s in ConsolidationStrategy if s is not ConsolidationStrategy.ALL]
    if not enabled or not isinstance(stats, Mapping) or not stats:
        return every

    fibers, fibers_known = _stat_int(stats, "fibers")
    typed, typed_known = _stat_int(stats, "typed_memories")
    expired, expired_known = _stat_int(stats, "expired")
    gc_candidates, gc_known = _stat_int(stats, "gc_candidates")
    garbage_known = expired_known or gc_known
    stages = stats.get("fiber_stages")

    chosen = set(every)
    if typed_known and typed == 0:
        chosen.discard(ConsolidationStrategy.MATURE)
        chosen.discard(ConsolidationStrategy.ESSENCE_BACKFILL)
    if garbage_known and expired == 0 and gc_candidates == 0:
        chosen.discard(ConsolidationStrategy.GC)
    if isinstance(stages, Mapping):
        stage_total = sum(_clamp_int(value, 0, MAX_FIBERS, 0) for value in stages.values())
        if stage_total == 0:
            chosen.discard(ConsolidationStrategy.COMPRESS)
            chosen.discard(ConsolidationStrategy.SUMMARIZE)
            chosen.discard(ConsolidationStrategy.MERGE)
    if fibers_known and fibers == 0:
        chosen = {
            ConsolidationStrategy.DECAY,
            ConsolidationStrategy.PRUNE,
            ConsolidationStrategy.LIFECYCLE,
            ConsolidationStrategy.PROCESS_TOOL_EVENTS,
        }
        if expired > 0 or gc_candidates > 0:
            chosen.add(ConsolidationStrategy.GC)
    return [s for s in ConsolidationStrategy if s in chosen]
