"""Two-mode recall contract: minimal default context, deliberate deep recall.

Pure policy and budgeting helpers. No storage access, no LLM, no mutation.

Modes are decided in two calls:

- pre-activation (``sufficient=None``): only explicit depth and query intent
  can widen the hop ceiling;
- post-activation (``sufficient`` known): a failed sufficiency check vetoes
  DEEP for every gate (including ``ambiguous_spread`` and calibration
  downgrades), and a sufficient-but-unconverged recall may grant the deep
  output budget. The post call never raises hops or retries activation.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import TYPE_CHECKING

from neural_memory.engine.retrieval_types import DepthLevel
from neural_memory.engine.token_budget import TOKEN_RATIO

if TYPE_CHECKING:
    from neural_memory.core.brain import BrainConfig


MIN_CONTEXT_TOKENS = 100
MAX_CONTEXT_TOKENS = 100_000
MAX_HOT_MEMORIES = 50
MAX_HOPS = 10

_CAUSAL_TEMPORAL_INTENTS = frozenset({"ask_why", "ask_how", "ask_when"})
_EXPLICIT_SHALLOW_DEPTHS = frozenset({DepthLevel.INSTANT, DepthLevel.CONTEXT, DepthLevel.HABIT})

# CJK blocks counted as ~one token per code point.
_CJK_RANGES: tuple[tuple[int, int], ...] = (
    (0x3040, 0x30FF),  # Hiragana + Katakana
    (0x3400, 0x4DBF),  # CJK Extension A
    (0x4E00, 0x9FFF),  # CJK Unified
    (0xAC00, 0xD7AF),  # Hangul
    (0xF900, 0xFAFF),  # CJK Compatibility
)


class RecallMode(StrEnum):
    """How much evidence the current recall is allowed to return."""

    DEFAULT = "default"
    DEEP = "deep"


class DeepTrigger(StrEnum):
    """Why DEEP was selected. Reported for ablation and telemetry."""

    EXPLICIT_DEPTH = "explicit_depth"
    CAUSAL_TEMPORAL_INTENT = "causal_temporal_intent"
    ANCHORS_MISSING_EVIDENCE = "anchors_missing_evidence"


@dataclass(frozen=True)
class ContractInput:
    """Inputs available at each decision point.

    ``requested_depth`` is the raw caller argument, never the depth computed
    by intent rules or the adaptive prior. ``sufficient`` is None before
    stabilization.
    """

    requested_depth: DepthLevel | None
    intent: str
    sufficient: bool | None
    anchor_count: int
    intersection_count: int
    cascade_exact_exit: bool


@dataclass(frozen=True)
class RecallBudget:
    """Resolved limits for one recall."""

    mode: RecallMode
    max_context_tokens: int
    max_hot_tokens: int
    max_hot_memories: int
    max_hops: int
    allow_rehydrate: bool


@dataclass(frozen=True)
class ContextPiece:
    """One whole item of the final context, before joining.

    ``priority`` is the drop order: higher is kept first. ``tokens`` is an
    estimate from :func:`estimate_tokens`.
    """

    text: str
    kind: str
    priority: int
    tokens: int


@dataclass(frozen=True)
class ContractedContext:
    """Result of applying the contract to an ordered piece list."""

    text: str
    tokens: int
    dropped_tokens: int
    truncated: bool
    mode: RecallMode
    deep_trigger: DeepTrigger | None
    max_context_tokens: int
    kept_kinds: tuple[str, ...]


def select_mode(inp: ContractInput) -> tuple[RecallMode, DeepTrigger | None]:
    """Apply the ordered recall-mode rules.

    Rules, in order:
        1. explicit INSTANT/CONTEXT/HABIT -> DEFAULT
        2. explicit DEEP -> DEEP / EXPLICIT_DEPTH
        3. ``sufficient is False`` -> DEFAULT (all gates, incl. calibration)
        4. causal/temporal intent -> DEEP / CAUSAL_TEMPORAL_INTENT
        5. sufficient, 2+ anchors, no intersection, not exact -> DEEP /
           ANCHORS_MISSING_EVIDENCE
        6. otherwise -> DEFAULT
    """
    if inp.requested_depth in _EXPLICIT_SHALLOW_DEPTHS:
        return RecallMode.DEFAULT, None
    if inp.requested_depth == DepthLevel.DEEP:
        return RecallMode.DEEP, DeepTrigger.EXPLICIT_DEPTH
    if inp.sufficient is False:
        return RecallMode.DEFAULT, None
    if inp.intent in _CAUSAL_TEMPORAL_INTENTS:
        return RecallMode.DEEP, DeepTrigger.CAUSAL_TEMPORAL_INTENT
    if (
        inp.sufficient is True
        and inp.anchor_count >= 2
        and inp.intersection_count == 0
        and not inp.cascade_exact_exit
    ):
        return RecallMode.DEEP, DeepTrigger.ANCHORS_MISSING_EVIDENCE
    return RecallMode.DEFAULT, None


def resolve_budget(
    mode: RecallMode,
    *,
    resolved_depth: DepthLevel,
    requested_max_tokens: int | None,
    config: BrainConfig,
) -> RecallBudget:
    """Resolve the token and hop limits for one recall.

    DEEP gets its own context cap but never more hops than the current
    ``max_spread_hops`` ceiling (4 by default). DEFAULT keeps the existing
    depth -> hop mapping (1/3/4).
    """
    default_cap = _clamp(
        config.default_recall_token_cap, MIN_CONTEXT_TOKENS, MAX_CONTEXT_TOKENS, default=1200
    )
    deep_cap = _clamp(
        config.deep_recall_token_cap, MIN_CONTEXT_TOKENS, MAX_CONTEXT_TOKENS, default=8000
    )
    deep_cap = max(deep_cap, default_cap)

    cap = deep_cap if mode is RecallMode.DEEP else default_cap
    if requested_max_tokens is not None:
        cap = min(cap, _clamp(requested_max_tokens, 0, MAX_CONTEXT_TOKENS))

    share = _clamp_float(config.hot_context_token_share, 0.0, 1.0, default=0.25)
    max_spread = _clamp(config.max_spread_hops, 1, MAX_HOPS, default=4)
    hops = max_spread if mode is RecallMode.DEEP else hops_for_depth(resolved_depth, max_spread)

    return RecallBudget(
        mode=mode,
        max_context_tokens=cap,
        max_hot_tokens=int(cap * share),
        max_hot_memories=_clamp(config.max_hot_context_memories, 0, MAX_HOT_MEMORIES, default=10),
        max_hops=hops,
        allow_rehydrate=mode is RecallMode.DEEP,
    )


def estimate_tokens(text: str) -> int:
    """Conservative token estimate, never below the character/CJK floor.

    Whitespace words times ``TOKEN_RATIO`` undercounts unbroken text (CJK,
    base64, long identifiers), which would let the cap keep kilobytes of
    content. The character floor and the CJK count close that hole.
    """
    if not text:
        return 0
    word_estimate = math.ceil(len(text.split()) * TOKEN_RATIO)
    char_floor = math.ceil(len(text) / 4)
    return max(word_estimate, char_floor, _cjk_count(text))


def apply_context_contract(
    pieces: Sequence[ContextPiece],
    *,
    contract_input: ContractInput,
    resolved_depth: DepthLevel,
    requested_max_tokens: int | None,
    config: BrainConfig,
) -> ContractedContext:
    """Select the mode, resolve the budget, and cap the piece list."""
    mode, trigger = select_mode(contract_input)
    budget = resolve_budget(
        mode,
        resolved_depth=resolved_depth,
        requested_max_tokens=requested_max_tokens,
        config=config,
    )
    # HOT injection is bounded by its own share before the total cap, so a
    # pile of HOT memories cannot starve query-relevant fibers.
    limited: list[ContextPiece] = []
    hot_used = 0
    for piece in pieces:
        if piece.kind == "hot":
            if hot_used + piece.tokens > budget.max_hot_tokens:
                continue
            hot_used += piece.tokens
        limited.append(piece)
    hot_dropped = sum(piece.tokens for piece in pieces) - sum(piece.tokens for piece in limited)
    kept, dropped, truncated = cap_context_pieces(limited, budget.max_context_tokens)
    dropped += hot_dropped
    return ContractedContext(
        text="\n".join(piece.text for piece in kept),
        tokens=sum(piece.tokens for piece in kept),
        dropped_tokens=dropped,
        truncated=truncated,
        mode=mode,
        deep_trigger=trigger,
        max_context_tokens=budget.max_context_tokens,
        kept_kinds=tuple(piece.kind for piece in kept),
    )


def cap_context_pieces(
    pieces: Sequence[ContextPiece],
    max_tokens: int,
) -> tuple[list[ContextPiece], int, bool]:
    """Keep the highest-priority whole pieces within ``max_tokens``.

    Pieces are considered in descending priority (stable). The first piece
    that does not fit stops the selection: lower-priority pieces are dropped
    whole. If the very first piece does not fit, it alone is truncated at a
    word boundary and ``truncated`` is True.

    Returns the kept pieces in their original order, the dropped token
    estimate, and the truncation flag. The input is never mutated.
    """
    if not pieces:
        return [], 0, False

    total = sum(p.tokens for p in pieces)
    budget = max(0, int(max_tokens))
    if budget == 0:
        return [], total, False

    ranked = sorted(enumerate(pieces), key=lambda pair: (-pair[1].priority, pair[0]))
    replacements: dict[int, ContextPiece] = {}
    kept_indices: set[int] = set()
    used = 0
    truncated = False

    for idx, piece in ranked:
        if used + piece.tokens <= budget:
            kept_indices.add(idx)
            used += piece.tokens
            continue
        if not kept_indices:
            shortened = _truncate_piece(piece, budget)
            if shortened is not None:
                kept_indices.add(idx)
                replacements[idx] = shortened
                used += shortened.tokens
                truncated = True
        break

    kept = [replacements.get(i, p) for i, p in enumerate(pieces) if i in kept_indices]
    return kept, max(0, total - used), truncated


def _truncate_piece(piece: ContextPiece, budget: int) -> ContextPiece | None:
    """Cut a piece so it fits ``budget`` tokens.

    Word slicing is O(n); unbroken text (CJK, base64) falls back to a
    character-prefix binary search.
    """
    if budget <= 0 or not piece.text:
        return None

    max_words = int(budget / TOKEN_RATIO)
    if max_words >= 1:
        text = " ".join(piece.text.split()[:max_words])
        if text and estimate_tokens(text) <= budget:
            return ContextPiece(
                text=text, kind=piece.kind, priority=piece.priority, tokens=estimate_tokens(text)
            )

    low, high = 0, len(piece.text)
    best = ""
    while low <= high:
        mid = (low + high) // 2
        candidate = piece.text[:mid]
        if estimate_tokens(candidate) <= budget:
            best = candidate
            low = mid + 1
        else:
            high = mid - 1
    if not best:
        return None
    return ContextPiece(
        text=best, kind=piece.kind, priority=piece.priority, tokens=estimate_tokens(best)
    )


def hops_for_depth(depth: DepthLevel, max_spread_hops: int) -> int:
    """Mirror the retrieval pipeline's depth -> hop mapping."""
    if depth == DepthLevel.INSTANT:
        return 1
    if depth == DepthLevel.CONTEXT:
        return 3
    if depth == DepthLevel.HABIT:
        return 4
    return max_spread_hops


def _clamp(value: object, low: int, high: int, default: int | None = None) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return low if default is None else max(low, min(default, high))
    return max(low, min(int(value), high))


def _clamp_float(value: object, low: float, high: float, default: float | None = None) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return low if default is None else max(low, min(default, high))
    return max(low, min(float(value), high))


def _cjk_count(text: str) -> int:
    """Count CJK code points (roughly one token each)."""
    return sum(1 for ch in text if any(lo <= ord(ch) <= hi for lo, hi in _CJK_RANGES))
