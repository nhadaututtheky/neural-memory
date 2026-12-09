"""Post-retrieval filters shared by the MCP recall handler and the REST query route.

``ReflexPipeline.query`` returns a ``RetrievalResult`` whose ``context`` string is
already rendered from every matched fiber. Dropping ids from ``fibers_matched``
alone therefore leaves the filtered memories visible in ``context`` (the text
callers actually show to the user/agent), so every filter here goes through
:func:`narrow_result_to_fibers`, which also re-renders the context.
"""

from __future__ import annotations

import logging
from dataclasses import replace as dc_replace
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import Sequence

    from neural_memory.engine.retrieval_types import RetrievalResult

logger = logging.getLogger(__name__)

VALID_RECALL_TIERS = frozenset({"hot", "warm", "cold"})


async def twin_typed_memory(storage: Any, fiber: Any) -> Any:
    """Typed memory of the primary fiber behind a session-column fiber.

    Each encode writes a primary fiber (the one with the ``typed_memories`` row)
    and a ``_column`` twin sharing its anchor neuron. Recall boosts the twin, so
    trust/tier/project must be resolved through the primary fiber.
    """
    meta = getattr(fiber, "metadata", None) or {}
    anchor = getattr(fiber, "anchor_neuron_id", None)
    finder = getattr(storage, "find_fibers_batch", None)
    if not meta.get("_column") or not anchor or finder is None:
        return None
    try:
        candidates = await finder([anchor], limit_per_neuron=20)
    except Exception:
        logger.debug("column twin lookup failed", exc_info=True)
        return None
    for cand in candidates:
        if cand.id == fiber.id or cand.anchor_neuron_id != anchor:
            continue
        if (cand.metadata or {}).get("_column"):
            continue
        try:
            tm = await storage.get_typed_memory(cand.id)
        except Exception:
            logger.debug("typed memory lookup failed for %s", cand.id, exc_info=True)
            continue
        if tm is not None:
            return tm
    return None


async def resolve_typed_memory(storage: Any, fiber_id: str) -> Any:
    """Typed memory for a recalled fiber, following the column-twin hop if needed."""
    tm = await storage.get_typed_memory(fiber_id)
    if tm is not None:
        return tm
    fiber = await storage.get_fiber(fiber_id)
    if fiber is None:
        return None
    return await twin_typed_memory(storage, fiber)


async def filter_fiber_ids_by_trust_and_tier(
    storage: Any,
    fiber_ids: Sequence[str],
    *,
    min_trust: float | None = None,
    tier: str | None = None,
) -> list[str]:
    """Return the ids (original order) that satisfy ``min_trust`` and ``tier``.

    Semantics (identical for MCP and REST):

    Each fiber's typed memory is resolved through the session-column twin hop
    (see :func:`twin_typed_memory`) because recall often matches the twin.

    * ``min_trust`` keeps memories whose ``trust_score >= min_trust``. Memories
      without a trust score (no typed memory, or ``trust_score is None``) are
      *unscored* and always kept, as documented on the ``nmem_recall`` schema.
    * ``tier`` keeps memories whose tier equals the requested one. A fiber
      without a typed memory counts as ``warm`` (the default tier), so
      ``tier="hot"``/``"cold"`` excludes it while ``tier="warm"`` keeps it.
    """
    wanted_tier = tier.lower().strip() if tier else None
    if min_trust is None and not wanted_tier:
        return list(fiber_ids)

    kept: list[str] = []
    for fid in fiber_ids:
        tm = await resolve_typed_memory(storage, fid)

        if min_trust is not None and tm is not None and tm.trust_score is not None:
            if tm.trust_score < min_trust:
                continue

        if wanted_tier:
            fiber_tier = (getattr(tm, "tier", "warm") if tm is not None else "warm") or "warm"
            if str(fiber_tier).lower() != wanted_tier:
                continue

        kept.append(fid)
    return kept


async def narrow_result_to_fibers(
    storage: Any,
    result: RetrievalResult,
    kept_ids: list[str],
    *,
    max_tokens: int,
    brain_id: str,
    clean_for_prompt: bool,
) -> RetrievalResult:
    """Keep only ``kept_ids`` in ``result`` and re-render its context without the rest."""
    if len(kept_ids) == len(result.fibers_matched):
        return result
    if not kept_ids:
        return dc_replace(result, fibers_matched=[], context="", answer=None, confidence=0.0)

    kept_fibers: list[Any] = []
    for fid in kept_ids:
        fiber = await storage.get_fiber(fid)
        if fiber:
            kept_fibers.append(fiber)
    allowed_neurons: set[str] = set()
    for fiber in kept_fibers:
        allowed_neurons |= set(fiber.neuron_ids)

    try:
        from neural_memory.engine.activation import ActivationResult
        from neural_memory.engine.retrieval_context import format_context

        acts: dict[str, ActivationResult] = {}
        for co in result.co_activations:
            for nid in co.neuron_ids:
                if nid in allowed_neurons:
                    acts.setdefault(
                        nid,
                        ActivationResult(
                            neuron_id=nid,
                            activation_level=co.binding_strength,
                            hop_distance=0,
                            path=[nid],
                            source_anchor=nid,
                        ),
                    )
        new_ctx, _ = await format_context(
            storage=storage,
            activations=acts,
            fibers=kept_fibers,
            max_tokens=max_tokens,
            brain_id=brain_id,
            clean_for_prompt=clean_for_prompt,
        )
    except Exception:
        logger.warning("Filtered context rebuild failed", exc_info=True)
        new_ctx = ""
    # ``answer`` was derived from the unfiltered fibers; do not keep a stale one.
    return dc_replace(result, fibers_matched=list(kept_ids), context=new_ctx, answer=None)


async def rerank_fiber_ids_by_recency(fiber_ids: list[str], storage: Any) -> list[str]:
    """Re-order fiber ids newest-first.

    Sort key: ``time_end`` when it is a datetime, otherwise ``created_at``.
    A fiber that cannot be loaded sorts last (naive-UTC epoch, matching the
    project's datetime contract).
    """
    from datetime import datetime as _dt

    epoch = _dt.min  # noqa: DTZ901 — naive UTC sentinel matches the project contract

    async def _ts(fid: str) -> _dt:
        try:
            fiber = await storage.get_fiber(fid)
        except Exception:
            return epoch
        if fiber is None:
            return epoch
        end = getattr(fiber, "time_end", None)
        if isinstance(end, _dt):
            return end
        created = getattr(fiber, "created_at", None)
        if isinstance(created, _dt):
            return created
        return epoch

    pairs = [(fid, await _ts(fid)) for fid in fiber_ids]
    pairs.sort(key=lambda pair: pair[1], reverse=True)
    return [fid for fid, _ts_value in pairs]


async def apply_prefer_recent(
    storage: Any,
    result: RetrievalResult,
    *,
    max_tokens: int,
    brain_id: str,
    clean_for_prompt: bool,
    rebuild_context: bool,
) -> RetrievalResult:
    """Reorder ``result`` newest-first.

    ``RetrievalResult`` is a dataclass, so it has no ``_replace``. Assigning
    through that method was a no-op and ``prefer_recent`` never changed the
    result the caller saw. This uses ``dataclasses.replace``, the same path
    as the trust and tier filters.
    """
    if not result.fibers_matched:
        return result
    reranked = await rerank_fiber_ids_by_recency(list(result.fibers_matched), storage)
    result = dc_replace(result, fibers_matched=reranked)
    if not rebuild_context:
        return result

    fibers_ordered: list[Any] = []
    for fid in reranked:
        fiber = await storage.get_fiber(fid)
        if fiber:
            fibers_ordered.append(fiber)
    if not fibers_ordered:
        return result

    try:
        from neural_memory.engine.activation import ActivationResult
        from neural_memory.engine.retrieval_context import format_context

        acts: dict[str, ActivationResult] = {}
        for co in result.co_activations:
            for nid in co.neuron_ids:
                acts.setdefault(
                    nid,
                    ActivationResult(
                        neuron_id=nid,
                        activation_level=co.binding_strength,
                        hop_distance=0,
                        path=[nid],
                        source_anchor=nid,
                    ),
                )
        new_ctx, _tokens = await format_context(
            storage=storage,
            activations=acts,
            fibers=fibers_ordered,
            max_tokens=max_tokens,
            brain_id=brain_id,
            clean_for_prompt=clean_for_prompt,
        )
    except Exception:
        logger.debug("prefer_recent context rebuild failed", exc_info=True)
        return result
    if not new_ctx:
        return result
    return dc_replace(result, context=new_ctx, answer=None)
