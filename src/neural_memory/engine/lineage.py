"""Lineage from recalled memories to the memories written next.

A later remember links back to recently recalled memories with DERIVED_FROM
(new -> source). The existing type already means "this record came from that
one". A separate RECALLED_BEFORE edge would record order without saying the
new text depends on the old one, and cascade would then have to guess.

Links are bounded: last few recalls, top matched fibers, a minimum score, and
shared content words. An unrelated recall is not linked. ``derived_from=[]``
opts out. An explicit list overrides the automatic choice.

When a source is forgotten, superseded, or flagged, descendants get
``_needs_review``. Nothing is deleted. ``confirm_review`` clears the flag.
"""

from __future__ import annotations

import re
from collections import deque
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Any

from neural_memory.core.synapse import Synapse, SynapseType
from neural_memory.storage.base import NeuralStorage
from neural_memory.utils.timeutils import utcnow

_WORD = re.compile(r"[a-z0-9]{4,}")
_STOP = frozenset(
    {
        "that",
        "this",
        "with",
        "from",
        "have",
        "were",
        "been",
        "they",
        "their",
        "about",
        "into",
        "should",
        "would",
        "could",
        "what",
        "when",
        "where",
        "which",
    }
)

RECALL_WINDOW = 3
LINK_TOP_N = 3
LINK_MIN_SCORE = 0.15
LINK_MIN_OVERLAP = 2
CASCADE_DEPTH = 3
CASCADE_DECAY = 0.5
CASCADE_MIN = 0.2

_BUFFERS: dict[str, deque[RecallEvent]] = {}


@dataclass(frozen=True)
class RecallEvent:
    at: datetime
    anchors: tuple[tuple[str, float], ...]


def _brain_key(storage: NeuralStorage) -> str:
    return str(
        getattr(storage, "brain_id", None) or getattr(storage, "_current_brain_id", "") or ""
    )


def _tokens(text: str) -> set[str]:
    return {word for word in _WORD.findall(text.lower()) if word not in _STOP}


def record_recall(
    storage: NeuralStorage,
    anchors: list[tuple[str, float]],
    *,
    when: datetime | None = None,
) -> None:
    """Remember the memories this recall surfaced, newest last."""
    key = _brain_key(storage)
    if not key or not anchors:
        return
    buf = _BUFFERS.setdefault(key, deque(maxlen=RECALL_WINDOW))
    buf.append(RecallEvent(when or utcnow(), tuple(anchors[:LINK_TOP_N])))


def recent_recall_anchors(
    storage: NeuralStorage, *, now: datetime | None = None
) -> list[tuple[str, float]]:
    """Anchors from recalls inside the recency window, strongest first."""
    key = _brain_key(storage)
    moment = now or utcnow()
    cutoff = moment - timedelta(minutes=30)
    best: dict[str, float] = {}
    for event in _BUFFERS.get(key, ()):
        if event.at < cutoff:
            continue
        for anchor_id, score in event.anchors:
            if score < LINK_MIN_SCORE:
                continue
            best[anchor_id] = max(score, best.get(anchor_id, 0.0))
    return sorted(best.items(), key=lambda item: (-item[1], item[0]))[:LINK_TOP_N]


async def link_derived_from(
    storage: NeuralStorage,
    new_anchor_id: str,
    content: str,
    *,
    derived_from: list[str] | None = None,
) -> list[str]:
    """Link a new memory to its sources. ``derived_from=[]`` writes no links."""
    if not new_anchor_id:
        return []
    if derived_from is None:
        candidates = recent_recall_anchors(storage)
        chosen: list[str] = []
        new_tokens = _tokens(content)
        for anchor_id, _score in candidates:
            if anchor_id == new_anchor_id:
                continue
            source = await storage.get_neuron(anchor_id)
            if source is None:
                continue
            if len(new_tokens & _tokens(source.content)) < LINK_MIN_OVERLAP:
                continue
            chosen.append(anchor_id)
    else:
        chosen = [item for item in derived_from if item and item != new_anchor_id]
    linked: list[str] = []
    for source_id in chosen:
        await storage.add_synapse(
            Synapse.create(
                source_id=new_anchor_id,
                target_id=source_id,
                type=SynapseType.DERIVED_FROM,
                weight=1.0,
            )
        )
        linked.append(source_id)
    return linked


async def cascade_needs_review(
    storage: NeuralStorage,
    source_id: str,
    *,
    depth: int = CASCADE_DEPTH,
) -> list[str]:
    """Mark descendants of a retracted source. Does not delete anything."""
    if not source_id:
        return []
    marked: list[str] = []
    frontier = [(source_id, 1.0, 0)]
    seen = {source_id}
    while frontier:
        current, score, dist = frontier.pop(0)
        if dist >= depth:
            continue
        incoming = await storage.get_synapses(target_id=current, type=SynapseType.DERIVED_FROM)
        for synapse in incoming:
            child = synapse.source_id
            if child in seen:
                continue
            seen.add(child)
            child_score = score * CASCADE_DECAY
            if child_score < CASCADE_MIN:
                continue
            neuron = await storage.get_neuron(child)
            if neuron is None:
                continue
            await storage.update_neuron(
                neuron.with_metadata(
                    _needs_review=round(child_score, 4),
                    _needs_review_from=source_id,
                )
            )
            marked.append(child)
            frontier.append((child, child_score, dist + 1))
    return marked


async def confirm_review(storage: NeuralStorage, neuron_id: str) -> bool:
    """Clear needs_review after an explicit verify."""
    neuron = await storage.get_neuron(neuron_id)
    if neuron is None:
        return False
    cleaned = dict(neuron.metadata or {})
    cleaned.pop("_needs_review", None)
    cleaned.pop("_needs_review_from", None)
    from neural_memory.core.neuron import Neuron

    await storage.update_neuron(
        Neuron(
            id=neuron.id,
            type=neuron.type,
            content=neuron.content,
            metadata=cleaned,
            content_hash=neuron.content_hash,
            created_at=neuron.created_at,
            ephemeral=neuron.ephemeral,
        )
    )
    return True


async def list_needs_review(storage: NeuralStorage, limit: int = 20) -> list[dict[str, Any]]:
    """Memories waiting for an explicit verify."""
    found: list[dict[str, Any]] = []
    offset = 0
    while len(found) < limit:
        page = await storage.find_neurons(limit=200, offset=offset)
        if not page:
            break
        for neuron in page:
            score = (neuron.metadata or {}).get("_needs_review")
            if score:
                found.append(
                    {
                        "id": neuron.id,
                        "content": neuron.content,
                        "score": score,
                        "from": (neuron.metadata or {}).get("_needs_review_from"),
                    }
                )
                if len(found) >= limit:
                    break
        if len(page) < 200:
            break
        offset += 200
    return found
