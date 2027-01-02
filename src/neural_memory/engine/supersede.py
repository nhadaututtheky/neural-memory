"""Explicit fact supersession on the remember path.

The caller names the memory being replaced. The old anchor gets
``valid_until`` at the correction time, and the new anchor gets a
SUPERSEDES synapse to the old one. The correction itself is not expired.
History stays readable with ``as_of`` before that moment.
"""

from __future__ import annotations

from datetime import datetime, timedelta
from typing import Any

from neural_memory.core.synapse import Synapse, SynapseType
from neural_memory.storage.base import NeuralStorage
from neural_memory.utils.timeutils import utcnow


def parse_supersedes(raw: Any) -> list[str]:
    """Normalize a supersedes argument to a list of ids."""
    if raw is None or raw == "":
        return []
    if isinstance(raw, str):
        items = [raw]
    elif isinstance(raw, list):
        items = raw
    else:
        raise ValueError("supersedes must be a memory id or a list of memory ids")
    out: list[str] = []
    for item in items:
        if not isinstance(item, str) or not item.strip():
            raise ValueError("supersedes ids must be non-empty strings")
        token = item.strip()
        if token not in out:
            out.append(token)
    if len(out) > 20:
        raise ValueError("supersedes accepts at most 20 ids")
    return out


async def resolve_supersede_targets(storage: NeuralStorage, tokens: list[str]) -> list[str]:
    """Resolve fiber ids or anchor neuron ids to anchor neuron ids."""
    resolved: list[str] = []
    for token in tokens:
        neuron = await storage.get_neuron(token)
        if neuron is not None:
            resolved.append(neuron.id)
            continue
        fiber = await storage.get_fiber(token)
        if fiber is not None and fiber.anchor_neuron_id:
            resolved.append(fiber.anchor_neuron_id)
            continue
        raise ValueError(f"supersedes target not found: {token}")
    return resolved


async def apply_supersedes(
    storage: NeuralStorage,
    new_anchor_id: str,
    old_neuron_ids: list[str],
    *,
    when: datetime | None = None,
) -> list[str]:
    """Close the old anchors and link the new anchor as their replacement.

    SUPERSEDES is stored new -> old, which is the direction recall already
    treats as "source is the current fact".
    """
    moment = when or utcnow()
    closed: list[str] = []
    for old_id in old_neuron_ids:
        if old_id == new_anchor_id:
            continue
        old = await storage.get_neuron(old_id)
        if old is None:
            raise ValueError(f"supersedes target not found: {old_id}")
        # valid_until is inclusive, so close the window just before the correction.
        boundary = moment - timedelta(microseconds=1)
        await storage.update_neuron(old.with_validity(valid_until=boundary))
        await storage.add_synapse(
            Synapse.create(
                source_id=new_anchor_id,
                target_id=old_id,
                type=SynapseType.SUPERSEDES,
                weight=1.0,
            )
        )
        closed.append(old_id)
        from neural_memory.engine.lineage import cascade_needs_review

        await cascade_needs_review(storage, old_id)
    return closed
