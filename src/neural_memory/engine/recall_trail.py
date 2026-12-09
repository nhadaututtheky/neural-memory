"""Order the neurons a recall fired, by how far the activation traveled."""

from __future__ import annotations

from typing import TypedDict

TRAIL_CAP = 40


class RecallTrailRow(TypedDict):
    id: str
    hop: int
    activation: float


def build_recall_trail(
    levels: dict[str, float],
    paths: dict[str, list[str]] | None = None,
) -> list[RecallTrailRow]:
    """Neurons sorted by hop, then by activation.

    Hop is ``len(path) - 1`` when the pipeline recorded a path. A neuron with
    only a level is hop 0: the recall fired it, but the path was not stored.
    The list is capped so a dashboard animation stays readable.
    """
    path_map = paths or {}
    rows: list[tuple[int, float, str, float]] = []
    for neuron_id, level in levels.items():
        if not isinstance(neuron_id, str) or not isinstance(level, (int, float)):
            continue
        raw_path = path_map.get(neuron_id)
        hop = 0
        if isinstance(raw_path, list):
            steps = [step for step in raw_path if isinstance(step, str)]
            hop = max(0, len(steps) - 1)
        activation = float(level)
        rows.append((hop, -activation, neuron_id, activation))
    rows.sort()
    return [
        {"id": neuron_id, "hop": hop, "activation": round(activation, 4)}
        for hop, _neg, neuron_id, activation in rows[:TRAIL_CAP]
    ]
