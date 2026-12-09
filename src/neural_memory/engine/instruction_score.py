"""How a reported instruction outcome changes a free recall score.

``nmem_report_outcome`` writes ``success_rate`` onto the fiber. The free
retriever reads it with no license check. This module is that read and the
write, so the dashboard cannot grow a second, gated copy.
"""

from __future__ import annotations

from typing import Any

from neural_memory.utils.timeutils import utcnow


def instruction_score_delta(execution_count: object, success_rate: object) -> float:
    """Signed score added by the free fiber scorer.

    Zero until the instruction has been executed at least once. A rate of 0.5
    is neutral. Ten or more executions use the full weight of 0.3.
    """
    if isinstance(execution_count, bool) or not isinstance(execution_count, (int, float)):
        return 0.0
    if execution_count <= 0:
        return 0.0
    if isinstance(success_rate, bool) or not isinstance(success_rate, (int, float)):
        return 0.0
    confidence = min(1.0, float(execution_count) / 10.0)
    return (float(success_rate) - 0.5) * confidence * 0.3


def apply_instruction_outcome(
    meta: dict[str, Any],
    *,
    success: bool,
    failure_description: str | None = None,
) -> dict[str, Any]:
    """Return fiber metadata after one reported execution.

    The caller persists the dict. This does not touch storage.
    """
    exec_count = meta.get("execution_count", 0)
    success_count = meta.get("success_count", 0)
    failure_count = meta.get("failure_count", 0)
    if not isinstance(exec_count, int) or isinstance(exec_count, bool):
        exec_count = 0
    if not isinstance(success_count, int) or isinstance(success_count, bool):
        success_count = 0
    if not isinstance(failure_count, int) or isinstance(failure_count, bool):
        failure_count = 0

    new_exec = exec_count + 1
    new_success = success_count + (1 if success else 0)
    new_failure = failure_count + (0 if success else 1)
    failure_modes = meta.get("failure_modes")
    modes = list(failure_modes) if isinstance(failure_modes, list) else []
    if not success and failure_description and failure_description not in modes:
        modes.append(failure_description)
    if len(modes) > 20:
        modes = modes[-20:]

    return {
        **meta,
        "execution_count": new_exec,
        "success_count": new_success,
        "failure_count": new_failure,
        "success_rate": round(new_success / new_exec, 4),
        "last_executed_at": utcnow().isoformat(),
        "failure_modes": modes,
    }
