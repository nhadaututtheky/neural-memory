"""The free retriever already uses a reported instruction outcome."""

from neural_memory.engine.instruction_score import (
    apply_instruction_outcome,
    instruction_score_delta,
)


def test_unreported_instruction_does_not_move_the_score() -> None:
    assert instruction_score_delta(0, None) == 0.0
    assert instruction_score_delta(0, 0.0) == 0.0


def test_repeated_failure_lowers_the_free_score() -> None:
    delta = instruction_score_delta(10, 0.0)
    assert delta == -0.15


def test_repeated_success_raises_the_free_score() -> None:
    delta = instruction_score_delta(10, 1.0)
    assert delta == 0.15


def test_apply_outcome_recomputes_the_rate_the_scorer_reads() -> None:
    meta = apply_instruction_outcome(
        {"execution_count": 1, "success_count": 1, "failure_count": 0, "failure_modes": []},
        success=False,
        failure_description="wrong answer",
    )
    assert meta["execution_count"] == 2
    assert meta["success_rate"] == 0.5
    assert meta["failure_modes"] == ["wrong answer"]
    assert instruction_score_delta(meta["execution_count"], meta["success_rate"]) == 0.0
