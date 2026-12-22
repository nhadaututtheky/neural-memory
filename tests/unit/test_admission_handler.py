"""Tests for admission wiring in nmem_remember (Phase 2)."""

from __future__ import annotations

from neural_memory.core.memory_types import MemoryType
from neural_memory.engine.admission import AdmissionAction
from neural_memory.mcp.remember_handler import apply_admission
from neural_memory.unified_config import WriteGateConfig


class TestApplyAdmission:
    def test_enforce_marks_weak_content_ephemeral(self) -> None:
        args, decision = apply_admission(
            {"content": "ok"},
            "ok",
            MemoryType.FACT,
            WriteGateConfig(admission_mode="enforce"),
        )
        assert args["ephemeral"] is True
        assert decision is not None
        assert decision.action is AdmissionAction.EPHEMERAL

    def test_advise_reports_without_changing_args(self) -> None:
        args, decision = apply_admission(
            {"content": "ok"},
            "ok",
            MemoryType.FACT,
            WriteGateConfig(admission_mode="advise"),
        )
        assert "ephemeral" not in args
        assert decision is not None
        assert decision.action is AdmissionAction.EPHEMERAL

    def test_off_returns_none(self) -> None:
        args, decision = apply_admission(
            {"content": "ok"},
            "ok",
            MemoryType.FACT,
            WriteGateConfig(admission_mode="off"),
        )
        assert decision is None
        assert "ephemeral" not in args

    def test_explicit_type_does_not_exempt_weak_content(self) -> None:
        args, decision = apply_admission(
            {"type": "decision"},
            "ok",
            MemoryType.DECISION,
            WriteGateConfig(),
        )
        assert args.get("ephemeral") is True
        assert decision is not None
        assert decision.action is AdmissionAction.EPHEMERAL

    def test_explicit_type_with_strong_content_stays_permanent(self) -> None:
        content = "Chose SQLite over FalkorDB because it had zero production users"
        args, decision = apply_admission(
            {"type": "decision"},
            content,
            MemoryType.DECISION,
            WriteGateConfig(),
        )
        assert "ephemeral" not in args
        assert decision is not None
        assert decision.action is AdmissionAction.ACCEPT

    def test_existing_ephemeral_short_circuits(self) -> None:
        args, decision = apply_admission(
            {"ephemeral": True},
            "ok",
            MemoryType.FACT,
            WriteGateConfig(),
        )
        assert decision is None
        assert args["ephemeral"] is True

    def test_does_not_mutate_original_args(self) -> None:
        original = {"content": "ok"}
        apply_admission(original, "ok", MemoryType.FACT, WriteGateConfig())
        assert original == {"content": "ok"}


def test_dedup_runs_before_fiber_build_and_persistence() -> None:
    """The capture pipeline dedups before any neuron/fiber is persisted."""
    from pathlib import Path

    from neural_memory.engine import encoder as encoder_module

    source = Path(encoder_module.__file__).read_text(encoding="utf-8")
    assert source.index("DedupCheckStep(") < source.index("BuildFiberStep()")
    assert "add_neuron" not in source
    assert "add_fiber" not in source
