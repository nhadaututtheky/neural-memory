"""Tests for write-time admission policy (Phase 2)."""

from __future__ import annotations

from dataclasses import FrozenInstanceError

import pytest

from neural_memory.engine.admission import AdmissionAction, assess_admission
from neural_memory.unified_config import WriteGateConfig


class TestExplicitIntent:
    @pytest.mark.parametrize(
        "kwargs",
        [
            {"context": {"reason": "because"}},
            {"tier": "hot"},
            {"expires_days": 30},
        ],
    )
    def test_explicit_metadata_is_durable(self, kwargs: dict) -> None:
        decision = assess_admission("x", **kwargs)
        assert decision.action is AdmissionAction.ACCEPT
        assert "explicit_durable_intent" in decision.reasons

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"tags": ["project"]},
            {"priority": 9},
            {"tags": ["project"], "priority": 9},
            {"tags": []},
            {"priority": True},
        ],
    )
    def test_prompt_mandated_metadata_does_not_exempt_weak_content(self, kwargs: dict) -> None:
        """The running skill mandates tags/priority; they must not bypass scoring."""
        decision = assess_admission("ok", **kwargs)
        assert decision.action is AdmissionAction.EPHEMERAL

    def test_explicit_durable_type_is_a_bonus_not_a_bypass(self) -> None:
        decision = assess_admission("ok", memory_type="decision", explicit_type=True)
        assert decision.action is AdmissionAction.EPHEMERAL
        assert "explicit_type" in decision.reasons

    def test_auto_suggested_type_is_not_explicit(self) -> None:
        decision = assess_admission("ok done", memory_type="decision", explicit_type=False)
        assert decision.action is AdmissionAction.EPHEMERAL


class TestContentSignals:
    @pytest.mark.parametrize(
        "content",
        [
            "Chose SQLite over FalkorDB because it had zero production users",
            "Root cause was a stale closure in useEffect, fixed by adding the dep array",
            "Always run pre_ship.py before tagging a release",
            "Quyết định dùng SQLite thay vì FalkorDB vì nó nhẹ hơn và ổn định hơn",
        ],
    )
    def test_durable_signal_is_accepted(self, content: str) -> None:
        assert assess_admission(content).action is AdmissionAction.ACCEPT

    @pytest.mark.parametrize(
        "content",
        [
            "ok",
            "done",
            "temporary hack to test the thing, revert later",
            "what is the auth flow?",
            "",
        ],
    )
    def test_weak_signal_is_ephemeral(self, content: str) -> None:
        decision = assess_admission(content)
        assert decision.action is AdmissionAction.EPHEMERAL
        assert decision.reasons


class TestContract:
    def test_score_is_bounded(self) -> None:
        for content in ("", "ok", "x " * 500, "Chose X because Y"):
            decision = assess_admission(content)
            assert 0.0 <= decision.score <= 1.0

    def test_decision_is_frozen(self) -> None:
        decision = assess_admission("ok")
        with pytest.raises(FrozenInstanceError):
            decision.score = 1.0  # type: ignore[misc]

    def test_to_dict_is_stable(self) -> None:
        payload = assess_admission("Chose X because Y").to_dict()
        assert payload["action"] == "accept"
        assert isinstance(payload["reasons"], list)
        assert isinstance(payload["score"], float)

    def test_does_not_mutate_inputs(self) -> None:
        tags = ["a"]
        context = {"k": "v"}
        assess_admission("Chose X because Y", tags=tags, context=context)
        assert tags == ["a"]
        assert context == {"k": "v"}


class TestWriteGateConfig:
    def test_defaults(self) -> None:
        cfg = WriteGateConfig()
        assert cfg.admission_mode == "enforce"
        assert cfg.admission_min_score == 0.35

    def test_round_trip(self) -> None:
        cfg = WriteGateConfig(admission_mode="advise", admission_min_score=0.5)
        restored = WriteGateConfig.from_dict(cfg.to_dict())
        assert restored.admission_mode == "advise"
        assert restored.admission_min_score == 0.5

    def test_unknown_mode_falls_back_to_advise(self) -> None:
        assert WriteGateConfig.from_dict({"admission_mode": "turbo"}).admission_mode == "advise"

    def test_missing_keys_keep_defaults(self) -> None:
        restored = WriteGateConfig.from_dict({"enabled": True})
        assert restored.admission_mode == "enforce"
        assert restored.admission_min_score == 0.35
