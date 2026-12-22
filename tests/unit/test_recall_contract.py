"""Tests for the two-mode recall contract (engine/recall_contract.py)."""

from __future__ import annotations

from dataclasses import FrozenInstanceError

import pytest

from neural_memory.core.brain import BrainConfig
from neural_memory.engine.recall_contract import (
    ContextPiece,
    ContractInput,
    DeepTrigger,
    RecallMode,
    cap_context_pieces,
    estimate_tokens,
    resolve_budget,
    select_mode,
)
from neural_memory.engine.retrieval_types import DepthLevel


def _input(**overrides: object) -> ContractInput:
    base: dict[str, object] = {
        "requested_depth": None,
        "intent": "recall",
        "sufficient": True,
        "anchor_count": 1,
        "intersection_count": 1,
        "cascade_exact_exit": False,
    }
    base.update(overrides)
    return ContractInput(**base)  # type: ignore[arg-type]


class TestSelectMode:
    @pytest.mark.parametrize(
        "depth",
        [DepthLevel.INSTANT, DepthLevel.CONTEXT, DepthLevel.HABIT],
    )
    def test_explicit_non_deep_depth_wins(self, depth: DepthLevel) -> None:
        mode, trigger = select_mode(_input(requested_depth=depth, intent="ask_why"))
        assert mode is RecallMode.DEFAULT
        assert trigger is None

    def test_explicit_deep_depth(self) -> None:
        mode, trigger = select_mode(_input(requested_depth=DepthLevel.DEEP))
        assert mode is RecallMode.DEEP
        assert trigger is DeepTrigger.EXPLICIT_DEPTH

    @pytest.mark.parametrize(
        "gate_like",
        [
            # Any post-stabilization failure, whatever the gate is called:
            # no_anchors, empty_landscape, unstable_noise, ambiguous_spread,
            # or a calibration-downgraded gate that keeps its old name.
            {"anchor_count": 0, "intersection_count": 0},
            {"anchor_count": 2, "intersection_count": 0},
            {"anchor_count": 5, "intersection_count": 2},
        ],
    )
    def test_insufficient_never_enables_deep(self, gate_like: dict[str, int]) -> None:
        mode, trigger = select_mode(
            _input(sufficient=False, intent="ask_why", **gate_like),
        )
        assert mode is RecallMode.DEFAULT
        assert trigger is None

    @pytest.mark.parametrize("intent", ["ask_why", "ask_how", "ask_when"])
    def test_causal_temporal_intent(self, intent: str) -> None:
        mode, trigger = select_mode(_input(intent=intent))
        assert mode is RecallMode.DEEP
        assert trigger is DeepTrigger.CAUSAL_TEMPORAL_INTENT

    def test_anchors_without_shared_evidence(self) -> None:
        mode, trigger = select_mode(
            _input(anchor_count=2, intersection_count=0),
        )
        assert mode is RecallMode.DEEP
        assert trigger is DeepTrigger.ANCHORS_MISSING_EVIDENCE

    @pytest.mark.parametrize(
        "overrides",
        [
            {"anchor_count": 1, "intersection_count": 0},
            {"anchor_count": 2, "intersection_count": 1},
            {"anchor_count": 2, "intersection_count": 0, "cascade_exact_exit": True},
        ],
    )
    def test_anchors_rule_needs_all_conditions(self, overrides: dict[str, object]) -> None:
        mode, trigger = select_mode(_input(**overrides))
        assert mode is RecallMode.DEFAULT
        assert trigger is None

    def test_pre_activation_does_not_fire_anchor_rule(self) -> None:
        mode, trigger = select_mode(
            _input(sufficient=None, anchor_count=2, intersection_count=0),
        )
        assert mode is RecallMode.DEFAULT
        assert trigger is None

    def test_pre_activation_still_honours_intent(self) -> None:
        mode, trigger = select_mode(_input(sufficient=None, intent="ask_why"))
        assert mode is RecallMode.DEEP
        assert trigger is DeepTrigger.CAUSAL_TEMPORAL_INTENT

    def test_default(self) -> None:
        mode, trigger = select_mode(_input())
        assert mode is RecallMode.DEFAULT
        assert trigger is None

    def test_contract_input_is_frozen(self) -> None:
        inp = _input()
        with pytest.raises(FrozenInstanceError):
            inp.intent = "other"  # type: ignore[misc]


class TestResolveBudget:
    def test_default_mode_uses_configured_cap(self) -> None:
        budget = resolve_budget(
            RecallMode.DEFAULT,
            resolved_depth=DepthLevel.CONTEXT,
            requested_max_tokens=None,
            config=BrainConfig(),
        )
        assert budget.max_context_tokens == 1200
        assert budget.max_hot_tokens == 300  # 25% of 1200
        assert budget.max_hot_memories == 10
        assert budget.max_hops == 3
        assert budget.allow_rehydrate is False

    @pytest.mark.parametrize(
        ("depth", "hops"),
        [
            (DepthLevel.INSTANT, 1),
            (DepthLevel.CONTEXT, 3),
            (DepthLevel.HABIT, 4),
            (DepthLevel.DEEP, 4),
        ],
    )
    def test_default_hops_follow_depth(self, depth: DepthLevel, hops: int) -> None:
        budget = resolve_budget(
            RecallMode.DEFAULT,
            resolved_depth=depth,
            requested_max_tokens=None,
            config=BrainConfig(),
        )
        assert budget.max_hops == hops

    def test_requested_tokens_can_lower_but_not_raise_the_cap(self) -> None:
        low = resolve_budget(
            RecallMode.DEFAULT,
            resolved_depth=DepthLevel.INSTANT,
            requested_max_tokens=400,
            config=BrainConfig(),
        )
        high = resolve_budget(
            RecallMode.DEFAULT,
            resolved_depth=DepthLevel.INSTANT,
            requested_max_tokens=99_999,
            config=BrainConfig(),
        )
        assert low.max_context_tokens == 400
        assert high.max_context_tokens == 1200

    def test_deep_mode_has_own_cap_and_ceiling(self) -> None:
        budget = resolve_budget(
            RecallMode.DEEP,
            resolved_depth=DepthLevel.CONTEXT,
            requested_max_tokens=None,
            config=BrainConfig(),
        )
        assert budget.max_context_tokens == 8000
        assert budget.max_hops == BrainConfig().max_spread_hops
        assert budget.allow_rehydrate is True

    def test_config_is_bounded(self) -> None:
        cfg = BrainConfig().with_updates(
            default_recall_token_cap=-50,
            deep_recall_token_cap=10,
            hot_context_token_share=5.0,
            max_hot_context_memories=-3,
        )
        budget = resolve_budget(
            RecallMode.DEEP,
            resolved_depth=DepthLevel.DEEP,
            requested_max_tokens=None,
            config=cfg,
        )
        assert budget.max_context_tokens >= 100
        assert 0.0 <= budget.max_hot_tokens <= budget.max_context_tokens
        assert budget.max_hot_memories == 0
        assert budget.max_hops >= 1

    def test_deep_cap_not_below_default(self) -> None:
        cfg = BrainConfig().with_updates(
            default_recall_token_cap=5000,
            deep_recall_token_cap=1000,
        )
        deep = resolve_budget(
            RecallMode.DEEP,
            resolved_depth=DepthLevel.DEEP,
            requested_max_tokens=None,
            config=cfg,
        )
        assert deep.max_context_tokens == 5000

    def test_typo_falls_back_to_default_not_minimum(self) -> None:
        cfg = BrainConfig().with_updates(default_recall_token_cap=None)
        budget = resolve_budget(
            RecallMode.DEFAULT,
            resolved_depth=DepthLevel.INSTANT,
            requested_max_tokens=None,
            config=cfg,
        )
        assert budget.max_context_tokens == 1200


class TestEstimateTokens:
    @pytest.mark.parametrize(
        ("text", "expected"),
        [
            ("", 0),
            ("one", 2),
            ("one two", 3),
            ("xin chào bạn", 4),
        ],
    )
    def test_estimate(self, text: str, expected: int) -> None:
        assert estimate_tokens(text) == expected

    def test_cjk_is_not_undercounted(self) -> None:
        assert estimate_tokens("汉" * 10_000) >= 10_000

    def test_unbroken_text_has_character_floor(self) -> None:
        assert estimate_tokens("a" * 4_000) >= 1_000


class TestCapContextPieces:
    def _piece(self, text: str, priority: int, tokens: int | None = None) -> ContextPiece:
        return ContextPiece(
            text=text,
            kind="fiber",
            priority=priority,
            tokens=estimate_tokens(text) if tokens is None else tokens,
        )

    def test_everything_fits(self) -> None:
        pieces = [self._piece("alpha beta", 1), self._piece("gamma", 2)]
        kept, dropped, truncated = cap_context_pieces(pieces, 1000)
        assert [p.text for p in kept] == ["alpha beta", "gamma"]
        assert dropped == 0
        assert truncated is False

    def test_drops_whole_lowest_priority_pieces(self) -> None:
        a = self._piece("a a a a", 1, tokens=10)
        b = self._piece("b b b b", 3, tokens=10)
        c = self._piece("c c c c", 2, tokens=10)
        kept, dropped, truncated = cap_context_pieces([a, b, c], 20)
        assert [p.text for p in kept] == ["b b b b", "c c c c"]
        assert dropped == 10
        assert truncated is False

    def test_truncates_only_oversized_top_piece(self) -> None:
        big = self._piece("one two three four five", 5)
        small = self._piece("tiny", 1)
        kept, dropped, truncated = cap_context_pieces([big, small], 3)
        assert len(kept) == 1
        assert kept[0].text == "one two"
        assert kept[0].tokens <= 3
        assert dropped > 0
        assert truncated is True

    def test_zero_budget(self) -> None:
        kept, dropped, truncated = cap_context_pieces([self._piece("alpha", 1)], 0)
        assert kept == []
        assert dropped > 0
        assert truncated is False

    def test_empty_input(self) -> None:
        assert cap_context_pieces([], 10) == ([], 0, False)

    def test_does_not_mutate_input(self) -> None:
        pieces = (self._piece("alpha", 1), self._piece("beta", 2))
        snapshot = tuple((p.text, p.priority, p.tokens) for p in pieces)
        cap_context_pieces(pieces, 2)
        assert tuple((p.text, p.priority, p.tokens) for p in pieces) == snapshot

    def test_caps_unbroken_cjk_piece(self) -> None:
        text = "汉" * 2_000
        piece = ContextPiece(text=text, kind="fiber", priority=1, tokens=estimate_tokens(text))
        kept, dropped, truncated = cap_context_pieces([piece], 100)
        assert truncated is True
        assert dropped > 0
        assert len(kept) == 1
        assert kept[0].tokens <= 100
        assert len(kept[0].text) < len(text)


class TestBrainConfigFields:
    def test_defaults(self) -> None:
        cfg = BrainConfig()
        assert cfg.default_recall_token_cap == 1200
        assert cfg.deep_recall_token_cap == 8000
        assert cfg.hot_context_token_share == 0.25
        assert cfg.max_hot_context_memories == 10

    def test_with_updates_is_immutable(self) -> None:
        cfg = BrainConfig()
        updated = cfg.with_updates(default_recall_token_cap=900)
        assert updated.default_recall_token_cap == 900
        assert cfg.default_recall_token_cap == 1200
