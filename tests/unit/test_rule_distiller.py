"""Tests for opt-in rule distillation (Phase 7)."""

from __future__ import annotations

from datetime import datetime, timedelta

from neural_memory.core.fiber import Fiber
from neural_memory.core.memory_types import MemoryType, Priority, TypedMemory
from neural_memory.engine.rule_distiller import (
    Rule,
    RuleCandidate,
    accept_candidate,
    baseline_label,
    decay_rules,
    held_out_accuracy,
    mine_rule_candidates,
    reinforce_rule,
    rule_from_fiber,
    rule_metadata,
)
from neural_memory.utils.timeutils import utcnow


def _fiber(fiber_id: str, tags: set[str] | None = None) -> Fiber:
    return Fiber(
        id=fiber_id,
        neuron_ids={f"n-{fiber_id}"},
        synapse_ids=set(),
        anchor_neuron_id=f"n-{fiber_id}",
        agent_tags=tags or set(),
    )


def _typed(fiber_id: str, memory_type: MemoryType = MemoryType.FACT) -> TypedMemory:
    return TypedMemory(fiber_id=fiber_id, memory_type=memory_type, priority=Priority.NORMAL)


class TestMining:
    def test_no_typed_memories_means_no_candidates(self) -> None:
        assert mine_rule_candidates([_fiber("f1", {"auth"})], {}) == ()

    def test_below_min_support_is_skipped(self) -> None:
        fibers = [_fiber(f"f{i}", {"auth"}) for i in range(2)]
        typed = {f.id: _typed(f.id) for f in fibers}
        assert mine_rule_candidates(fibers, typed, min_support=3) == ()

    def test_groups_by_tag_and_splits_deterministically(self) -> None:
        fibers = [_fiber(f"f{i}", {"auth"}) for i in range(4)]
        typed = {f.id: _typed(f.id) for f in fibers}

        first = mine_rule_candidates(fibers, typed, min_support=3)
        second = mine_rule_candidates(list(reversed(fibers)), typed, min_support=3)

        assert first == second
        assert len(first) == 1
        candidate = first[0]
        assert candidate.topic == "auth"
        assert candidate.label == "fact"
        assert candidate.support_ids == ("f0", "f1", "f2")
        assert candidate.held_out_ids == ("f3",)

    def test_majority_label_is_deterministic_on_ties(self) -> None:
        fibers = [_fiber(f"f{i}", {"auth"}) for i in range(4)]
        typed = {
            "f0": _typed("f0", MemoryType.FACT),
            "f1": _typed("f1", MemoryType.DECISION),
            "f2": _typed("f2", MemoryType.FACT),
            "f3": _typed("f3", MemoryType.DECISION),
        }
        candidate = mine_rule_candidates(fibers, typed, min_support=3)[0]
        assert candidate.label == "fact"  # support tie -> lexicographically smallest

    def test_label_ignores_the_held_out_split(self) -> None:
        """A held-out label must never influence the rule it is tested on."""
        fibers = [_fiber(f"f{i}", {"auth"}) for i in range(4)]
        typed = {
            "f0": _typed("f0", MemoryType.FACT),
            "f1": _typed("f1", MemoryType.FACT),
            "f2": _typed("f2", MemoryType.FACT),
            "f3": _typed("f3", MemoryType.DECISION),  # held out
        }
        candidate = mine_rule_candidates(fibers, typed, min_support=3)[0]
        assert candidate.held_out_ids == ("f3",)
        assert candidate.label == "fact"

    def test_min_support_counts_support_examples(self) -> None:
        fibers = [_fiber(f"f{i}", {"auth"}) for i in range(3)]
        typed = {f.id: _typed(f.id) for f in fibers}
        # 3 members but only 2 support examples after the held-out split.
        assert mine_rule_candidates(fibers, typed, min_support=3) == ()

    def test_inputs_are_not_mutated(self) -> None:
        fibers = [_fiber(f"f{i}", {"auth"}) for i in range(4)]
        typed = {f.id: _typed(f.id) for f in fibers}
        fibers_before = list(fibers)
        typed_before = dict(typed)
        mine_rule_candidates(fibers, typed, min_support=2)
        assert fibers == fibers_before
        assert typed == typed_before

    def test_cap_is_enforced(self) -> None:
        fibers = [_fiber(f"f{i}", {f"tag-{i % 5}"}) for i in range(20)]
        typed = {f.id: _typed(f.id) for f in fibers}
        assert len(mine_rule_candidates(fibers, typed, min_support=2, max_candidates=3)) == 3


class TestAcceptance:
    def _candidate(self, held_out: tuple[str, ...] = ("h1",)) -> RuleCandidate:
        return RuleCandidate(
            topic="auth",
            tags=frozenset({"auth"}),
            label="error",
            advice="advice",
            support_ids=("s1", "s2"),
            held_out_ids=held_out,
        )

    def test_baseline_is_the_global_majority(self) -> None:
        typed = {
            "a": _typed("a", MemoryType.FACT),
            "b": _typed("b", MemoryType.FACT),
            "c": _typed("c", MemoryType.ERROR),
        }
        assert baseline_label(typed) == "fact"

    def test_held_out_accuracy_compares_baseline_and_rule(self) -> None:
        typed = {"h1": _typed("h1", MemoryType.ERROR), "h2": _typed("h2", MemoryType.FACT)}
        baseline, rule = held_out_accuracy(
            self._candidate(("h1", "h2")), typed, baseline_label="fact"
        )
        assert baseline == 0.5
        assert rule == 0.5

    def test_held_out_accuracy_measures_the_global_baseline_on_held_out(self) -> None:
        typed = {
            "h1": _typed("h1", MemoryType.ERROR),
            "h2": _typed("h2", MemoryType.ERROR),
            "h3": _typed("h3", MemoryType.FACT),
        }
        baseline, rule = held_out_accuracy(
            self._candidate(("h1", "h2", "h3")), typed, baseline_label="fact"
        )
        assert abs(baseline - 1 / 3) < 1e-9
        assert abs(rule - 2 / 3) < 1e-9

    def test_accept_requires_strict_gain(self) -> None:
        candidate = self._candidate()
        assert accept_candidate(candidate, baseline=0.5, held_out=0.75) is True
        assert accept_candidate(candidate, baseline=0.5, held_out=0.5) is False
        assert accept_candidate(candidate, baseline=0.5, held_out=0.4) is False

    def test_accept_requires_min_gain(self) -> None:
        candidate = self._candidate()
        assert accept_candidate(candidate, baseline=0.5, held_out=0.55, min_gain=0.1) is False
        assert accept_candidate(candidate, baseline=0.5, held_out=0.7, min_gain=0.1) is True

    def test_empty_held_out_is_rejected(self) -> None:
        assert accept_candidate(self._candidate(()), baseline=0.0, held_out=1.0) is False


class TestRuleMetadata:
    def _rule(self) -> Rule:
        return Rule(
            fiber_id="f1",
            topic="auth",
            advice="Check the token before the request.",
            support=4,
            accuracy=0.75,
            strength=0.6,
            last_reinforced_at=utcnow(),
        )

    def test_round_trip(self) -> None:
        rule = self._rule()
        fiber = _fiber("f1")
        fiber = Fiber(
            id=fiber.id,
            neuron_ids=fiber.neuron_ids,
            synapse_ids=fiber.synapse_ids,
            anchor_neuron_id=fiber.anchor_neuron_id,
            metadata={"_rule": rule_metadata(rule)},
        )
        assert rule_from_fiber(fiber) == rule

    def test_malformed_metadata_returns_none(self) -> None:
        for metadata in (
            {},
            {"_rule": "not-a-dict"},
            {"_rule": {"topic": "", "advice": "x"}},
            {"_rule": {"topic": "auth", "advice": ""}},
            {"_rule": {"topic": "auth", "advice": "x"}, "_rule_expired": True},
        ):
            fiber = Fiber(
                id="f1",
                neuron_ids={"n1"},
                synapse_ids=set(),
                anchor_neuron_id="n1",
                metadata=metadata,
            )
            assert rule_from_fiber(fiber) is None

    def test_garbage_values_are_bounded(self) -> None:
        fiber = Fiber(
            id="f1",
            neuron_ids={"n1"},
            synapse_ids=set(),
            anchor_neuron_id="n1",
            metadata={
                "_rule": {
                    "topic": "auth",
                    "advice": "x" * 1_000,
                    "support": "many",
                    "accuracy": float("nan"),
                    "strength": 99,
                    "last_reinforced_at": "not-a-date",
                }
            },
        )
        rule = rule_from_fiber(fiber)
        assert rule is not None
        assert len(rule.advice) == 200
        assert rule.support == 0
        assert rule.accuracy == 0.0
        assert rule.strength == 1.0
        assert rule.last_reinforced_at == fiber.created_at


class TestDecay:
    def _rule(self, *, strength: float, days_old: float, now: datetime | None = None) -> Rule:
        ref = now or utcnow()
        return Rule(
            fiber_id="f1",
            topic="auth",
            advice="advice",
            support=1,
            accuracy=0.5,
            strength=strength,
            last_reinforced_at=ref - timedelta(days=days_old),
        )

    def test_half_life_halves_strength(self) -> None:
        now = utcnow()
        rule = self._rule(strength=0.8, days_old=30, now=now)
        kept = decay_rules([rule], reference_time=now, half_life_days=30.0, min_strength=0.1)
        assert len(kept) == 1
        assert abs(kept[0].strength - 0.4) < 1e-9

    def test_below_floor_is_dropped(self) -> None:
        now = utcnow()
        rule = self._rule(strength=0.1, days_old=30, now=now)
        assert decay_rules([rule], reference_time=now, min_strength=0.2) == ()

    def test_future_timestamp_clamps_instead_of_strengthening(self) -> None:
        now = utcnow()
        rule = self._rule(strength=0.5, days_old=-10, now=now)
        kept = decay_rules([rule], reference_time=now)
        assert abs(kept[0].strength - 0.5) < 1e-9

    def test_reinforce_resets_the_clock(self) -> None:
        now = utcnow()
        rule = self._rule(strength=0.5, days_old=10, now=now)
        reinforced = reinforce_rule(rule, reference_time=now)
        assert abs(reinforced.strength - 0.7) < 1e-9
        assert reinforced.last_reinforced_at == now
