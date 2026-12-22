"""Tests for the end-to-end recall context cap (P1-T3)."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from neural_memory.core.brain import BrainConfig
from neural_memory.engine.recall_contract import (
    ContextPiece,
    ContractInput,
    RecallMode,
    apply_context_contract,
    select_mode,
)
from neural_memory.engine.retrieval_types import DepthLevel, RetrievalResult, Subgraph
from neural_memory.mcp.recall_handler import (
    _contract_input_from_result,
    _hot_memory_limit,
    _optimized_context_pieces,
    _recall_pieces,
    _split_context_items,
)
from neural_memory.unified_config import BrainSettings


def _item(
    content: str = "memory",
    *,
    tier: str = "warm",
    fidelity: str = "full",
    unreliable: bool = False,
    confidence: float | None = None,
    superseded_by: str = "",
) -> Any:
    return SimpleNamespace(
        content=content,
        tier=tier,
        fidelity_level=fidelity,
        unreliable=unreliable,
        confidence=confidence,
        superseded_by=superseded_by,
    )


class TestOptimizedContextPieces:
    def test_one_piece_per_item_and_fiber_outranks_hot(self) -> None:
        pieces = _optimized_context_pieces([_item("warm one"), _item("hot one", tier="hot")])
        assert [p.kind for p in pieces] == ["fiber", "hot"]
        assert pieces[0].priority > pieces[1].priority

    def test_proactive_and_ghost_priorities(self) -> None:
        pieces = _optimized_context_pieces(
            [_item("main")],
            corrections_text="fix",
            topic_context_text="topic",
            signals_text="signal",
            session_summary_text="summary",
            ghost_items=[_item("faded", fidelity="ghost")],
        )
        kinds = [p.kind for p in pieces]
        assert kinds == ["proactive", "proactive", "proactive", "corrections", "fiber", "ghost"]
        priorities = {p.kind: p.priority for p in pieces}
        assert priorities["ghost"] < priorities["proactive"] < priorities["corrections"]
        assert priorities["fiber"] > priorities["corrections"]

    def test_skips_empty_sections(self) -> None:
        pieces = _optimized_context_pieces([], corrections_text="", topic_context_text="")
        assert pieces == []

    def test_item_formatting_matches_legacy_output(self) -> None:
        pieces = _optimized_context_pieces(
            [_item("content", tier="hot", unreliable=True, confidence=0.5)]
        )
        assert pieces[0].text == "- [HOT] [UNRELIABLE] content (confidence: 50%)"


class TestContractInputFromResult:
    def _result(self, **overrides: Any) -> Any:
        metadata = {
            "query_intent": "ask_why",
            "anchors_found": 3,
            "intersections": 1,
            "cascade_gate_reason": "exact_high_margin",
        }
        metadata.update(overrides.pop("metadata", {}))
        base = {
            "metadata": metadata,
            "synthesis_method": "single",
            "depth_used": 1,
        }
        base.update(overrides)
        return SimpleNamespace(**base)

    def test_parses_metadata(self) -> None:
        inp = _contract_input_from_result(self._result(), raw_depth=3)
        assert inp.requested_depth.value == 3
        assert inp.intent == "ask_why"
        assert inp.sufficient is True
        assert inp.anchor_count == 3
        assert inp.intersection_count == 1
        assert inp.cascade_exact_exit is True

    def test_insufficient_signal_marks_not_sufficient(self) -> None:
        inp = _contract_input_from_result(
            self._result(synthesis_method="insufficient_signal"), raw_depth=None
        )
        assert inp.sufficient is False
        assert inp.requested_depth is None

    def test_bad_raw_depth_is_none(self) -> None:
        assert _contract_input_from_result(self._result(), raw_depth=99).requested_depth is None
        assert _contract_input_from_result(self._result(), raw_depth="3").requested_depth is None


class TestHotMemoryLimit:
    def test_default(self) -> None:
        assert _hot_memory_limit(BrainConfig()) == 10

    def test_capped_by_absolute_ceiling(self) -> None:
        assert _hot_memory_limit(BrainConfig().with_updates(max_hot_context_memories=500)) == 50

    def test_negative_is_zero(self) -> None:
        assert _hot_memory_limit(BrainConfig().with_updates(max_hot_context_memories=-1)) == 0

    def test_bad_value_falls_back(self) -> None:
        broken = SimpleNamespace(max_hot_context_memories="lots")
        assert _hot_memory_limit(broken) == 10


class TestMetadataTruth:
    def test_familiarity_metadata_vetoes_deep(self) -> None:
        result = SimpleNamespace(
            metadata={
                "query_intent": "ask_why",
                "recall_sufficient": False,
                "recall_anchor_count": 2,
                "recall_intersection_count": 0,
                "recall_exact_exit": False,
                "familiarity_fallback": True,
            },
            synthesis_method="familiarity",
        )
        inp = _contract_input_from_result(result, raw_depth=None)
        assert inp.sufficient is False
        assert select_mode(inp) == (RecallMode.DEFAULT, None)


class TestSplitContextItems:
    def test_splits_bullets_into_whole_items(self) -> None:
        text = "## Relevant Memories\n- one\n- two\n\n## Related\n- three"
        assert _split_context_items(text) == [
            "## Relevant Memories",
            "- one",
            "- two",
            "## Related",
            "- three",
        ]

    def test_recall_pieces_prioritize_answer_and_demote_global(self) -> None:
        pieces = _recall_pieces("first item\n\n[global] second item")
        assert [p.priority for p in pieces] == [70, 30]

    def test_empty_text(self) -> None:
        assert _split_context_items("") == []
        assert _recall_pieces("") == []


class TestApplyContextContract:
    def _pieces(self, count: int, tokens: int = 100) -> list[Any]:
        from neural_memory.engine.recall_contract import ContextPiece

        return [
            ContextPiece(text=f"p{i}", kind="fiber", priority=60, tokens=tokens)
            for i in range(count)
        ]

    def test_context_mode_is_default_and_capped(self) -> None:
        contracted = apply_context_contract(
            self._pieces(20),
            contract_input=ContractInput(None, "", True, 0, 0, False),
            resolved_depth=1,  # type: ignore[arg-type]
            requested_max_tokens=None,
            config=BrainConfig(),
        )
        assert contracted.mode is RecallMode.DEFAULT
        assert contracted.tokens <= 1200
        assert contracted.max_context_tokens == 1200

    def test_insufficient_vetoes_deep_even_with_two_anchors(self) -> None:
        contracted = apply_context_contract(
            self._pieces(1),
            contract_input=ContractInput(None, "ask_why", False, 2, 0, False),
            resolved_depth=1,  # type: ignore[arg-type]
            requested_max_tokens=None,
            config=BrainConfig(),
        )
        assert contracted.mode is RecallMode.DEFAULT
        assert contracted.deep_trigger is None

    def test_deep_trigger_on_causal_intent(self) -> None:
        contracted = apply_context_contract(
            self._pieces(1),
            contract_input=ContractInput(None, "ask_why", True, 1, 1, False),
            resolved_depth=1,  # type: ignore[arg-type]
            requested_max_tokens=None,
            config=BrainConfig(),
        )
        assert contracted.mode is RecallMode.DEEP
        assert contracted.max_context_tokens == 8000

    def test_kept_kinds_are_reported(self) -> None:
        contracted = apply_context_contract(
            self._pieces(2),
            contract_input=ContractInput(None, "", True, 0, 0, False),
            resolved_depth=1,  # type: ignore[arg-type]
            requested_max_tokens=None,
            config=BrainConfig(),
        )
        assert contracted.kept_kinds == ("fiber", "fiber")

    def test_hot_share_is_enforced(self) -> None:
        pieces = [
            ContextPiece(text="h1", kind="hot", priority=80, tokens=200),
            ContextPiece(text="h2", kind="hot", priority=80, tokens=200),
            ContextPiece(text="f", kind="fiber", priority=90, tokens=10),
        ]
        contracted = apply_context_contract(
            pieces,
            contract_input=ContractInput(None, "", True, 0, 0, False),
            resolved_depth=DepthLevel.CONTEXT,
            requested_max_tokens=None,
            config=BrainConfig(),
        )
        assert contracted.kept_kinds.count("hot") == 1
        assert "fiber" in contracted.kept_kinds


class TestBrainSettingsRoundTrip:
    def test_new_brain_config_keys_survive_extras(self) -> None:
        settings = BrainSettings.from_dict(
            {
                "max_context_tokens": 1500,
                "default_recall_token_cap": 900,
                "deep_recall_token_cap": 5000,
                "hot_context_token_share": 0.4,
                "max_hot_context_memories": 6,
            }
        )
        kwargs = settings.to_brain_config_kwargs()
        assert kwargs["default_recall_token_cap"] == 900
        assert kwargs["deep_recall_token_cap"] == 5000
        assert kwargs["hot_context_token_share"] == 0.4
        assert kwargs["max_hot_context_memories"] == 6
        restored = BrainSettings.from_dict(settings.to_dict())
        assert restored.extras["default_recall_token_cap"] == 900

    def test_unknown_extras_are_dropped(self) -> None:
        settings = BrainSettings.from_dict({"not_a_real_setting": 1})
        assert "not_a_real_setting" not in settings.to_brain_config_kwargs()


class TestRecallHandlerIntegration:
    """Exercise the real _recall choke point with a stubbed pipeline."""

    def _server(self) -> Any:
        from neural_memory.mcp.server import MCPServer
        from neural_memory.unified_config import (
            BudgetRetrievalConfig,
            EncryptionConfig,
            ToolTierConfig,
        )

        with patch("neural_memory.mcp.server.get_config") as mock_cfg:
            mock_cfg.return_value = MagicMock(
                current_brain="test",
                tool_tier=ToolTierConfig(tier="full"),
                budget=BudgetRetrievalConfig(),
                auto=MagicMock(enabled=False),
                encryption=EncryptionConfig(enabled=False),
                data_dir=MagicMock(),
            )
            return MCPServer()

    def _patches(self, server: Any, storage: Any) -> Any:
        return (
            patch.object(server, "get_storage", return_value=storage),
            patch.object(server, "_get_active_session", return_value=None),
            patch.object(server, "_check_surface_depth", return_value=(None, None)),
            patch.object(server, "_passive_capture", return_value=None),
            patch.object(server, "_fire_eternal_trigger"),
            patch.object(server, "_check_maintenance", return_value=None),
            patch.object(server, "_get_maintenance_hint", return_value=None),
            patch.object(server, "get_update_hint", return_value=None),
            patch.object(server, "_check_onboarding", return_value=None),
            patch.object(server, "_check_cross_language_hint", return_value=None),
            patch.object(server, "_surface_pending_alerts", return_value={}),
            patch.object(server, "_record_tool_action"),
        )

    @pytest.mark.asyncio
    async def test_recall_context_is_capped_at_handler_level(self) -> None:
        server = self._server()
        config = BrainConfig(default_recall_token_cap=100)
        storage = AsyncMock()
        storage.brain_id = "brain-1"
        storage.get_brain = AsyncMock(return_value=MagicMock(id="brain-1", config=config))

        long_context = "\n".join(
            f"- memory item number {i} with several extra words inside" for i in range(50)
        )
        result_mock = RetrievalResult(
            answer=None,
            confidence=0.8,
            depth_used=DepthLevel.CONTEXT,
            neurons_activated=3,
            fibers_matched=[],
            subgraph=Subgraph(neuron_ids=[], synapse_ids=[], anchor_ids=[]),
            context=long_context,
            latency_ms=1.0,
            tokens_used=400,
            metadata={
                "query_intent": "recall",
                "recall_sufficient": True,
                "recall_anchor_count": 1,
                "recall_intersection_count": 1,
                "recall_exact_exit": False,
            },
        )

        from contextlib import ExitStack

        with ExitStack() as stack:
            for ctx in self._patches(server, storage):
                stack.enter_context(ctx)
            pipeline_cls = stack.enter_context(
                patch("neural_memory.engine.retrieval.ReflexPipeline")
            )
            pipeline = AsyncMock()
            pipeline.query = AsyncMock(return_value=result_mock)
            pipeline_cls.return_value = pipeline
            response = await server._recall({"query": "test query"})

        assert response["context_tokens"] <= 100
        assert response["context_dropped_tokens"] > 0
        assert len(response["answer"].splitlines()) < 50

    @pytest.mark.asyncio
    async def test_cross_brain_response_is_capped(self) -> None:
        server = self._server()
        config = BrainConfig(default_recall_token_cap=100)
        storage = AsyncMock()
        storage.brain_id = "brain-1"
        storage.get_brain = AsyncMock(return_value=MagicMock(id="brain-1", config=config))

        with (
            patch.object(server, "get_storage", return_value=storage),
            patch.object(server, "_cross_brain_recall", return_value={"answer": "word " * 200}),
        ):
            response = await server._recall({"query": "q", "brains": ["other"]})

        assert response["context_tokens"] <= 100
        assert response["context_dropped_tokens"] > 0
        assert len(response["answer"].split()) < 200
