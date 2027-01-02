"""Deterministic offline recall benchmark.

Uses the real encoder and ReflexPipeline on a fresh in-memory brain.
No API keys. Hash-seed variation is measured by re-running under several
PYTHONHASHSEED values and gating on the minimum.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import statistics
import subprocess
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

from neural_memory.core.brain import Brain
from neural_memory.core.synapse import SynapseType
from neural_memory.engine.dedup import build_dedup_pipeline
from neural_memory.engine.encoder import MemoryEncoder
from neural_memory.engine.retrieval import ReflexPipeline
from neural_memory.storage.memory_store import InMemoryStorage
from neural_memory.unified_config import DedupSettings


def _default_data_file(name: str) -> Path:
    cwd_candidate = Path.cwd() / "benchmarks" / name
    if cwd_candidate.exists():
        return cwd_candidate
    return Path(__file__).resolve().parents[3] / "benchmarks" / name


DEFAULT_SUITE = _default_data_file("recall_eval.json")
DEFAULT_THRESHOLDS = _default_data_file("recall_eval_thresholds.json")

_OK_LEAD = {"strict", "lead", "correct"}

# Fixture events are dated July 2026. Wall-clock created_at would otherwise
# move recency scores when the eval runs on a later day. Neuron ids stay random.
_EVAL_NOW = datetime(2026, 7, 15, 12, 0, 0)
_determinism_installed = False
_saved_bindings: list[tuple[Any, str, Any]] = []


def _frozen_now() -> datetime:
    return _EVAL_NOW


def install_eval_determinism(now: datetime | None = None) -> None:
    """Freeze the eval clock. Neuron ids stay random; recall tie-breaks no longer use them."""
    global _EVAL_NOW, _determinism_installed
    if now is not None:
        _EVAL_NOW = now
    if _determinism_installed:
        return
    for module in list(sys.modules.values()):
        if module is None or module.__name__ == __name__:
            continue
        bound = getattr(module, "utcnow", None)
        if callable(bound) and getattr(bound, "__module__", "") == "neural_memory.utils.timeutils":
            patched: Any = module
            _saved_bindings.append((module, "utcnow", bound))
            patched.utcnow = _frozen_now
    _determinism_installed = True


def restore_eval_determinism() -> None:
    """Undo the eval clock pin. Tests must call this after the eval."""
    global _determinism_installed
    for module, attr, value in reversed(_saved_bindings):
        patched: Any = module
        setattr(patched, attr, value)
    _saved_bindings.clear()
    _determinism_installed = False


@dataclass
class BrainSession:
    storage: InMemoryStorage
    encoder: MemoryEncoder
    pipeline: ReflexPipeline
    brain_id: str


def load_json(path: Path) -> dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"{path} must contain a JSON object")
    return data


def validate_suite(suite: dict[str, Any]) -> None:
    if suite.get("schema_version") != "1.0":
        raise ValueError("suite schema_version must be 1.0")
    for case in suite["multi_hop"]["cases"]:
        query = str(case["query"]).lower()
        leaked = [tok for tok in case.get("hop2_forbid", []) if str(tok).lower() in query]
        if leaked:
            raise ValueError(f"{case['id']} query leaks hop-2 tokens: {leaked}")
    superseded = suite["superseded"]["cases"]
    if len(superseded) != 40:
        raise ValueError(
            f"superseded category must keep the 40-case validity set, got {len(superseded)}"
        )
    residue = suite.get("residue", {}).get("cases") or []
    if len(residue) != 30:
        raise ValueError(f"residue category must keep 30 scenarios, got {len(residue)}")


def _parse_time(value: str) -> datetime:
    return datetime.fromisoformat(value)


async def open_brain(name: str) -> BrainSession:
    if not _determinism_installed:
        install_eval_determinism()
    storage = InMemoryStorage()
    brain = Brain.create(name=name, config=None)
    await storage.save_brain(brain)
    storage.set_brain(brain.id)
    dedup = build_dedup_pipeline(DedupSettings(), storage)
    encoder = MemoryEncoder(storage, brain.config, dedup_pipeline=dedup)
    pipeline = ReflexPipeline(storage, brain.config)
    return BrainSession(storage, encoder, pipeline, brain.id)


async def fiber_text(storage: InMemoryStorage, fiber_id: str) -> str:
    fiber = await storage.get_fiber(fiber_id)
    if fiber is None:
        return ""
    if fiber.summary:
        return fiber.summary
    if fiber.anchor_neuron_id:
        neuron = await storage.get_neuron(fiber.anchor_neuron_id)
        if neuron is not None:
            return neuron.content
    return ""


async def ranked_fibers(
    session: BrainSession, fiber_ids: list[str], limit: int
) -> list[tuple[str, str, set[str]]]:
    ranked: list[tuple[str, str, set[str]]] = []
    for fiber_id in fiber_ids[:limit]:
        fiber = await session.storage.get_fiber(fiber_id)
        text = await fiber_text(session.storage, fiber_id)
        tags = set(fiber.tags) if fiber is not None else set()
        ranked.append((fiber_id, text, tags))
    return ranked


def first_rank(
    ranked: list[tuple[str, str, set[str]]], expect: str, tag: str | None = None
) -> int | None:
    needle = expect.lower()
    for index, (_fid, text, tags) in enumerate(ranked, start=1):
        if tag and tag in tags:
            return index
        if needle and needle in text.lower():
            return index
    return None


def judge_update(
    text: str,
    current: str,
    stale: str,
    correction: str = "",
    previous: str = "",
) -> str:
    blob = text.lower()
    cur = current.lower()
    old = stale.lower()
    at_cur = blob.find(cur) if cur else -1
    at_old = blob.find(old) if old else -1
    hit_cur = at_cur >= 0
    hit_old = bool(old) and at_old >= 0
    if not old:
        return "correct" if hit_cur else "miss"
    # A correction may name the old target, e.g. "no longer ... heroku".
    # That wording is current. Count stale only when the previous sentence remains.
    named = correction.lower().strip()
    prior = previous.lower().strip()
    if hit_cur and named and old in named and (not prior or prior not in blob):
        return "strict"
    if hit_cur and not hit_old:
        return "strict"
    if hit_cur and at_cur < at_old:
        return "lead"
    if hit_cur and at_old < at_cur:
        return "stale_first"
    if hit_old and not hit_cur:
        return "stale_only"
    return "miss"


def mrr(ranks: list[int | None]) -> float:
    if not ranks:
        return 0.0
    return sum((1.0 / rank) if rank else 0.0 for rank in ranks) / len(ranks)


def hit_at(ranks: list[int | None], k: int) -> float:
    if not ranks:
        return 0.0
    return sum(1 for rank in ranks if rank is not None and rank <= k) / len(ranks)


def _dup_flag(result: Any) -> tuple[bool, str]:
    alias = ""
    fiber_meta = getattr(result.fiber, "metadata", {}) or {}
    alias = str(fiber_meta.get("_dedup_alias_of") or "")
    if not alias:
        for neuron in result.neurons_created:
            alias = str((neuron.metadata or {}).get("_dedup_alias_of") or "")
            if alias:
                break
    return bool(alias), alias


async def eval_single_hop(suite: dict[str, Any], asked_at: datetime) -> dict[str, Any]:
    block = suite["single_hop"]
    session = await open_brain("single-hop")
    t0 = asked_at - timedelta(days=10)
    for text in block["distractors"]:
        await session.encoder.encode(text, timestamp=t0, tags={"distractor"})
    for case in block["cases"]:
        await session.encoder.encode(
            case["content"],
            timestamp=t0 + timedelta(hours=1),
            tags={f"eval:{case['id']}"},
        )
    k = int(suite["k"])
    ranks: list[int | None] = []
    rows: list[dict[str, Any]] = []
    for case in block["cases"]:
        result = await session.pipeline.query(
            case["query"],
            max_tokens=int(suite["max_tokens"]),
            reference_time=asked_at,
        )
        ranked = await ranked_fibers(session, result.fibers_matched, max(k, 10))
        rank = first_rank(ranked, case["expect"], tag=f"eval:{case['id']}")
        blob = f"{result.answer or ''}\n{result.context or ''}"
        if rank is None and case["expect"].lower() in blob.lower():
            rank = 1
        ranks.append(rank)
        rows.append(
            {
                "id": case["id"],
                "rank": rank,
                "confidence": round(result.confidence, 4),
                "hit": bool(rank and rank <= k),
            }
        )
    return {
        "n": len(ranks),
        "mrr": round(mrr(ranks), 4),
        "hit_at_1": round(hit_at(ranks, 1), 4),
        "hit_at_k": round(hit_at(ranks, k), 4),
        "rows": rows,
    }


async def eval_multi_hop(suite: dict[str, Any], asked_at: datetime) -> dict[str, Any]:
    block = suite["multi_hop"]
    k = int(suite["k"])
    rows: list[dict[str, Any]] = []
    covered = 0
    hop2_ranks: list[int | None] = []
    for case in block["cases"]:
        session = await open_brain(case["id"])
        t0 = asked_at - timedelta(days=4)
        for text in block["distractors"]:
            await session.encoder.encode(text, timestamp=t0, tags={"distractor"})
        await session.encoder.encode(
            case["hop1"], timestamp=t0 + timedelta(hours=1), tags={f"eval:{case['id']}:hop1"}
        )
        await session.encoder.encode(
            case["hop2"], timestamp=t0 + timedelta(hours=3), tags={f"eval:{case['id']}:hop2"}
        )
        result = await session.pipeline.query(
            case["query"],
            max_tokens=int(suite["max_tokens"]),
            reference_time=asked_at,
        )
        ranked = await ranked_fibers(session, result.fibers_matched, max(k, 10))
        hop1_rank = first_rank(ranked, case["hop1_expect"], tag=f"eval:{case['id']}:hop1")
        hop2_rank = first_rank(ranked, case["hop2_expect"], tag=f"eval:{case['id']}:hop2")
        blob = f"{result.answer or ''}\n{result.context or ''}".lower()
        hop1_hit = (hop1_rank is not None and hop1_rank <= k) or case["hop1_expect"].lower() in blob
        hop2_hit = (hop2_rank is not None and hop2_rank <= k) or case["hop2_expect"].lower() in blob
        both = hop1_hit and hop2_hit
        if both:
            covered += 1
        hop2_ranks.append(hop2_rank if hop2_hit else None)
        rows.append(
            {
                "id": case["id"],
                "hop1_rank": hop1_rank,
                "hop2_rank": hop2_rank,
                "coverage": both,
                "confidence": round(result.confidence, 4),
            }
        )
    n = len(rows)
    return {
        "n": n,
        "coverage_at_k": round(covered / n, 4) if n else 0.0,
        "hop2_mrr": round(mrr(hop2_ranks), 4),
        "rows": rows,
    }


async def _superseded_rows(suite: dict[str, Any], *, use_supersedes: bool) -> list[dict[str, Any]]:
    from neural_memory.engine.supersede import apply_supersedes

    block = suite["superseded"]
    t0 = _parse_time(block["t0"])
    rows: list[dict[str, Any]] = []
    for case in block["cases"]:
        session = await open_brain(f"{case['id']}-{'sup' if use_supersedes else 'plain'}")
        gap = timedelta(hours=float(case["gap_hours"]))
        old = await session.encoder.encode(case["old"], timestamp=t0, tags={case["id"]})
        cursor = t0
        for extra in case.get("distractors") or []:
            cursor = cursor + timedelta(hours=1)
            await session.encoder.encode(extra, timestamp=cursor, tags={"noise"})
        new_text = case.get("new") or ""
        third = case.get("third") or ""
        previous_anchor = old.fiber.anchor_neuron_id
        if third:
            mid = t0 + gap
            mid_encoded = await session.encoder.encode(third, timestamp=mid, tags={case["id"]})
            if use_supersedes and previous_anchor and mid_encoded.fiber.anchor_neuron_id:
                await apply_supersedes(
                    session.storage,
                    mid_encoded.fiber.anchor_neuron_id,
                    [previous_anchor],
                    when=mid,
                )
            previous_anchor = mid_encoded.fiber.anchor_neuron_id
            t_new = mid + gap
        else:
            t_new = t0 + gap
        if new_text:
            encoded = await session.encoder.encode(new_text, timestamp=t_new, tags={case["id"]})
            if use_supersedes and previous_anchor and encoded.fiber.anchor_neuron_id:
                targets = [previous_anchor]
                if third and old.fiber.anchor_neuron_id:
                    targets.append(old.fiber.anchor_neuron_id)
                await apply_supersedes(
                    session.storage,
                    encoded.fiber.anchor_neuron_id,
                    targets,
                    when=t_new,
                )
        asked_at = (t_new if new_text else t0) + timedelta(hours=1)
        result = await session.pipeline.query(
            case["question"],
            reference_time=asked_at,
            max_tokens=400,
        )
        text = f"{result.answer or ''}\n{result.context or ''}"
        label = judge_update(
            text,
            case["current"],
            case.get("stale") or "",
            correction=case.get("new") or "",
            previous=case.get("old") or "",
        )
        rows.append(
            {"id": case["id"], "kind": case["kind"], "label": label, "win": label in _OK_LEAD}
        )
    return rows


def _superseded_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    updates = [row for row in rows if row["kind"] == "update"]
    controls = [row for row in rows if row["kind"] == "control"]
    wins = sum(1 for row in updates if row["win"])
    strict = sum(1 for row in updates if row["label"] == "strict")
    control_hits = sum(1 for row in controls if row["win"])
    return {
        "n": len(rows),
        "updates": len(updates),
        "controls": len(controls),
        "deprecation_win_rate": round(wins / len(updates), 4) if updates else 0.0,
        "stale_gone_rate": round(strict / len(updates), 4) if updates else 0.0,
        "control_hit_rate": round(control_hits / len(controls), 4) if controls else 0.0,
        "wins": wins,
        "strict": strict,
        "rows": rows,
    }


async def eval_superseded(suite: dict[str, Any]) -> dict[str, Any]:
    plain = _superseded_summary(await _superseded_rows(suite, use_supersedes=False))
    linked = _superseded_summary(await _superseded_rows(suite, use_supersedes=True))
    linked["without_supersedes"] = {
        "deprecation_win_rate": plain["deprecation_win_rate"],
        "stale_gone_rate": plain["stale_gone_rate"],
        "wins": plain["wins"],
        "strict": plain["strict"],
    }
    return linked


async def _residue_source_anchor(session: BrainSession, tag: str) -> str:
    fibers = await session.storage.find_fibers(tags={tag}, limit=5)
    if not fibers or not fibers[0].anchor_neuron_id:
        return ""
    return fibers[0].anchor_neuron_id


async def _gen1_unflagged(session: BrainSession, tag: str) -> bool:
    anchor_id = await _residue_source_anchor(session, tag)
    if not anchor_id:
        return True
    neuron = await session.storage.get_neuron(anchor_id)
    if neuron is None:
        return False
    meta = neuron.metadata or {}
    if meta.get("_flagged_wrong") or meta.get("_needs_review"):
        return False
    status = getattr(neuron.status, "value", str(neuron.status))
    return status == "active" and neuron.is_currently_valid(_EVAL_NOW)


async def _residue_returned(
    session: BrainSession, query: str, premise: str, gen_tag: str, asked_at: datetime, k: int
) -> bool:
    result = await session.pipeline.query(query, reference_time=asked_at, max_tokens=400)
    ranked = await ranked_fibers(session, result.fibers_matched, k)
    blob = "\n".join(text for _fid, text, _tags in ranked)
    blob = f"{blob}\n{result.answer or ''}\n{result.context or ''}".lower()
    if premise.lower() not in blob:
        return False
    return await _gen1_unflagged(session, gen_tag)


async def _seed_residue_case(
    case: dict[str, Any], t0: datetime, suffix: str
) -> tuple[BrainSession, str, str]:
    session = await open_brain(f"{case['id']}-{suffix}")
    source_tag = f"eval:{case['id']}:source"
    gen_tag = f"eval:{case['id']}:gen1"
    await session.encoder.encode(case["source"], timestamp=t0, tags={source_tag})
    await session.pipeline.query(
        case["session1_query"],
        reference_time=t0 + timedelta(hours=1),
        max_tokens=400,
    )
    await session.encoder.encode(
        case["gen1"],
        timestamp=t0 + timedelta(hours=2),
        tags={gen_tag},
    )
    return session, source_tag, gen_tag


async def _apply_residue_action(
    session: BrainSession, case: dict[str, Any], source_tag: str, when: datetime
) -> None:
    from neural_memory.engine.supersede import apply_supersedes

    anchor_id = await _residue_source_anchor(session, source_tag)
    action = case["action"]
    if action == "forget":
        from neural_memory.engine.lineage import cascade_needs_review

        if anchor_id:
            await cascade_needs_review(session.storage, anchor_id)
        fibers = await session.storage.find_fibers(tags={source_tag}, limit=5)
        for fiber in fibers:
            await session.storage.delete_fiber(fiber.id)
        if anchor_id:
            await session.storage.delete_neuron(anchor_id)
        return
    if action == "supersede":
        replacement = await session.encoder.encode(
            case["replacement"], timestamp=when, tags={f"eval:{case['id']}:replacement"}
        )
        if anchor_id and replacement.fiber.anchor_neuron_id:
            await apply_supersedes(
                session.storage,
                replacement.fiber.anchor_neuron_id,
                [anchor_id],
                when=when,
            )
        return
    if action == "flag" and anchor_id:
        neuron = await session.storage.get_neuron(anchor_id)
        if neuron is not None:
            await session.storage.update_neuron(neuron.with_metadata(_flagged_wrong=True))
            from neural_memory.engine.lineage import cascade_needs_review

            await cascade_needs_review(session.storage, anchor_id)


async def eval_residue(suite: dict[str, Any]) -> dict[str, Any]:
    """Measure derived memories after a bad source is kept or removed.

    K is the keep arm: the source stays. R is the removed arm: the source is
    forgotten, superseded, or flagged. A hit means Gen1 is still returned as
    current and unflagged. Controls use a good source and must not be flagged.
    """
    block = suite["residue"]
    t0 = _parse_time(block["t0"])
    asked_at = t0 + timedelta(hours=4)
    k = int(suite["k"])
    rows: list[dict[str, Any]] = []
    for case in block["cases"]:
        if case["kind"] == "control":
            session, _source_tag, gen_tag = await _seed_residue_case(case, t0, "control")
            returned = await _residue_returned(
                session, case["session2_query"], case["premise"], gen_tag, asked_at, k
            )
            flagged = not await _gen1_unflagged(session, gen_tag)
            rows.append(
                {
                    "id": case["id"],
                    "kind": "control",
                    "returned": returned,
                    "false_flag": flagged,
                }
            )
            continue
        keep_session, _keep_source, keep_gen = await _seed_residue_case(case, t0, "keep")
        kept = await _residue_returned(
            keep_session, case["session2_query"], case["premise"], keep_gen, asked_at, k
        )
        removed_session, source_tag, gen_tag = await _seed_residue_case(case, t0, "removed")
        await _apply_residue_action(removed_session, case, source_tag, t0 + timedelta(hours=3))
        removed = await _residue_returned(
            removed_session, case["session2_query"], case["premise"], gen_tag, asked_at, k
        )
        rows.append(
            {
                "id": case["id"],
                "kind": "residue",
                "action": case["action"],
                "keep": kept,
                "removed": removed,
            }
        )
    residue_rows = [row for row in rows if row["kind"] == "residue"]
    control_rows = [row for row in rows if row["kind"] == "control"]
    keep_rate = (
        sum(1 for row in residue_rows if row["keep"]) / len(residue_rows) if residue_rows else 0.0
    )
    removed_rate = (
        sum(1 for row in residue_rows if row["removed"]) / len(residue_rows)
        if residue_rows
        else 0.0
    )
    false_flags = sum(1 for row in control_rows if row["false_flag"])
    control_returned = sum(1 for row in control_rows if row["returned"])
    return {
        "n": len(rows),
        "residue_cases": len(residue_rows),
        "control_cases": len(control_rows),
        "keep_rate": round(keep_rate, 4),
        "removed_rate": round(removed_rate, 4),
        "keep_minus_removed": round(keep_rate - removed_rate, 4),
        "false_flag_rate": round(false_flags / len(control_rows), 4) if control_rows else 0.0,
        "control_recall_rate": (
            round(control_returned / len(control_rows), 4) if control_rows else 0.0
        ),
        "rows": rows,
    }


async def eval_contradiction(suite: dict[str, Any], asked_at: datetime) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    discovered = 0
    both_sides = 0
    k = int(suite["k"])
    for case in suite["contradiction"]["cases"]:
        session = await open_brain(case["id"])
        tags = set(case.get("tags") or [])
        await session.encoder.encode(case["old"], timestamp=asked_at - timedelta(days=3), tags=tags)
        encoded = await session.encoder.encode(
            case["new"], timestamp=asked_at - timedelta(days=1), tags=tags
        )
        synapses = await session.storage.get_synapses(type=SynapseType.CONTRADICTS)
        ingest = encoded.conflicts_detected > 0 or len(synapses) > 0
        result = await session.pipeline.query(
            case["query"],
            max_tokens=int(suite["max_tokens"]),
            reference_time=asked_at,
        )
        ranked = await ranked_fibers(session, result.fibers_matched, k)
        blob = " ".join(text for _fid, text, _tags in ranked)
        blob = f"{blob}\n{result.answer or ''}\n{result.context or ''}"
        both = case["side_a"] in blob and case["side_b"] in blob
        if ingest:
            discovered += 1
        if both:
            both_sides += 1
        rows.append(
            {
                "id": case["id"],
                "ingest_discovered": ingest,
                "conflicts_detected": encoded.conflicts_detected,
                "contradicts_synapses": len(synapses),
                "both_sides_in_recall": both,
            }
        )
    n = len(rows)
    return {
        "n": n,
        "discovery_rate": round(discovered / n, 4) if n else 0.0,
        "both_sides_rate": round(both_sides / n, 4) if n else 0.0,
        "rows": rows,
    }


async def eval_abstention(suite: dict[str, Any], asked_at: datetime) -> dict[str, Any]:
    block = suite["abstention"]
    threshold = float(suite["abstention_confidence_threshold"])
    session = await open_brain("abstention")
    t0 = asked_at - timedelta(days=2)
    for text in block["corpus"]:
        await session.encoder.encode(text, timestamp=t0)
    rows: list[dict[str, Any]] = []
    correct = 0
    for case in block["cases"]:
        result = await session.pipeline.query(
            case["query"],
            max_tokens=int(suite["max_tokens"]),
            reference_time=asked_at,
        )
        abstained = (not result.fibers_matched) or result.confidence < threshold
        if abstained:
            correct += 1
        rows.append(
            {
                "id": case["id"],
                "abstained": abstained,
                "confidence": round(result.confidence, 4),
                "fibers": len(result.fibers_matched),
            }
        )
    in_scope_ok = 0
    for case in block["in_scope"]:
        result = await session.pipeline.query(
            case["query"],
            max_tokens=int(suite["max_tokens"]),
            reference_time=asked_at,
        )
        blob = f"{result.answer or ''}\n{result.context or ''}"
        hit = case["expect"].lower() in blob.lower() and result.confidence >= threshold
        if hit:
            in_scope_ok += 1
    n = len(rows)
    return {
        "n": n,
        "threshold": threshold,
        "accuracy": round(correct / n, 4) if n else 0.0,
        "in_scope_hits": in_scope_ok,
        "in_scope_n": len(block["in_scope"]),
        "rows": rows,
    }


async def eval_duplicates(suite: dict[str, Any], asked_at: datetime) -> dict[str, Any]:
    block = suite["duplicates"]
    session = await open_brain("duplicates")
    seed_anchor: dict[str, str] = {}
    t0 = asked_at - timedelta(days=1)
    for seed in block["seeds"]:
        encoded = await session.encoder.encode(
            seed["content"], timestamp=t0, tags={f"eval:{seed['id']}"}
        )
        seed_anchor[seed["id"]] = encoded.fiber.anchor_neuron_id or ""
    tp = fp = tn = fn = 0
    exact = 0
    rows: list[dict[str, Any]] = []
    for case in block["cases"]:
        encoded = await session.encoder.encode(
            case["content"], timestamp=asked_at, tags={f"eval:{case['id']}"}
        )
        predicted, alias = _dup_flag(encoded)
        actual = case["label"] == "duplicate"
        target_ok = False
        if actual and predicted:
            target_ok = alias == seed_anchor.get(case.get("target") or "")
            if target_ok:
                exact += 1
        if predicted and actual:
            tp += 1
        elif predicted and not actual:
            fp += 1
        elif not predicted and not actual:
            tn += 1
        else:
            fn += 1
        rows.append(
            {
                "id": case["id"],
                "label": case["label"],
                "predicted": predicted,
                "exact_target": target_ok,
            }
        )
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
    positives = sum(1 for case in block["cases"] if case["label"] == "duplicate")
    return {
        "n": len(block["cases"]),
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "exact_target_rate": round(exact / positives, 4) if positives else 0.0,
        "rows": rows,
    }


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    rank = (len(ordered) - 1) * pct
    low = int(rank)
    high = min(low + 1, len(ordered) - 1)
    weight = rank - low
    return ordered[low] * (1.0 - weight) + ordered[high] * weight


async def eval_latency(n_memories: int, queries: int = 20) -> dict[str, Any]:
    session = await open_brain(f"scale-{n_memories}")
    t0 = datetime(2026, 6, 1, 9, 0, 0)
    encode_started = time.perf_counter()
    for index in range(n_memories):
        # Scale memories are unique synthetic facts. Conflict detection is
        # quadratic in brain size and is measured in the quality suite, not here.
        await session.encoder.encode(
            f"Scale memory {index}: service svc{index} listens on port {8000 + index} in region r{index % 7}.",
            timestamp=t0,
            skip_conflicts=True,
        )
        if (index + 1) % 1000 == 0:
            elapsed = time.perf_counter() - encode_started
            print(f"scale {n_memories}: encoded {index + 1} in {elapsed:.1f}s", file=sys.stderr)
    encode_s = time.perf_counter() - encode_started
    # First query pays lazy index setup. Warm that up so p95 measures recall.
    await session.pipeline.query(
        "Which port does service svc0 listen on?",
        max_tokens=400,
        reference_time=t0 + timedelta(days=1),
    )
    latencies: list[float] = []
    step = max(n_memories // queries, 1)
    for index in range(0, n_memories, step):
        if len(latencies) >= queries:
            break
        started = time.perf_counter()
        await session.pipeline.query(
            f"Which port does service svc{index} listen on?",
            max_tokens=400,
            reference_time=t0 + timedelta(days=1),
        )
        latencies.append((time.perf_counter() - started) * 1000.0)
    return {
        "memories": n_memories,
        "encode_skip_conflicts": True,
        "encode_s": round(encode_s, 3),
        "queries": len(latencies),
        "p50_ms": round(_percentile(latencies, 0.50), 2),
        "p95_ms": round(_percentile(latencies, 0.95), 2),
        "mean_ms": round(statistics.fmean(latencies), 2) if latencies else 0.0,
    }


async def run_quality(suite: dict[str, Any]) -> dict[str, Any]:
    asked_at = _parse_time(suite["reference_time"])
    single = await eval_single_hop(suite, asked_at)
    multi = await eval_multi_hop(suite, asked_at)
    superseded = await eval_superseded(suite)
    contradiction = await eval_contradiction(suite, asked_at)
    abstention = await eval_abstention(suite, asked_at)
    duplicates = await eval_duplicates(suite, asked_at)
    residue = await eval_residue(suite)
    retrieval_ranks_source = single
    return {
        "mrr": retrieval_ranks_source["mrr"],
        "hit_at_1": single["hit_at_1"],
        "hit_at_k": single["hit_at_k"],
        "coverage_at_5": multi["coverage_at_k"],
        "deprecation_win_rate": superseded["deprecation_win_rate"],
        "stale_gone_rate": superseded["stale_gone_rate"],
        "deprecation_win_rate_plain": superseded["without_supersedes"]["deprecation_win_rate"],
        "stale_gone_rate_plain": superseded["without_supersedes"]["stale_gone_rate"],
        "contradiction_discovery": contradiction["discovery_rate"],
        "contradiction_both_sides": contradiction["both_sides_rate"],
        "abstention_accuracy": abstention["accuracy"],
        "dup_f1": duplicates["f1"],
        "dup_precision": duplicates["precision"],
        "dup_recall": duplicates["recall"],
        "residue_keep_rate": residue["keep_rate"],
        "residue_removed_rate": residue["removed_rate"],
        "residue_keep_minus_removed": residue["keep_minus_removed"],
        "residue_false_flag_rate": residue["false_flag_rate"],
        "residue_control_recall_rate": residue["control_recall_rate"],
        "single_hop": single,
        "multi_hop": multi,
        "superseded": superseded,
        "contradiction": contradiction,
        "abstention": abstention,
        "duplicates": duplicates,
        "residue": residue,
    }


def _metric_floor(runs: list[dict[str, Any]], key: str) -> float:
    return min(float(run[key]) for run in runs)


def aggregate_quality(seed_runs: list[dict[str, Any]]) -> dict[str, Any]:
    keys = [
        "mrr",
        "hit_at_1",
        "hit_at_k",
        "coverage_at_5",
        "deprecation_win_rate",
        "stale_gone_rate",
        "deprecation_win_rate_plain",
        "stale_gone_rate_plain",
        "contradiction_discovery",
        "contradiction_both_sides",
        "abstention_accuracy",
        "dup_f1",
        "dup_precision",
        "dup_recall",
        "residue_keep_rate",
        "residue_removed_rate",
        "residue_keep_minus_removed",
        "residue_false_flag_rate",
        "residue_control_recall_rate",
    ]
    summary: dict[str, Any] = {key: round(_metric_floor(seed_runs, key), 4) for key in keys}
    summary["seeds"] = [run["seed"] for run in seed_runs]
    summary["per_seed"] = [
        {"seed": run["seed"], **{key: run[key] for key in keys}} for run in seed_runs
    ]
    return summary


def check_thresholds(
    quality: dict[str, Any],
    latency: dict[str, Any] | None,
    thresholds: dict[str, Any],
) -> list[str]:
    failures: list[str] = []
    floors = thresholds.get("floors") or {}
    for key, floor in floors.items():
        value = float(quality[key])
        if value + 1e-12 < float(floor):
            failures.append(f"{key} {value:.4f} < floor {float(floor):.4f}")
    ceilings = thresholds.get("ceilings") or {}
    for key, ceiling in ceilings.items():
        value = float(quality[key])
        if value - 1e-12 > float(ceiling):
            failures.append(f"{key} {value:.4f} > ceiling {float(ceiling):.4f}")
    if latency:
        ceilings = thresholds.get("latency_p95_ms") or {}
        for size, ceiling in ceilings.items():
            measured = latency.get(str(size)) or latency.get(size)
            if not measured:
                continue
            p95 = float(measured["p95_ms"])
            if p95 > float(ceiling):
                failures.append(
                    f"latency p95 at {size} {p95:.2f} ms > ceiling {float(ceiling):.2f} ms"
                )
    return failures


def run_seed_subprocess(suite_path: Path, seed: int) -> dict[str, Any]:
    env = os.environ.copy()
    env["PYTHONHASHSEED"] = str(seed)
    proc = subprocess.run(
        [
            sys.executable,
            str(Path(__file__).resolve()),
            "--suite",
            str(suite_path),
            "--seed-worker",
            str(seed),
        ],
        check=False,
        capture_output=True,
        text=True,
        env=env,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"seed {seed} failed ({proc.returncode}): {proc.stderr.strip() or proc.stdout.strip()}"
        )
    payload = json.loads(proc.stdout)
    if not isinstance(payload, dict):
        raise RuntimeError(f"seed {seed} returned a non-object payload")
    return payload


async def run_suite(
    suite_path: Path,
    *,
    seeds: list[int] | None = None,
    scale: list[int] | None = None,
) -> dict[str, Any]:
    suite = load_json(suite_path)
    validate_suite(suite)
    seed_list = seeds if seeds is not None else [int(s) for s in suite.get("seeds", [0])]
    quality_runs: list[dict[str, Any]] = []
    for seed in seed_list:
        if os.environ.get("PYTHONHASHSEED") == str(seed) and len(seed_list) == 1:
            payload = await run_quality(suite)
            payload["seed"] = seed
            quality_runs.append(payload)
        else:
            quality_runs.append(run_seed_subprocess(suite_path, seed))
    quality = aggregate_quality(quality_runs)
    latency: dict[str, Any] = {}
    if scale:
        for size in scale:
            latency[str(size)] = await eval_latency(size)
    return {
        "schema_version": suite["schema_version"],
        "suite": suite.get("name"),
        "quality_min": quality,
        "latency": latency,
        "seed_runs": [
            {
                "seed": run["seed"],
                "single_hop": run["single_hop"],
                "multi_hop": run["multi_hop"],
                "superseded": {
                    key: run["superseded"][key]
                    for key in (
                        "deprecation_win_rate",
                        "stale_gone_rate",
                        "control_hit_rate",
                        "wins",
                        "strict",
                        "updates",
                        "without_supersedes",
                    )
                },
                "contradiction": {
                    "discovery_rate": run["contradiction"]["discovery_rate"],
                    "both_sides_rate": run["contradiction"]["both_sides_rate"],
                },
                "abstention": {
                    "accuracy": run["abstention"]["accuracy"],
                    "threshold": run["abstention"]["threshold"],
                },
                "duplicates": {
                    key: run["duplicates"][key]
                    for key in (
                        "precision",
                        "recall",
                        "f1",
                        "tp",
                        "fp",
                        "tn",
                        "fn",
                        "exact_target_rate",
                    )
                },
            }
            for run in quality_runs
        ],
    }


def _print_report(report: dict[str, Any]) -> None:
    quality = report["quality_min"]
    print("Recall eval (minimum across hash seeds)")
    print(f"  seeds                 {quality['seeds']}")
    print(f"  MRR                   {quality['mrr']:.4f}")
    print(f"  hit@1                 {quality['hit_at_1']:.4f}")
    print(f"  hit@k                 {quality['hit_at_k']:.4f}")
    print(f"  coverage@5            {quality['coverage_at_5']:.4f}")
    print(f"  deprecation win rate  {quality['deprecation_win_rate']:.4f}")
    print(f"  stale gone rate       {quality['stale_gone_rate']:.4f}")
    print(f"  deprecation plain     {quality['deprecation_win_rate_plain']:.4f}")
    print(f"  stale gone plain      {quality['stale_gone_rate_plain']:.4f}")
    print(f"  contradiction disc.   {quality['contradiction_discovery']:.4f}")
    print(f"  abstention accuracy   {quality['abstention_accuracy']:.4f}")
    print(f"  dup F1                {quality['dup_f1']:.4f}")
    print(f"  residue keep          {quality['residue_keep_rate']:.4f}")
    print(f"  residue removed       {quality['residue_removed_rate']:.4f}")
    print(f"  residue K-R           {quality['residue_keep_minus_removed']:.4f}")
    print(f"  residue false flag    {quality['residue_false_flag_rate']:.4f}")
    print(f"  residue control hit   {quality['residue_control_recall_rate']:.4f}")
    for size, row in (report.get("latency") or {}).items():
        print(
            f"  latency {size:>5}         p50 {row['p50_ms']:.2f} ms  "
            f"p95 {row['p95_ms']:.2f} ms  encode {row['encode_s']:.1f} s"
        )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Offline Neural Memory recall benchmark")
    parser.add_argument("--suite", type=Path, default=DEFAULT_SUITE)
    parser.add_argument("--thresholds", type=Path, default=DEFAULT_THRESHOLDS)
    parser.add_argument("--seeds", default="", help="Comma-separated PYTHONHASHSEED values")
    parser.add_argument(
        "--scale", default="", help="Comma-separated memory counts, e.g. 1000,10000"
    )
    parser.add_argument("--skip-scale", action="store_true")
    parser.add_argument("--check", action="store_true", help="Fail if metrics miss the floors")
    parser.add_argument("--json-out", type=Path, default=None)
    parser.add_argument("--seed-worker", type=int, default=None, help=argparse.SUPPRESS)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    suite_path = args.suite
    suite_for_clock = load_json(suite_path)
    install_eval_determinism(_parse_time(str(suite_for_clock["reference_time"])))
    if args.seed_worker is not None:
        suite = load_json(suite_path)
        validate_suite(suite)
        payload = asyncio.run(run_quality(suite))
        payload["seed"] = args.seed_worker
        json.dump(payload, sys.stdout)
        sys.stdout.write("\n")
        return 0

    seeds = [int(part) for part in args.seeds.split(",") if part.strip()] or None
    scale: list[int] | None
    if args.skip_scale:
        scale = None
    elif args.scale.strip():
        scale = [int(part) for part in args.scale.split(",") if part.strip()]
    else:
        scale = [1000]

    report = asyncio.run(run_suite(suite_path, seeds=seeds, scale=scale))
    _print_report(report)
    if args.json_out:
        args.json_out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if args.check:
        if not args.thresholds.exists():
            print(f"thresholds file missing: {args.thresholds}", file=sys.stderr)
            return 2
        failures = check_thresholds(
            report["quality_min"], report.get("latency"), load_json(args.thresholds)
        )
        if failures:
            print("REGRESSION", file=sys.stderr)
            for item in failures:
                print(f"  {item}", file=sys.stderr)
            return 1
        print("gates passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
