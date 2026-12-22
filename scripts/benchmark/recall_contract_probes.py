"""Recall-contract probe runner.

Measures recall quality, context tokens and latency for the DEFAULT and DEEP
recall modes on a small repo-style probe corpus. It deliberately does not
import the recall contract: it measures the pipeline as deployed, so the same
runner produces the pre-change baseline and the post-change artifact.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import statistics
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_REPO_ROOT / "src"))
sys.path.insert(0, str(_REPO_ROOT))

from neural_memory.core.brain import Brain, BrainConfig  # noqa: E402
from neural_memory.engine.encoder import MemoryEncoder  # noqa: E402
from neural_memory.engine.retrieval import ReflexPipeline  # noqa: E402
from neural_memory.engine.retrieval_types import DepthLevel  # noqa: E402
from neural_memory.storage.memory_store import InMemoryStorage  # noqa: E402

_VALID_KINDS = frozenset({"rare_identifier", "decision", "error", "instruction", "multi_hop"})
_VALID_MODES = frozenset({"default", "deep"})
_MODE_DEPTH: dict[str, DepthLevel | None] = {"default": None, "deep": DepthLevel.DEEP}
_TOP_K = 3


@dataclass(frozen=True)
class Probe:
    """One probe: memories to encode, a query, and the memories an answer needs."""

    id: str
    kind: str
    query: str
    memories: tuple[str, ...]
    gold_memory_indices: tuple[int, ...]
    modes: tuple[str, ...]


@dataclass(frozen=True)
class ProbeResult:
    """One probe x mode measurement row."""

    probe_id: str
    kind: str
    mode: str
    hit: bool
    recall_at_3: float
    tokens: int
    latency_ms: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "probe_id": self.probe_id,
            "kind": self.kind,
            "mode": self.mode,
            "hit": self.hit,
            "recall_at_3": round(self.recall_at_3, 4),
            "tokens": self.tokens,
            "latency_ms": round(self.latency_ms, 2),
        }


def load_probes(path: Path) -> list[Probe]:
    """Load and validate the probe corpus. Raises ValueError on any defect."""
    data = json.loads(path.read_text(encoding="utf-8"))
    raw = data.get("probes") if isinstance(data, dict) else None
    if not isinstance(raw, list) or not raw:
        raise ValueError(f"{path}: empty or missing probes array")

    probes: list[Probe] = []
    seen: set[str] = set()
    for position, item in enumerate(raw):
        if not isinstance(item, dict):
            raise ValueError(f"{path}: probe {position} is not an object")
        probe_id = item.get("id")
        if not isinstance(probe_id, str) or not probe_id:
            raise ValueError(f"{path}: probe {position} has no id")
        if probe_id in seen:
            raise ValueError(f"{path}: duplicate probe id {probe_id!r}")
        seen.add(probe_id)

        kind = item.get("kind")
        if kind not in _VALID_KINDS:
            raise ValueError(f"{path}: probe {probe_id} has unknown kind {kind!r}")

        query = item.get("query")
        if not isinstance(query, str) or not query.strip():
            raise ValueError(f"{path}: probe {probe_id} has no query")

        memories = item.get("memories")
        if (
            not isinstance(memories, list)
            or not memories
            or not all(isinstance(m, str) and m.strip() for m in memories)
        ):
            raise ValueError(f"{path}: probe {probe_id} needs non-empty memories")

        gold = item.get("gold_memory_indices")
        if (
            not isinstance(gold, list)
            or not gold
            or not all(isinstance(i, int) and not isinstance(i, bool) for i in gold)
            or any(i < 0 or i >= len(memories) for i in gold)
        ):
            raise ValueError(f"{path}: probe {probe_id} has invalid gold_memory_indices")

        modes = item.get("modes", ["default"])
        if not isinstance(modes, list) or not modes or not set(modes) <= _VALID_MODES:
            raise ValueError(f"{path}: probe {probe_id} has invalid modes {modes!r}")

        probes.append(
            Probe(
                id=probe_id,
                kind=kind,
                query=query,
                memories=tuple(memories),
                gold_memory_indices=tuple(gold),
                modes=tuple(dict.fromkeys(modes)),
            )
        )
    return probes


async def run_probe(
    probe: Probe,
    mode: str,
    config: BrainConfig | None = None,
) -> ProbeResult:
    """Encode one probe into a fresh in-memory brain and query it once."""
    storage = InMemoryStorage()
    config = config or BrainConfig(activation_threshold=0.1, max_spread_hops=4)
    brain = Brain.create(name=f"probe-{probe.id}", config=config)
    await storage.save_brain(brain)
    storage.set_brain(brain.id)

    encoder = MemoryEncoder(storage, brain.config)
    anchor_ids: list[str] = []
    for content in probe.memories:
        encoded = await encoder.encode(content)
        anchor_ids.append(encoded.fiber.anchor_neuron_id)

    gold_anchors = {anchor_ids[index] for index in probe.gold_memory_indices}
    pipeline = ReflexPipeline(storage, brain.config)
    started = time.perf_counter()
    result = await pipeline.query(probe.query, depth=_MODE_DEPTH[mode])
    latency_ms = (time.perf_counter() - started) * 1000

    # One memory may live in several fibers (session/temporal binding), so
    # identity is the anchor neuron, not the fiber id.
    matched_anchors: set[str] = set()
    for fiber_id in result.fibers_matched[:_TOP_K]:
        fiber = await storage.get_fiber(fiber_id)
        if fiber is not None:
            matched_anchors.add(fiber.anchor_neuron_id)
    hits = len(gold_anchors & matched_anchors)
    tokens = int(result.tokens_used) if result.tokens_used else _rough_tokens(result.context)
    return ProbeResult(
        probe_id=probe.id,
        kind=probe.kind,
        mode=mode,
        hit=hits > 0,
        recall_at_3=hits / min(len(gold_anchors), _TOP_K),
        tokens=tokens,
        latency_ms=latency_ms,
    )


def _rough_tokens(text: str) -> int:
    """Compare runs consistently without importing the contract estimator."""
    return len(text.split())


def naive_recall_at_3(probe: Probe) -> float:
    """Keyword-overlap baseline: rank raw memories by shared query terms."""
    query_terms = {word.lower() for word in probe.query.split() if len(word) > 2}
    ranked = sorted(
        range(len(probe.memories)),
        key=lambda index: (
            -len(query_terms & {word.lower() for word in probe.memories[index].split()}),
            index,
        ),
    )[:_TOP_K]
    hits = len(set(ranked) & set(probe.gold_memory_indices))
    return hits / min(len(probe.gold_memory_indices), _TOP_K)


def aggregate_naive(probes: list[Probe]) -> dict[str, dict[str, float]]:
    """Per-kind naive baseline, so NM numbers have a same-corpus reference."""
    grouped: dict[str, list[float]] = {}
    for probe in probes:
        grouped.setdefault(probe.kind, []).append(naive_recall_at_3(probe))
    return {
        kind: {"count": len(scores), "recall_at_3": sum(scores) / len(scores)}
        for kind, scores in sorted(grouped.items())
    }


def p95(values: list[float]) -> float:
    """Nearest-rank 95th percentile (0.0 for an empty list)."""
    if not values:
        return 0.0
    ordered = sorted(values)
    index = max(0, math.ceil(0.95 * len(ordered)) - 1)
    return float(ordered[min(index, len(ordered) - 1)])


def aggregate_mode_metrics(results: list[ProbeResult]) -> dict[str, dict[str, float]]:
    """Group rows by mode and summarize hit rate, tokens and latency."""
    grouped: dict[str, list[ProbeResult]] = {}
    for row in results:
        grouped.setdefault(row.mode, []).append(row)

    metrics: dict[str, dict[str, float]] = {}
    for mode, rows in grouped.items():
        tokens = [r.tokens for r in rows]
        latency = [r.latency_ms for r in rows]
        metrics[mode] = {
            "count": len(rows),
            "hit_rate": sum(1 for r in rows if r.hit) / len(rows),
            "recall_at_3": sum(r.recall_at_3 for r in rows) / len(rows),
            "total_tokens": float(sum(tokens)),
            "median_tokens": float(statistics.median(tokens)),
            "p95_latency_ms": p95(latency),
        }
    return metrics


def compare_to_baseline(
    current: dict[str, dict[str, float]],
    baseline: dict[str, dict[str, float]],
) -> dict[str, dict[str, float]]:
    """Per-mode deltas against a previously saved artifact."""
    comparison: dict[str, dict[str, float]] = {}
    for mode, now in current.items():
        before = baseline.get(mode)
        if not before:
            continue
        comparison[mode] = {
            "token_ratio": (now["total_tokens"] / before["total_tokens"])
            if before["total_tokens"]
            else 0.0,
            "hit_rate_delta": now["hit_rate"] - before["hit_rate"],
            "p95_latency_delta_ms": now["p95_latency_ms"] - before["p95_latency_ms"],
        }
    return comparison


def summarize_by_probe(results: list[ProbeResult]) -> list[dict[str, Any]]:
    """Average repeated runs of one probe x mode.

    Single runs are noisy (spreading activation depends on set iteration
    order), so quality gates use this summary with ``--repeat >= 3``.
    """
    grouped: dict[tuple[str, str], list[ProbeResult]] = {}
    for row in results:
        grouped.setdefault((row.probe_id, row.mode), []).append(row)

    summary: list[dict[str, Any]] = []
    for (probe_id, mode), rows in sorted(grouped.items()):
        tokens = [r.tokens for r in rows]
        latency = [r.latency_ms for r in rows]
        summary.append(
            {
                "probe_id": probe_id,
                "kind": rows[0].kind,
                "mode": mode,
                "runs": len(rows),
                "hit_rate": sum(1 for r in rows if r.hit) / len(rows),
                "mean_recall_at_3": sum(r.recall_at_3 for r in rows) / len(rows),
                "median_tokens": float(statistics.median(tokens)),
                "p95_latency_ms": p95(latency),
            }
        )
    return summary


def _select_probes(probes: list[Probe], limit: int | None) -> list[Probe]:
    return probes[:limit] if limit is not None else probes


def _render_markdown(
    results: list[ProbeResult],
    metrics: dict[str, dict[str, float]],
    comparison: dict[str, dict[str, float]],
    probe_summary: list[dict[str, Any]] | None = None,
    naive_metrics: dict[str, dict[str, float]] | None = None,
) -> str:
    lines = ["# Recall Contract Probes", "", "## By mode", ""]
    lines.append("| Mode | Count | Hit rate | Recall@3 | Total tokens | Median tokens | p95 ms |")
    lines.append("|------|-------|----------|----------|--------------|---------------|--------|")
    for mode, m in sorted(metrics.items()):
        lines.append(
            f"| {mode} | {int(m['count'])} | {m['hit_rate']:.3f} | {m['recall_at_3']:.3f} | "
            f"{int(m['total_tokens'])} | {m['median_tokens']:.1f} | {m['p95_latency_ms']:.2f} |"
        )
    if naive_metrics:
        lines += ["", "## Naive keyword baseline", ""]
        lines.append("| Kind | Count | Recall@3 |")
        lines.append("|------|-------|----------|")
        for kind, m in naive_metrics.items():
            lines.append(f"| {kind} | {int(m['count'])} | {m['recall_at_3']:.3f} |")
    if comparison:
        lines += ["", "## Vs baseline", ""]
        lines.append("| Mode | Token ratio | Hit rate delta | p95 delta ms |")
        lines.append("|------|-------------|----------------|--------------|")
        for mode, c in sorted(comparison.items()):
            lines.append(
                f"| {mode} | {c['token_ratio']:.3f} | {c['hit_rate_delta']:+.3f} | "
                f"{c['p95_latency_delta_ms']:+.2f} |"
            )
    if probe_summary and any(row["runs"] > 1 for row in probe_summary):
        lines += ["", "## Per probe (aggregated over repeats)", ""]
        lines.append(
            "| Probe | Kind | Mode | Runs | Hit rate | Mean R@3 | Median tokens | p95 ms |"
        )
        lines.append(
            "|-------|------|------|------|----------|----------|---------------|--------|"
        )
        for row in probe_summary:
            lines.append(
                f"| {row['probe_id']} | {row['kind']} | {row['mode']} | {row['runs']} | "
                f"{row['hit_rate']:.2f} | {row['mean_recall_at_3']:.2f} | "
                f"{row['median_tokens']:.0f} | {row['p95_latency_ms']:.1f} |"
            )
    lines += ["", "## Per probe", ""]
    lines.append("| Probe | Kind | Mode | Hit | R@3 | Tokens | ms |")
    lines.append("|-------|------|------|-----|-----|--------|----|")
    for r in results:
        lines.append(
            f"| {r.probe_id} | {r.kind} | {r.mode} | {'Y' if r.hit else 'N'} | "
            f"{r.recall_at_3:.2f} | {r.tokens} | {r.latency_ms:.1f} |"
        )
    return "\n".join(lines) + "\n"


async def _main(args: argparse.Namespace) -> int:
    probes = _select_probes(load_probes(args.probes), args.limit)
    repeat = max(1, int(args.repeat))
    results: list[ProbeResult] = []
    for probe in probes:
        for mode in probe.modes:
            for _ in range(repeat):
                results.append(await run_probe(probe, mode))

    metrics = aggregate_mode_metrics(results)
    probe_summary = summarize_by_probe(results)
    naive_metrics = aggregate_naive(probes)
    comparison: dict[str, dict[str, float]] = {}
    if args.baseline is not None:
        baseline = json.loads(args.baseline.read_text(encoding="utf-8"))
        comparison = compare_to_baseline(metrics, baseline.get("metrics", {}))

    args.output_dir.mkdir(parents=True, exist_ok=True)
    artifact = {
        "version": 1,
        "probes": str(args.probes),
        "probe_count": len(probes),
        "repeat": repeat,
        "metrics": metrics,
        "naive_by_kind": naive_metrics,
        "probe_summary": probe_summary,
        "comparison": comparison,
        "results": [r.to_dict() for r in results],
    }
    (args.output_dir / "recall_contract_probes.json").write_text(
        json.dumps(artifact, indent=2), encoding="utf-8"
    )
    (args.output_dir / "recall_contract_probes.md").write_text(
        _render_markdown(results, metrics, comparison, probe_summary, naive_metrics),
        encoding="utf-8",
    )
    print(f"Wrote {args.output_dir / 'recall_contract_probes.md'}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Run the recall-contract probe corpus.")
    parser.add_argument("--probes", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, default=None)
    return asyncio.run(_main(parser.parse_args()))


if __name__ == "__main__":
    raise SystemExit(main())
