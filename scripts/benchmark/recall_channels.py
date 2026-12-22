"""Ablate BM25 and IDF recall channels on the recall-contract probes.

No default changes: each configuration is an in-memory ``BrainConfig``
override applied to a fresh in-memory brain. The report recommends a channel
only when rare-identifier recall improves enough and p95 stays acceptable.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_REPO_ROOT / "src"))
sys.path.insert(0, str(_REPO_ROOT))

from neural_memory.core.brain import BrainConfig  # noqa: E402
from scripts.benchmark.recall_contract_probes import (  # noqa: E402
    Probe,
    ProbeResult,
    aggregate_mode_metrics,
    load_probes,
    p95,
    run_probe,
)

THRESHOLD_RARE_GAIN = 0.05
THRESHOLD_P95_REGRESSION = 0.10

_BASE_CONFIG = BrainConfig(activation_threshold=0.1, max_spread_hops=4)


def channel_configs(base: BrainConfig | None = None) -> dict[str, BrainConfig]:
    """The four ablation arms. Never mutates ``base``."""
    base = base or _BASE_CONFIG
    return {
        "baseline": base,
        "idf": base.with_updates(idf_anchor_enabled=True),
        "bm25": base.with_updates(bm25_enabled=True, bm25_limit=30),
        "both": base.with_updates(idf_anchor_enabled=True, bm25_enabled=True, bm25_limit=30),
    }


def recommend_channel_config(reports: dict[str, dict[str, float]]) -> str:
    """Pick the best arm that clears both thresholds, else ``baseline``."""
    baseline = reports.get("baseline")
    if not baseline:
        return "baseline"

    base_p95 = baseline["p95_latency_ms"]
    candidates = sorted(
        ((name, report) for name, report in reports.items() if name != "baseline"),
        key=lambda pair: pair[1]["rare_recall_at_3"],
        reverse=True,
    )
    for name, report in candidates:
        gain = report["rare_recall_at_3"] - baseline["rare_recall_at_3"]
        p95_ratio = (report["p95_latency_ms"] / base_p95) if base_p95 else 1.0
        if gain >= THRESHOLD_RARE_GAIN and p95_ratio <= 1 + THRESHOLD_P95_REGRESSION:
            return name
    return "baseline"


async def run_channel_matrix(
    probes: list[Probe],
    *,
    repeat: int,
) -> dict[str, dict[str, Any]]:
    """Run every probe x mode x repeat under each channel configuration."""
    reports: dict[str, dict[str, Any]] = {}
    for name, config in channel_configs().items():
        rows: list[ProbeResult] = []
        for probe in probes:
            for mode in probe.modes:
                for _ in range(max(1, repeat)):
                    rows.append(await run_probe(probe, mode, config))

        rare = [row for row in rows if row.kind == "rare_identifier"]
        reports[name] = {
            "channel": name,
            "idf_anchor_enabled": config.idf_anchor_enabled,
            "bm25_enabled": config.bm25_enabled,
            "rows": len(rows),
            "rare_recall_at_3": (sum(row.recall_at_3 for row in rare) / len(rare)) if rare else 0.0,
            "p95_latency_ms": p95([row.latency_ms for row in rows]),
            "total_tokens": sum(row.tokens for row in rows),
            "metrics_by_mode": aggregate_mode_metrics(rows),
        }
    return reports


def _render_markdown(reports: dict[str, dict[str, Any]], recommendation: str) -> str:
    lines = ["# BM25/IDF Channel Ablation", ""]
    lines.append(f"Recommendation: **{recommendation}**")
    lines.append("")
    lines.append(
        f"Adopt rule: rare recall +>= {THRESHOLD_RARE_GAIN:.0%} and "
        f"p95 <= +{THRESHOLD_P95_REGRESSION:.0%}."
    )
    lines.append("")
    lines.append("| Channel | IDF | BM25 | Rare R@3 | p95 ms | Tokens |")
    lines.append("|---------|-----|------|----------|--------|--------|")
    for name in ("baseline", "idf", "bm25", "both"):
        report = reports[name]
        lines.append(
            f"| {name} | {report['idf_anchor_enabled']} | {report['bm25_enabled']} | "
            f"{report['rare_recall_at_3']:.3f} | {report['p95_latency_ms']:.2f} | "
            f"{report['total_tokens']} |"
        )
    lines.append("")
    lines.append("No default is changed by this report.")
    return "\n".join(lines) + "\n"


async def _main(args: argparse.Namespace) -> int:
    probes = load_probes(args.probes)
    if args.limit is not None:
        probes = probes[: args.limit]
    reports = await run_channel_matrix(probes, repeat=args.repeat)
    recommendation = recommend_channel_config(reports)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    artifact = {
        "version": 1,
        "probes": str(args.probes),
        "repeat": max(1, args.repeat),
        "recommendation": recommendation,
        "reports": reports,
    }
    (args.output_dir / "recall_channels.json").write_text(
        json.dumps(artifact, indent=2), encoding="utf-8"
    )
    (args.output_dir / "recall_channels.md").write_text(
        _render_markdown(reports, recommendation), encoding="utf-8"
    )
    print(f"Wrote {args.output_dir / 'recall_channels.md'}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Ablate BM25/IDF recall channels.")
    parser.add_argument("--probes", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--output-dir", type=Path, required=True)
    return asyncio.run(_main(parser.parse_args()))


if __name__ == "__main__":
    raise SystemExit(main())
