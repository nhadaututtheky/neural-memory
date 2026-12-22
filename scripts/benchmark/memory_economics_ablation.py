"""Memory-economics ablation: measure each opt-in switch on and off.

Every row is a measured delta on a deterministic fixture built by the probe
scripts. No external target numbers are copied in: a switch is only justified
when the measured delta is positive, and the report shows the delta either way.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_REPO_ROOT / "src"))
sys.path.insert(0, str(_REPO_ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import gc_probes  # noqa: E402

from neural_memory.core.brain import Brain  # noqa: E402
from neural_memory.core.fiber import Fiber  # noqa: E402
from neural_memory.core.memory_types import MemoryType, Priority, TypedMemory  # noqa: E402
from neural_memory.core.neuron import Neuron, NeuronType  # noqa: E402
from neural_memory.engine.consolidation import (  # noqa: E402
    ConsolidationConfig,
    ConsolidationEngine,
    ConsolidationStrategy,
)
from neural_memory.storage.memory_store import InMemoryStorage  # noqa: E402

_FIXTURE_FIBERS = 4


def _delta(off: dict[str, float], on: dict[str, float]) -> dict[str, dict[str, float]]:
    return {
        key: {"off": off[key], "on": on[key], "delta": on[key] - off[key]}
        for key in sorted(set(off) & set(on))
    }


async def _gc_arm(apply: bool) -> dict[str, float]:
    storage, labels, protected = await gc_probes.build_fixture()
    metrics = await gc_probes.measure(storage, labels, protected, apply=apply)
    return {
        "predicted": float(metrics["predicted"]),
        "precision": float(metrics["precision"]),
        "recall": float(metrics["recall"]),
        "applied": float(metrics["applied"]),
        "protected_loss": float(metrics["protected_loss"]),
        "collateral_loss": float(metrics["collateral_loss"]),
    }


async def _budget_storage() -> InMemoryStorage:
    storage = InMemoryStorage()
    brain = Brain.create(name="ablation-budget")
    await storage.save_brain(brain)
    storage.set_brain(brain.id)
    for index in range(_FIXTURE_FIBERS):
        neuron = Neuron(
            id=f"n-{index}",
            type=NeuronType.CONCEPT,
            content=f"deployment note {index} with enough words to cost real tokens",
        )
        await storage.add_neuron(neuron)
        fiber = Fiber(
            id=f"f-{index}",
            neuron_ids={neuron.id},
            synapse_ids=set(),
            anchor_neuron_id=neuron.id,
        )
        await storage.add_fiber(fiber)
    # One HOT boundary that must never be evicted.
    await storage.add_typed_memory(
        TypedMemory(
            fiber_id="f-0",
            memory_type=MemoryType.BOUNDARY,
            priority=Priority.NORMAL,
            tier="hot",
        )
    )
    return storage


async def _budget_arm(apply: bool) -> dict[str, float]:
    storage = await _budget_storage()
    config = ConsolidationConfig(
        budget_auto_apply=apply,
        budget_apply_cap=50,
        budget_max_tokens=1,
    )
    report = await ConsolidationEngine(storage, config).run(
        strategies=[ConsolidationStrategy.BUDGET]
    )
    planned = float(report.extra["budget"]["evict"])
    applied = 0
    protected_archived = 0
    for index in range(_FIXTURE_FIBERS):
        stored = await storage.get_fiber(f"f-{index}")
        if stored is None or not stored.metadata.get("_gc_archived"):
            continue
        if index == 0:
            protected_archived += 1
        else:
            applied += 1
    return {
        "planned": planned,
        "applied": float(applied),
        "protected_archived": float(protected_archived),
    }


async def _distill_storage() -> InMemoryStorage:
    storage = InMemoryStorage()
    brain = Brain.create(name="ablation-distill")
    await storage.save_brain(brain)
    storage.set_brain(brain.id)
    specs = [(f"auth-{i}", {"auth"}, MemoryType.ERROR) for i in range(4)]
    specs += [(f"misc-{i}", {"misc"}, MemoryType.FACT) for i in range(6)]
    for fiber_id, tags, memory_type in specs:
        neuron = Neuron(
            id=f"n-{fiber_id}",
            type=NeuronType.CONCEPT,
            content=f"evidence for {fiber_id} because the token expired",
        )
        await storage.add_neuron(neuron)
        fiber = Fiber(
            id=fiber_id,
            neuron_ids={neuron.id},
            synapse_ids=set(),
            anchor_neuron_id=neuron.id,
            agent_tags=tags,
        )
        await storage.add_fiber(fiber)
        await storage.add_typed_memory(
            TypedMemory(fiber_id=fiber_id, memory_type=memory_type, priority=Priority.NORMAL)
        )
    return storage


async def _distill_arm(enabled: bool) -> dict[str, float]:
    storage = await _distill_storage()
    config = ConsolidationConfig(
        distill_enabled=enabled,
        distill_min_support=2,
        distill_min_gain=0.05,
    )
    report = await ConsolidationEngine(storage, config).run(
        strategies=[ConsolidationStrategy.DISTILL]
    )
    summary = report.extra["distill"]
    return {key: float(summary[key]) for key in ("candidates", "rules_created")}


async def run_ablation() -> dict[str, dict[str, dict[str, float]]]:
    """Run every opt-in switch in both arms and return per-switch deltas.

    A failing switch is recorded as an ``error`` row and never hides the other
    rows.
    """
    arms = {
        "gc_apply": (_gc_arm, False, _gc_arm, True),
        "budget_apply": (_budget_arm, False, _budget_arm, True),
        "distill": (_distill_arm, False, _distill_arm, True),
    }
    ablation: dict[str, dict[str, dict[str, float]]] = {}
    for switch, (off_fn, off_arg, on_fn, on_arg) in arms.items():
        try:
            off = await off_fn(off_arg)
            on = await on_fn(on_arg)
        except Exception as exc:  # noqa: BLE001 - keep the other rows
            print(f"[{switch}] failed: {exc}", file=sys.stderr)
            ablation[switch] = {"error": {"off": 0.0, "on": 0.0, "delta": 0.0}}
            continue
        ablation[switch] = _delta(off, on)
    return ablation


def _render_markdown(ablation: dict[str, dict[str, dict[str, float]]]) -> str:
    lines = ["# Memory Economics Ablation", ""]
    lines.append("| Switch | Metric | Off | On | Delta |")
    lines.append("|--------|--------|-----|----|-------|")
    for switch, metrics in ablation.items():
        for metric, row in metrics.items():
            lines.append(
                f"| {switch} | {metric} | {row['off']:.3f} | "
                f"{row['on']:.3f} | {row['delta']:+.3f} |"
            )
    lines += [
        "",
        "No external target numbers: each switch is judged by its measured delta.",
        "GC and budget rows must keep protected/collateral loss at 0 in both arms.",
    ]
    return "\n".join(lines) + "\n"


async def _main(output_dir: Path) -> int:
    ablation = await run_ablation()
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "memory_economics_ablation.json").write_text(
        json.dumps(ablation, indent=2), encoding="utf-8"
    )
    (output_dir / "memory_economics_ablation.md").write_text(
        _render_markdown(ablation), encoding="utf-8"
    )
    print(f"Wrote {output_dir / 'memory_economics_ablation.md'}")
    gc_row = ablation["gc_apply"]
    budget_row = ablation["budget_apply"]
    failed = (
        gc_row["protected_loss"]["on"] > 0
        or gc_row["collateral_loss"]["on"] > 0
        or budget_row["protected_archived"]["on"] > 0
    )
    return 1 if failed else 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Run the memory-economics ablation.")
    parser.add_argument("--output-dir", type=Path, required=True)
    return asyncio.run(_main(parser.parse_args().output_dir))


if __name__ == "__main__":
    raise SystemExit(main())
