"""GC probe: classification quality and loss on a labelled fixture.

Builds a small brain with one fibre per garbage class (plus healthy canonicals
and a protected tombstone), runs ``run_gc`` in report and apply mode, and
reports per-class precision/recall, protected loss (must be 0) and collateral
loss. Deterministic: fixed contents and timestamps.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from datetime import timedelta
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_REPO_ROOT / "src"))
sys.path.insert(0, str(_REPO_ROOT))

from neural_memory.core.brain import Brain  # noqa: E402
from neural_memory.core.fiber import Fiber  # noqa: E402
from neural_memory.core.memory_types import MemoryType, Priority, TypedMemory  # noqa: E402
from neural_memory.core.neuron import Neuron, NeuronType  # noqa: E402
from neural_memory.engine.gc import SEMANTIC_CLASSES, STRUCTURAL_CLASSES, run_gc  # noqa: E402
from neural_memory.storage.memory_store import InMemoryStorage  # noqa: E402
from neural_memory.utils.timeutils import utcnow  # noqa: E402


def _neuron(neuron_id: str, content: str, metadata: dict[str, Any] | None = None) -> Neuron:
    return Neuron(
        id=neuron_id,
        type=NeuronType.CONCEPT,
        content=content,
        metadata=metadata or {},
    )


def _fiber(
    fiber_id: str,
    neuron_id: str,
    *,
    age_days: float = 0.0,
    metadata: dict[str, Any] | None = None,
    pinned: bool = False,
) -> Fiber:
    return Fiber(
        id=fiber_id,
        neuron_ids={neuron_id},
        synapse_ids=set(),
        anchor_neuron_id=neuron_id,
        created_at=utcnow() - timedelta(days=age_days),
        metadata=metadata or {},
        pinned=pinned,
    )


async def build_fixture() -> tuple[InMemoryStorage, dict[str, str | None], set[str]]:
    """Return (storage, expected class per fiber (None = healthy), protected ids)."""
    storage = InMemoryStorage()
    brain = Brain.create(name="gc-probe")
    await storage.save_brain(brain)
    storage.set_brain(brain.id)

    now = utcnow()
    cases: list[tuple[Fiber, Neuron]] = [
        (_fiber("f-tomb", "n-tomb", metadata={"_tombstone": True}), _neuron("n-tomb", "tombstone")),
        (
            _fiber("f-super", "n-super", metadata={"_superseded": True}),
            _neuron("n-super", "superseded"),
        ),
        (_fiber("f-expired", "n-expired"), _neuron("n-expired", "expired memory")),
        (
            _fiber("f-dup-base", "n-dup-base", age_days=2),
            _neuron(
                "n-dup-base",
                "The deployment failed because the migration was not applied to the production database",
            ),
        ),
        (
            _fiber("f-dup-variant", "n-dup-variant", age_days=1),
            _neuron(
                "n-dup-variant",
                "The deployment failed because the migration was not applied to the production database server",
            ),
        ),
        (
            _fiber("f-para-base", "n-para-base", age_days=2),
            _neuron(
                "n-para-base",
                "Tomato plants need full sun in summer and deep watering twice a week",
            ),
        ),
        (
            _fiber("f-para-variant", "n-para-variant", age_days=1),
            _neuron(
                "n-para-variant",
                "Tomatoes require full sun during summer plus deep weekly watering",
            ),
        ),
        (
            _fiber("f-unused", "n-unused", age_days=200, metadata={"type": "todo"}),
            _neuron("n-unused", "An old scratch note that nothing ever referenced"),
        ),
        (
            _fiber("f-protected", "n-protected", metadata={"_tombstone": True}, pinned=True),
            _neuron("n-protected", "Pinned tombstone that must never be archived"),
        ),
    ]
    for fiber, neuron in cases:
        await storage.add_neuron(neuron)
        await storage.add_fiber(fiber)

    await storage.add_typed_memory(
        TypedMemory(
            fiber_id="f-expired",
            memory_type=MemoryType.FACT,
            priority=Priority.NORMAL,
            expires_at=now - timedelta(days=1),
        )
    )

    labels: dict[str, str | None] = {
        "f-tomb": "tombstoned",
        "f-super": "superseded",
        "f-expired": "expired",
        "f-dup-base": None,
        "f-dup-variant": "duplicate",
        "f-para-base": None,
        "f-para-variant": "paraphrase",
        "f-unused": "never_used",
        "f-protected": "tombstoned",
    }
    return storage, labels, {"f-protected"}


async def measure(
    storage: InMemoryStorage,
    labels: dict[str, str | None],
    protected: set[str],
    *,
    apply: bool = True,
) -> dict[str, Any]:
    report = await run_gc(storage, apply=False)
    predicted = {item.fiber_id: item.garbage_class.value for item in report.items}

    classes = sorted({label for label in labels.values() if label})
    per_class: dict[str, dict[str, int]] = {}
    for klass in classes:
        expected = {fid for fid, label in labels.items() if label == klass}
        got = {fid for fid, label in predicted.items() if label == klass}
        per_class[klass] = {
            "expected": len(expected),
            "predicted": len(got),
            "tp": len(expected & got),
            "fp": len(got - expected),
            "fn": len(expected - got),
        }

    true_positive = sum(1 for fid, klass in predicted.items() if labels.get(fid) == klass)
    expected_total = sum(1 for label in labels.values() if label)
    precision = true_positive / len(predicted) if predicted else 1.0
    recall = true_positive / expected_total if expected_total else 1.0

    applied_report = await run_gc(storage, apply=apply, cap=100)
    archived = set(applied_report.applied_ids)
    structural_expected = {
        fid for fid, label in labels.items() if label in {c.value for c in STRUCTURAL_CLASSES}
    }
    semantic_expected = {
        fid for fid, label in labels.items() if label in {c.value for c in SEMANTIC_CLASSES}
    }
    protected_loss = len(archived & protected)
    collateral_loss = len(archived - structural_expected)
    semantic_loss = len(archived & semantic_expected)

    fixture_valid = (
        predicted.get("f-dup-variant") == "duplicate"
        and predicted.get("f-para-variant") == "paraphrase"
    )
    return {
        "scanned": report.scanned,
        "predicted": len(predicted),
        "expected_garbage": expected_total,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "per_class": per_class,
        "applied": len(archived),
        "protected_loss": protected_loss,
        "collateral_loss": collateral_loss,
        "semantic_loss": semantic_loss,
        "fixture_valid": fixture_valid,
    }


def _render_markdown(metrics: dict[str, Any]) -> str:
    lines = ["# GC Probes", "", "| Metric | Value |", "|--------|-------|"]
    for key in (
        "scanned",
        "predicted",
        "expected_garbage",
        "precision",
        "recall",
        "applied",
        "protected_loss",
        "collateral_loss",
        "semantic_loss",
        "fixture_valid",
    ):
        lines.append(f"| {key} | {metrics[key]} |")
    lines += [
        "",
        "## Per class",
        "",
        "| Class | Expected | Predicted | TP | FP | FN | Precision | Recall |",
        "|-------|----------|-----------|----|----|----|-----------|--------|",
    ]
    for klass, row in metrics["per_class"].items():
        predicted = row["tp"] + row["fp"]
        expected = row["tp"] + row["fn"]
        precision = row["tp"] / predicted if predicted else 0.0
        recall = row["tp"] / expected if expected else 0.0
        lines.append(
            f"| {klass} | {row['expected']} | {row['predicted']} | "
            f"{row['tp']} | {row['fp']} | {row['fn']} | {precision:.3f} | {recall:.3f} |"
        )
    return "\n".join(lines) + "\n"


async def _main(output_dir: Path) -> int:
    storage, labels, protected = await build_fixture()
    metrics = await measure(storage, labels, protected)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "gc_probes.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    (output_dir / "gc_probes.md").write_text(_render_markdown(metrics), encoding="utf-8")
    print(f"Wrote {output_dir / 'gc_probes.md'}")
    failed = metrics["protected_loss"] > 0 or not metrics["fixture_valid"]
    return 1 if failed else 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Run the labelled GC probe fixture.")
    parser.add_argument("--output-dir", type=Path, required=True)
    return asyncio.run(_main(parser.parse_args().output_dir))


if __name__ == "__main__":
    raise SystemExit(main())
