---
description: "Offline recall benchmark for Neural Memory: measured MRR, hit rate, coverage, abstention, duplicate F1, and latency."
---

# Benchmarks

Measured with `python scripts/recall_eval.py --check --scale 1000` and a
separate 10,000-memory scale pass. Every number below comes from those runs. The suite is offline: a fresh in-memory brain, the real encoder,
and `ReflexPipeline`. No API keys.

Fixture: `benchmarks/recall_eval.json` (`schema_version` 1.0).
Quality numbers are the **minimum** across `PYTHONHASHSEED` 0, 1, and 2.
The eval also pins neuron ids and freezes the clock at the fixture reference
time. Without that pin, coverage@5 moved between runs because recall walks
sets of neuron ids and breaks activation ties by visit order.

`main` has no remember-time `supersedes` argument, so superseded-fact hygiene
measures default recall after a fact is rewritten. The 40-case validity set is
included unchanged (34 updates, 6 controls).

## Corpus

| Category | Cases | What it scores |
|---|---:|---|
| Single-hop fact lookup | 12 | Rank of the stored fact |
| Multi-hop | 8 | Both linked memories in the top 5; the query does not contain hop-2 tokens |
| Superseded-fact hygiene | 40 | Current wording leads after an update |
| Contradiction discovery | 8 | Ingest writes a conflict or a `CONTRADICTS` synapse |
| Abstention | 8 | Out-of-scope query has confidence below 0.2 or returns no fibers |
| Duplicate detection | 16 | 8 near-duplicates and 8 distinct writes, SimHash ingest path |

## Quality

| Metric | Minimum across seeds |
|---|---:|
| MRR (single-hop) | 0.9583 |
| hit@1 | 0.9167 |
| hit@5 | 1.0000 |
| coverage@5 (multi-hop) | 0.3750 |
| Deprecation win rate | 0.0294 |
| Stale wording gone | 0.0000 |
| Contradiction discovery | 0.3750 |
| Abstention accuracy | 1.0000 |
| Duplicate F1 | 1.0000 |

Deprecation win rate is 1 of 34 updates. Stale wording is gone on 0 of 34.
That is the known gap a remember-time `supersedes` path would fix: default
recall keeps the old sentence after a fact is rewritten.

Multi-hop coverage@5 is 3 of 8. Duplicate detection is 8 true positives,
0 false positives, 8 true negatives, 0 false negatives.

## Known product issue

Recall ranking is not stable across random neuron ids. `ActivationState`
orders the spread queue by activation level only. When two activations have
the same level, the tie falls through to visit order, and that order follows
the random UUID. Several recall paths also turn `fiber.neuron_ids` into a
list, so set iteration order changes with the id. The same query can return
a different top 5 from one process to the next.

This PR does not change that ranking. The eval pins ids and the clock so the
benchmark stays repeatable. A stable tie-break belongs in the next PR,
together with remember-time `supersedes`.

## Latency

Scale brains use the real encoder with conflict detection skipped, because
that check grows with brain size and is already scored in the quality suite.
Recall itself is the unmodified pipeline. One warmup query is discarded so
p95 does not include lazy index setup.

| Memories | Encode | Recall p50 | Recall p95 |
|---:|---:|---:|---:|
| 1,000 | 18.0 s | 21.6 ms | 32.2 ms |
| 10,000 | 1478.3 s | 405.7 ms | 471.7 ms |

Pull-request CI measures the 1,000-memory latency. The 10,000-memory run is
the weekly and manual `Recall Eval Scale` workflow.

## Reproduce

```bash
make eval
# same gate:
python scripts/recall_eval.py --check --scale 1000
nmem eval --check

# 10k scale, also workflow_dispatch / weekly:
make eval-scale
python scripts/recall_eval.py --check --scale 10000
```

CI job `Recall Eval` fails when a quality metric falls below
`benchmarks/recall_eval_thresholds.json`, or when 1,000-memory recall p95
exceeds the latency ceiling in that file.

## Gates

| Metric | Floor |
|---|---:|
| MRR | 0.93 |
| hit@1 | 0.88 |
| hit@5 | 0.95 |
| coverage@5 | 0.25 |
| Deprecation win rate | 0.02 |
| Contradiction discovery | 0.25 |
| Abstention accuracy | 0.875 |
| Duplicate F1 | 0.90 |
| Recall p95 at 1,000 | 150 ms ceiling |
| Recall p95 at 10,000 | 2000 ms ceiling |
