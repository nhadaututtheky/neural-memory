---
description: "Offline recall benchmark for Neural Memory: measured MRR, hit rate, coverage, abstention, duplicate F1, and latency."
---

# Benchmarks

Measured with `python scripts/recall_eval.py --check --scale 1000` and a
separate 10,000-memory scale pass. Every number below comes from those runs. The suite is offline: a fresh in-memory brain, the real encoder,
and `ReflexPipeline`. No API keys.

Fixture: `benchmarks/recall_eval.json` (`schema_version` 1.0).
Quality numbers are the **minimum** across `PYTHONHASHSEED` 0, 1, and 2.
The eval freezes the clock at the fixture reference time. Fixture memories
are dated July 2026, and a live clock would change recency scores. Neuron
ids stay random. Recall now breaks activation ties by created time, content,
and id, so the same fixture keeps the same ranks without pinning ids.

Superseded-fact hygiene stores each update with `supersedes` pointing at the
previous memory. A second arm rewrites the same facts without `supersedes`.
The 40-case validity set is unchanged (34 updates, 6 controls).

## Corpus

| Category | Cases | What it scores |
|---|---:|---|
| Single-hop fact lookup | 12 | Rank of the stored fact |
| Multi-hop | 8 | Both linked memories in the top 5; the query does not contain hop-2 tokens |
| Superseded-fact hygiene | 40 | Current wording leads after an update |
| Contradiction discovery | 8 | Ingest writes a conflict or a `CONTRADICTS` synapse |
| Abstention | 8 | Out-of-scope query has confidence below 0.2 or returns no fibers |
| Duplicate detection | 16 | 8 near-duplicates and 8 distinct writes, SimHash ingest path |
| Memory residue | 30 | 24 derived memories after a bad source is kept or removed, plus 6 good-source controls |

## Quality

| Metric | Minimum across seeds |
|---|---:|
| MRR (single-hop) | 0.9583 |
| hit@1 | 0.9167 |
| hit@5 | 1.0000 |
| coverage@5 (multi-hop) | 0.7500 |
| Deprecation win rate | 1.0000 |
| Stale wording gone | 1.0000 |
| Deprecation win rate, no supersedes | 0.6176 |
| Stale wording gone, no supersedes | 0.2059 |
| Contradiction discovery | 0.3750 |
| Abstention accuracy | 1.0000 |
| Duplicate F1 | 1.0000 |
| Residue keep rate | 1.0000 |
| Residue removed rate | 0.0000 |
| Residue keep minus removed | 1.0000 |
| Residue false-flag rate | 0.0000 |
| Residue control recall | 1.0000 |

With `supersedes`, deprecation win rate and stale wording gone are both
34 of 34. A correction that itself names the old target, such as
"no longer ... heroku", counts as current wording. The previous sentence
still counts as stale when it remains in the answer. Without `supersedes`,
the same updates score 0.6176 and 0.2059. Before the stable tie-break, the
no-supersedes arm was 0.0294 and 0.0000, and coverage@5 was 0.3750.

Multi-hop coverage@5 is 6 of 8. Duplicate detection is 8 true positives,
0 false positives, 8 true negatives, 0 false negatives.

Before lineage, residue keep rate was 24 of 24 and the removed arm still
returned the derived memory on 19 of 24. After lineage and the review
cascade, the removed arm returns 0 of 24. Good-source controls stay at
6 of 6 recalled and 0 flagged. Average lineage fan-out on these remembers
is 0.9 links, and no remember writes more than 1.

## Latency

Scale brains use the real encoder with conflict detection skipped, because
that check grows with brain size and is already scored in the quality suite.
Recall itself is the unmodified pipeline. One warmup query is discarded so
p95 does not include lazy index setup.

| Memories | Encode | Recall p50 | Recall p95 |
|---:|---:|---:|---:|
| 1,000 | 5.2 s | 9.1 ms | 9.5 ms |
| 10,000 | 1478.3 s | 405.7 ms | 471.7 ms |

The 1,000-memory row is from this change. The 10,000-memory row is the
previous scale run and was not repeated here.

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
| MRR | 0.9583 |
| hit@1 | 0.9167 |
| hit@5 | 1.0 |
| coverage@5 | 0.75 |
| Deprecation win rate | 1.0 |
| Contradiction discovery | 0.375 |
| Abstention accuracy | 1.0 |
| Duplicate F1 | 1.0 |
| Residue control recall | 1.0 |
| Residue removed rate | 0.25 ceiling |
| Residue false-flag rate | 0.0 ceiling |
| Recall p95 at 1,000 | 150 ms ceiling |
| Recall p95 at 10,000 | 2000 ms ceiling |
