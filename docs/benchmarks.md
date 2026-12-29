---
description: "Offline recall benchmark for Neural Memory: measured MRR, hit rate, coverage, abstention, duplicate F1, and latency."
---

# Benchmarks

Measured with `python scripts/recall_eval.py --check --scale 1000,10000` on this change.
Every number below comes from that run. The suite is offline: a fresh in-memory brain,
the real encoder, and `ReflexPipeline`. No API keys.

Fixture: `benchmarks/recall_eval.json` (`schema_version` 1.0).
Quality numbers are the **minimum** across `PYTHONHASHSEED` 0, 1, and 2.
Latency is one pass at seed 0.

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
| coverage@5 (multi-hop) | 0.6250 |
| Deprecation win rate | 0.3235 |
| Stale wording gone | 0.0000 |
| Contradiction discovery | 0.3750 |
| Abstention accuracy | 1.0000 |
| Duplicate F1 | 1.0000 |

Deprecation win rate is 11 of 34 updates on the weakest seed. Stale wording is
gone on 0 of 34 on that seed. Default recall often keeps the old sentence.

Multi-hop coverage@5 is 5 of 8 on every seed. Duplicate detection is
8 true positives, 0 false positives, 8 true negatives, 0 false negatives.

## Latency

Scale brains use the real encoder with conflict detection skipped, because
that check grows with brain size and is already scored in the quality suite.
Recall itself is the unmodified pipeline.

| Memories | Encode | Recall p50 | Recall p95 |
|---:|---:|---:|---:|
| 1,000 | 11.7 s | 21.2 ms | 28.3 ms |
| 10,000 | 1492.7 s | 360.2 ms | 516.4 ms |

## Reproduce

```bash
make eval
# same gate:
python scripts/recall_eval.py --check --scale 1000,10000
nmem eval --check
```

CI job `Recall Eval` fails when a quality metric falls below
`benchmarks/recall_eval_thresholds.json`, or when recall p95 exceeds the
latency ceiling in that file.

## Gates

| Metric | Floor |
|---|---:|
| MRR | 0.93 |
| hit@1 | 0.88 |
| hit@5 | 0.95 |
| coverage@5 | 0.50 |
| Deprecation win rate | 0.29 |
| Contradiction discovery | 0.25 |
| Abstention accuracy | 0.875 |
| Duplicate F1 | 0.90 |
| Recall p95 at 1,000 | 150 ms ceiling |
| Recall p95 at 10,000 | 2000 ms ceiling |
