# Memory Economics

Neural Memory governs memory by value, not only by age. This guide covers the
controls shipped by the memory-economics program; every new default is either
ablation-gated or opt-in.

## Recall contract

Recall runs in two modes:

- **default** returns a minimal context capped end-to-end (HOT, reflex, recall
  and related sections included);
- **deep** is deliberate: an explicit `depth=3`, a causal/temporal question, or
  anchors that have no intersecting evidence. It gets its own output budget.

A failed sufficiency check never enables deep mode. The cap is applied in the
MCP recall handler after every merge point, so `nmem_context` and cross-brain
recall are bounded too.

## Write-time admission

`nmem_remember` decides between the permanent store and the 24h ephemeral layer.
Explicit durable intent (structured context, a hot/cold tier, an expiry) always
wins. Otherwise content signal decides: causal and decision language, specific
identifiers and substance score higher; scratch notes, acknowledgements and bare
questions go ephemeral. A memory is never rejected - only placed.

## Unified memory value

One score reads fiber metadata (type, priority, salience, access, pin, grounding,
causality, quality, `_used`/`_wasted`) and produces:

- a structural prior that works with zero feedback;
- a Beta posterior that moves only when outcomes are reported;
- a net value (posterior minus a bounded token cost) used by heat, prune
  protection and eviction ranking.

`nmem_report_outcome` is additive: nothing requires it, and the structural prior
still works when it is never called.

## Compression and rehydration

Compression keeps evidence atoms (time, number, identifier, negation, decision,
causal) instead of truncating blindly:

- a template compression that would preserve less than half the atoms is
  downgraded to the reversible entity-only tier before any backup is written;
- the archive tier never clears the anchor's matchable content;
- the first backup always holds the true original - later tier upgrades extend
  the tier instead of overwriting it.

In deep recall with a low-confidence result, compressed fibers are lazily
rehydrated from their backup (tiers 1-2) or neuron snapshots (tiers 3-4). This is
read-only and bounded to a share of the context budget.

## Garbage collection (`nmem_gc`)

`nmem_gc` classifies garbage and reports it:

| Class | Kind | Apply |
|-------|------|-------|
| expired, superseded, duplicate, tombstoned | structural | may be archived up to a cap |
| outdated decision, paraphrase, never used | semantic suspect | never applied |

Apply is archive-only: the anchor's lifecycle status is flipped and the fiber
metadata records why. Nothing is deleted - that stays with `nmem_forget` (and
the expiry cleanup). Pinned, high-salience and high-value fibers are skipped.
Support and tombstone metadata live in the fiber metadata, so there is no
schema change.

```bash
nmem_gc()                                # report only (default)
nmem_gc(action="apply", cap=25)           # archive structural garbage, capped
nmem_gc(classes=["expired"])              # restrict the pass
```

The `gc` consolidation strategy runs the report during sleep. Archiving there
is opt-in: `gc_auto_apply = true` with `gc_apply_cap`.

## Budget and adaptive sleep (opt-in)

- `budget` consolidation strategy ranks memories by value per token and plans
  evictions. It only archives when `budget_auto_apply = true`, and it never
  touches protected memories.
- `adaptive_strategy = true` lets a scheduled `all` run skip strategies that
  have no work, based on brain stats.
- `micro_gc_enabled = true` runs a small, capped GC on an operation counter
  instead of waiting for the 24h sleep.

All three are off by default.

## Rule distillation (opt-in)

When enabled, repeated patterns in decision/error/instruction memories are
distilled into rules. A rule is accepted only when it beats the baseline on a
held-out split, and unreinforced rules decay every pass and are dropped below a
floor. Rules are ordinary memories with `_rule` metadata; the evidence fibers
are never deleted. Distillation is off by default and is judged by an ablation,
not by a target number copied from a paper.

## Where to look

- Engine: `src/neural_memory/engine/memory_value.py`, `compression.py`,
  `gc.py`, `memory_budget.py`, `rule_distiller.py`
- Recall: `src/neural_memory/engine/recall_contract.py`,
  `src/neural_memory/mcp/recall_handler.py`
- Probes: `scripts/benchmark/recall_contract_probes.py`,
  `scripts/benchmark/gc_probes.py`
