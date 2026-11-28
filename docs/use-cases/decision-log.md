---
description: "Use NeuralMemory as a causal decision and incident log: your AI agent traces why something happened through CAUSED_BY and LEADS_TO links instead of keyword search."
---

# A decision and incident log your agent can reason through

**The problem:** six weeks after an outage, nobody remembers why the token
format changed, who suggested it, or what else it touched. Search finds the
sentence that mentions "outage", not the chain behind it.

**With NeuralMemory:** decisions, errors and fixes are stored as connected
memories with explicit relations, so the agent can walk the chain:

```text
outage ← CAUSED_BY ← JWT expiry ← SUGGESTED_BY ← Alice's review
```

## Record decisions and incidents

Write them the way you would say them; causal phrases ("because", "due to",
"after", "led to") become typed links:

```bash
nmem remember "DECISION: switch to JWT for auth. REASON: stateless sessions" --type decision
nmem remember "Outage on Tuesday because the new auth service used an incompatible token format" --type error
nmem remember "Fixed the outage by accepting both token formats during migration" --type insight
```

Or just tell the agent: *"Remember that we rolled back the auth service
because of the token format mismatch."*

## Ask why, and what happened next

`nmem_explain` and `nmem_causal` are in the **full** tool tier; turn it on with
`nmem config tier full` ([tool tiers](../guides/mcp-server.md#tool-tiers)).

- `nmem_recall("why did Tuesday's outage happen")`: associative recall
  returns the incident with its connected causes and fixes.
- `nmem_explain(from_entity="outage", to_entity="JWT")`: the shortest path
  between two concepts, with the relation types along the way.
- `nmem_causal(action="trace", direction="causes")`: follow `CAUSED_BY` /
  `LEADS_TO` links from a memory; `action="sequence"` follows `BEFORE` /
  `AFTER`.
- `temporal_range` and `temporal_neighborhood`: what happened in a time window
  or around an event. See [Temporal recall recipes](../guides/temporal-recipes.md).

## Honest limits

Extraction is rule-based, not an LLM. Clear sentences with explicit cause
words produce the best links; vague or implicit causality may not be linked.
NeuralMemory records order and superseded decisions, but it does not answer
"what was true on date X?" as precisely as a bi-temporal graph such as
Graphiti ([comparison](../compare/neuralmemory-vs-graphiti.md)).

For deliberate reasoning (hypotheses, evidence, predictions), see
[Cognitive reasoning](../guides/cognitive-reasoning.md).
