---
description: "NeuralMemory vs Graphiti (Zep): a temporal knowledge graph on Neo4j vs a self-organizing memory graph in one SQLite file. Honest trade-offs for AI agent memory."
---

# NeuralMemory vs Graphiti / Zep

Both store agent memory as a **graph**, which already sets them apart from
pure vector stores. They differ in how the graph is built, where it lives,
and what it is best at.

| | Graphiti (Zep) | NeuralMemory |
|--|------|--------------|
| Building the graph | An LLM extracts entities and relationships | Rule-based extraction: keywords, entities, typed relations. No LLM calls |
| Time model | Bi-temporal edges: validity windows, automatic invalidation of outdated facts | Time neurons and `BEFORE`/`AFTER` synapses; superseded memories are marked, not auto-expired |
| Recall | Hybrid search over the graph (semantic, keyword, graph distance) | Spreading activation from query anchors through weighted synapses |
| Infrastructure | A graph database server (Neo4j or FalkorDB) plus an LLM API | One SQLite file. Nothing to run besides the MCP server |
| Learning from use | Facts change when new episodes arrive | Hebbian strengthening, decay, consolidation of episodic into semantic memory |
| Hosted option | Yes (Zep Cloud) | No. Self-hosted; optional sync through your own Cloudflare Worker |

## Where Graphiti is the better choice

- **Facts that change over time.** "What was true on January 15?" is a
  first-class query in Graphiti, and contradicting facts are invalidated
  automatically. NeuralMemory tracks order and supersession, but it does not
  answer point-in-time questions as precisely.
- **High-quality extraction from conversation.** LLM-built graphs capture
  relationships that pattern matching misses.
- **Enterprise deployment.** A graph database you already operate, a research
  paper behind the design, and a commercial cloud.

## Where NeuralMemory is the better choice

- **No servers, no keys.** `pip install neural-memory` and an MCP config.
  There is no Neo4j to run and no LLM bill per write.
- **Offline and private.** Everything stays in a local SQLite file.
- **Memory that behaves like memory.** Paths you use get stronger, unused ones
  fade, and related memories surface by association even when the query does
  not name them.
- **Coding-agent workflow.** Built around MCP clients: auto-capture hooks,
  session context, brain health checks and a web dashboard.

NeuralMemory can also run on FalkorDB as an opt-in backend, but the default
and recommended setup is SQLite.

## Using both

`nmem_import` with `source="graphiti"` copies a Graphiti graph into a
NeuralMemory brain. See
[Memory layer unification](../guides/memory-layer-unification.md).

## Next

- [Neurons & synapses](../concepts/neurons-synapses.md)
- [Spreading activation](../concepts/spreading-activation.md)
- [All comparisons](index.md)
