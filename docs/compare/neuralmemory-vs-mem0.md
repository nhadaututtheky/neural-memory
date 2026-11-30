---
description: "NeuralMemory vs Mem0 for AI agent memory: LLM fact extraction and vector search vs offline graph recall with zero API calls. Honest pros, cons and when to pick each."
---

# NeuralMemory vs Mem0

Both give an AI agent memory that outlives a session. They are built on
opposite ideas.

| | Mem0 | NeuralMemory |
|--|------|--------------|
| How a memory is written | An LLM extracts facts and resolves conflicts (LLM calls per write) | Rule-based extraction: keywords, entities, typed relations. **No LLM calls** |
| How it is recalled | Vector similarity search | Spreading activation through a graph of neurons and synapses |
| Storage | Vector store plus history store (optionally a graph DB) | One SQLite file per brain |
| Runs offline | No (needs an LLM API for writes) | Yes |
| Cost per operation | LLM and embedding API calls | $0 |
| Integrations | Many frameworks (LangChain, CrewAI…) and SDKs | MCP clients (Claude Code, Cursor, Windsurf, Claude Desktop…), CLI, Python API, REST server |
| Hosted option | Yes (Mem0 Platform) | No. Self-hosted only; optional sync through your own Cloudflare Worker |
| License | Open source core plus commercial platform | MIT, plus optional paid Pro features |

## Where Mem0 is the better choice

- **Messy natural-language input.** LLM extraction understands meaning;
  NeuralMemory's rule-based extraction matches patterns. If your agent stores
  long, unstructured conversation, Mem0 will pull more out of it.
- **Framework integrations and a managed service.** If you build on LangChain
  or CrewAI, or you want a hosted API with support, Mem0 has a much bigger
  ecosystem and team.
- **Always getting *something* back.** Vector search returns the nearest
  neighbours even for vague queries. NeuralMemory's free core anchors recall
  on query terms, so a query that shares nothing with stored memories can come
  back empty (optional [embeddings](../guides/embedding-setup.md) or Pro's
  vector search close that gap).

## Where NeuralMemory is the better choice

- **Personal and coding-agent memory on your own machine.** Install with
  `pip install neural-memory`, add the MCP server, done. No API keys.
- **Zero cost and offline.** Writes and reads are pure graph operations, so
  they cost nothing and work on a plane or in an air-gapped network.
- **Causal and temporal questions.** Explicit relations (`CAUSED_BY`,
  `LEADS_TO`, `BEFORE`/`AFTER`…) let the agent follow *why* and *what came
  next*, not just *what is similar*. See
  [Temporal recall recipes](../guides/temporal-recipes.md).
- **Portability.** A brain is one SQLite file: copy it, back it up, export it
  to JSON, version and roll it back.
- **Memory that changes with use.** Unused memories decay, recalled ones
  strengthen, and episodic memories consolidate into semantic knowledge.

## Using both

`nmem_import` with `source="mem0"` copies existing Mem0 memories into a
NeuralMemory brain, so you can try graph recall on your real data before
deciding. See [Memory layer unification](../guides/memory-layer-unification.md).

## Next

- [Quickstart](../guides/quickstart-guide.md): running in two minutes
- [How it works](../concepts/how-it-works.md)
- [All comparisons](index.md)
