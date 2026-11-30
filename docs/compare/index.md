---
description: "Which AI agent memory should you use? An honest guide to NeuralMemory vs Mem0, Graphiti and vector-database RAG, including when NeuralMemory is the wrong choice."
---

# Choosing an agent memory: honest comparisons

Every memory project says it is the best. These pages try to say *when* each
one is the better fit, including when NeuralMemory is not. The facts about
other projects come from their public docs and from our
[longer comparison post](../blog/honest-comparison-2026.md); they change
quickly, so check the projects themselves before you decide.

## The one-line version

NeuralMemory is a **local, offline, zero-cost** memory for AI agents that
recalls by **association** (spreading activation over a graph), with no LLM or
embedding calls on the write or read path. Most other systems extract facts
with an LLM and retrieve by **vector similarity**.

| If you need… | Good fit |
|--------------|---------|
| Memory for a coding agent (Claude Code, Cursor, Windsurf) on your own machine | **NeuralMemory** |
| Zero API cost, offline or air-gapped | **NeuralMemory** |
| One portable file per brain (SQLite) | **NeuralMemory** |
| "Why did we decide X?": causal and temporal chains | **NeuralMemory**, Graphiti |
| The best fact extraction from messy natural language | Mem0, Graphiti |
| Point-in-time facts with automatic invalidation | Graphiti |
| Searching a large document corpus for the exact paragraph | Vector database RAG |
| A managed cloud service with an SLA | Mem0 Platform, Zep Cloud |

## Detailed comparisons

<div class="grid cards" markdown>

-   **[NeuralMemory vs Mem0](neuralmemory-vs-mem0.md)**

    ---

    LLM fact extraction and vector search vs local graph recall with no API
    calls.

-   **[NeuralMemory vs Graphiti / Zep](neuralmemory-vs-graphiti.md)**

    ---

    Two graphs: a temporal knowledge graph on Neo4j vs a self-organizing
    memory graph in one SQLite file.

-   **[NeuralMemory vs vector database RAG](neuralmemory-vs-vector-rag.md)**

    ---

    Document search vs agent memory, and why many setups want both.

</div>

Already on another system? `nmem_import` migrates memories from ChromaDB,
Mem0, Cognee, Graphiti and LlamaIndex. See
[Memory layer unification](../guides/memory-layer-unification.md).
