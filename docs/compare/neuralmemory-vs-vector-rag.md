---
description: "NeuralMemory vs RAG with a vector database: when you need document search, when you need agent memory, and how to run both side by side."
---

# NeuralMemory vs vector database RAG

RAG and agent memory are often mixed up. They answer different questions:

- **RAG** answers *"what does the document say?"*
- **NeuralMemory** answers *"what did we learn and decide?"*

| | RAG with a vector database | NeuralMemory |
|--|-----|-------------|
| Best for | "Find the paragraph about X" | "Why did we decide X?", "What happened after the deploy?" |
| Retrieval | Embedding similarity | Spreading activation through typed relations |
| Returns | Verbatim chunks from source documents | Memories (fibers) and the chain that connects them |
| Needs embeddings / LLM | Yes | No (optional embeddings for cross-language recall) |
| Cost | Embedding calls per document and query | $0, offline |
| Changes with use | No | Decay, reinforcement, consolidation |

## Pick RAG when

- You search a **large document corpus** (laws, specs, API docs, hundreds of
  files) and need the **exact text** back.
- Queries are paraphrases of the content and must match by meaning.

## Pick NeuralMemory when

- The agent needs to **remember its own work** across sessions: decisions,
  errors and fixes, preferences, conventions, todos.
- Questions follow **cause and time**: why something broke, what led to a
  decision, what happened next.
- You want it **local, free and offline**.

## Use both

Many setups run a vector store for documents and NeuralMemory for agent
memory, side by side as two MCP servers. For small document sets where
relationships matter (onboarding docs, project notes), `nmem_train` can also
turn documents into permanent, pinned knowledge in the brain. See
[Knowledge from documents](../use-cases/document-knowledge.md).

!!! tip "Large brain, semantic recall?"
    Neural Memory Pro adds HNSW vector search (InfinityDB) and cone queries on
    top of spreading activation, so recall also matches by meaning at scale.
    [See what Pro adds](../landing/pro.md)

## Next

- [FAQ: NeuralMemory vs RAG](../FAQ.md#neuralmemory-vs-rag)
- [All comparisons](index.md)
