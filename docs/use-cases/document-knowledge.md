---
description: "Train a NeuralMemory brain from project docs, specs, PDFs or a database schema, so your AI agent recalls them as permanent knowledge by association."
---

# Knowledge from your documents

**The problem:** your agent keeps asking about things that are written down
somewhere: the onboarding guide, the architecture notes, the database schema.

**With NeuralMemory:** train the brain on those documents once. The content
becomes **pinned** knowledge (no decay, no pruning) that recall connects with
everything else the agent learns.

## Train from files

```bash
nmem train ./docs --domain onboarding        # Markdown by default
```

Through MCP, the agent can do it too, including rich formats:

```python
nmem_train(action="train", path="docs/", extensions=[".md", ".pdf", ".docx"], domain_tag="onboarding")
nmem_train(action="status")
```

PDF, DOCX, PPTX, HTML, XLSX and CSV need the extract extra:
`pip install "neural-memory[extract]"`. Use `nmem_source` to register where a
document came from, so trained memories keep their provenance.

## Train from a database schema

```python
nmem_train_db(action="train", connection_string="sqlite:///app.db", domain_tag="ecommerce")
```

The brain learns tables, columns and relationships (not your row data), so
the agent can answer "which table holds refunds?" without opening the
database. ([FAQ: database training](../FAQ.md#database-training))

## Index a codebase

```bash
nmem index . --ext .py
```

Symbols, imports and their relationships become recallable, for code-aware
answers.

## When to use RAG instead

Training works best for a **small set of documents where relationships
matter** (rough guide: fewer than 20 files). For a large corpus where you need
the exact paragraph back, use a vector database, possibly next to
NeuralMemory. See [NeuralMemory vs vector database RAG](../compare/neuralmemory-vs-vector-rag.md).
