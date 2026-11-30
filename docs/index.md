---
description: "Open-source persistent memory for AI agents: an MCP server that stores memories as a neural graph and recalls them by spreading activation. Free, offline, MIT."
hide:
  - navigation
---

# NeuralMemory

<p class="nm-lead"><strong>Your AI agent forgets everything between sessions. NeuralMemory gives it a brain.</strong></p>

NeuralMemory is an open-source (MIT) memory layer for AI agents. It runs as an
**MCP server** next to Claude Code, Cursor, Windsurf, Claude Desktop and any
other MCP client, stores what your agent learns as a graph of neurons and
synapses, and recalls it by **spreading activation**, the way one thought
leads to the next. No vector database, no API calls, no embedding bill.
Everything stays on your machine.

[Start in 2 minutes](guides/quickstart-guide.md){ .md-button .md-button--primary }
[How it works](concepts/how-it-works.md){ .md-button }
[What Pro adds](#free-and-pro){ .md-button }

<p align="center">
  <a href="https://github.com/nhadaututtheky/neural-memory/actions"><img src="https://github.com/nhadaututtheky/neural-memory/workflows/CI/badge.svg" alt="CI"></a>
  <a href="https://pypi.org/project/neural-memory/"><img src="https://img.shields.io/pypi/v/neural-memory.svg" alt="PyPI"></a>
  <a href="https://www.python.org/downloads/"><img src="https://img.shields.io/badge/python-3.11+-blue.svg" alt="Python 3.11+"></a>
  <a href="https://opensource.org/licenses/MIT"><img src="https://img.shields.io/badge/License-MIT-green.svg" alt="License: MIT"></a>
</p>

---

## Install

```bash
pip install neural-memory
nmem init --full     # config, brain, MCP entry, hooks — then restart your AI tool
```

Or add the MCP server to your client yourself:

=== "Claude Code (plugin)"

    ```bash
    /plugin marketplace add nhadaututtheky/neural-memory
    /plugin install neural-memory@neural-memory-marketplace
    ```

    Installs the MCP server, skills, commands and hooks in one go.

=== "Claude Code (CLI)"

    ```bash
    claude mcp add --scope user neural-memory -- nmem-mcp
    # no pip install? use uvx:
    claude mcp add --scope user neural-memory -- uvx --from neural-memory nmem-mcp
    ```

=== "Cursor"

    `~/.cursor/mcp.json` (global) or `.cursor/mcp.json` (project):

    ```json
    {
      "mcpServers": {
        "neural-memory": { "command": "nmem-mcp" }
      }
    }
    ```

=== "Windsurf"

    `~/.codeium/windsurf/mcp_config.json`:

    ```json
    {
      "mcpServers": {
        "neural-memory": { "command": "nmem-mcp" }
      }
    }
    ```

=== "Claude Desktop"

    `claude_desktop_config.json` (macOS: `~/Library/Application Support/Claude/`,
    Windows: `%APPDATA%\Claude\`):

    ```json
    {
      "mcpServers": {
        "neural-memory": { "command": "nmem-mcp" }
      }
    }
    ```

=== "Other clients"

    VS Code, Cline, Zed, JetBrains, Gemini CLI, Amazon Q, Neovim, Warp, Docker…
    every config is in the [MCP server setup guide](guides/mcp-server.md).

Restart the client and the server initializes itself on first use. Check
everything with `nmem doctor`.

---

## Three tools are all your agent needs

63 MCP tools are available, but day to day your agent uses three:

| Tool | What it does |
|------|-------------|
| `nmem_remember` | Store a memory. Type, tags and connections are detected automatically |
| `nmem_recall` | Recall by association. Related memories surface even without matching keywords |
| `nmem_recap` | Resume where you left off at the start of a session |

Sessions, context loading, consolidation and habit tracking run in the
background. A fresh install lists the **standard** set of 10 tools to keep
token use low; `nmem config tier full` lists all 63
([tool tiers](guides/mcp-server.md#tool-tiers)). Check brain health with
`nmem health` or the dashboard. [All 63 tools →](api/mcp-tools.md)

---

## Why a graph instead of search

When you ask *"why did Tuesday's outage happen?"*, a vector store returns the
most similar sentence. NeuralMemory follows the chain:

```text
outage ← CAUSED_BY ← JWT expiry ← SUGGESTED_BY ← Alice's review
```

| | Search-based memory (RAG) | NeuralMemory |
|--|---------------------|--------------|
| Retrieval | Similarity score | Graph traversal (spreading activation) |
| Relationships | None | 24 explicit types: `CAUSED_BY`, `LEADS_TO`, `RESOLVED_BY`… |
| LLM / embeddings | Required | Not required. Fully offline |
| Multi-hop questions | Several queries | One traversal |
| Lifecycle | Static | Decay, reinforcement, consolidation |
| Cost per 1K queries | ~$0.02 | $0.00 |

Not sure it fits? Read the [honest comparison](compare/index.md), including
where NeuralMemory is the wrong choice.

---

## What people use it for

<div class="grid cards" markdown>

-   :material-code-braces:{ .lg .middle } **Coding agents that remember**

    ---

    Decisions, fixes and project conventions survive across sessions in Claude
    Code, Cursor and Windsurf.

    [:octicons-arrow-right-24: Coding agent memory](use-cases/coding-agent-memory.md)

-   :material-source-branch:{ .lg .middle } **"Why did we do that?"**

    ---

    Keep a causal decision and incident log your agent can trace back
    through.

    [:octicons-arrow-right-24: Decision & incident log](use-cases/decision-log.md)

-   :material-file-document-multiple:{ .lg .middle } **A brain from your documents**

    ---

    Train a brain from PDFs, DOCX, Markdown and more, then recall by
    association.

    [:octicons-arrow-right-24: Knowledge from documents](use-cases/document-knowledge.md)

</div>

---

## Free and Pro

The free core is complete: all 63 tools, unlimited memories, fully offline, MIT
licensed. **You never have to pay.** Pro is for brains that grow large, when
keyword recall starts missing related memories and consolidation slows down.

| | Free (SQLite) | Pro (InfinityDB) |
|--|:---:|:---:|
| Recall | Keyword match (FTS5) + spreading activation | Semantic similarity (HNSW) + spreading activation |
| Scale tested | ~50K neurons | 2M+ neurons |
| Compression | Text-level trimming | 5-tier vector compression |
| Consolidation | O(N²) | O(N×k) Smart Merge |
| Cloud sync | Change-log push/pull | + Merkle delta sync (self-hosted `nmem serve` hub) |
| Extra MCP tools | — | `cone_query`, `tier_info`, `pro_merge` |

30-day money-back guarantee. Downgrade any time and keep your data.

[See what Pro adds](https://neuralmemory.theio.vn/landing/pro-landing.html?utm_source=docs&utm_medium=home){ .md-button .md-button--primary }
[Pricing](landing/pricing.md){ .md-button }
[Pro quickstart](guides/pro-quickstart.md){ .md-button }

---

## Next steps

<div class="grid cards" markdown>

-   :material-rocket-launch:{ .lg .middle } **Quickstart**

    ---

    Install, connect your agent and store the first memory.

    [:octicons-arrow-right-24: Quickstart guide](guides/quickstart-guide.md)

-   :material-brain:{ .lg .middle } **Concepts**

    ---

    Neurons, synapses, fibers and spreading activation in plain words.

    [:octicons-arrow-right-24: How it works](concepts/how-it-works.md)

-   :material-frequently-asked-questions:{ .lg .middle } **FAQ**

    ---

    Setup problems, per-project brains, sync, NeuralMemory vs RAG.

    [:octicons-arrow-right-24: FAQ](FAQ.md)

-   :material-monitor-dashboard:{ .lg .middle } **Dashboard**

    ---

    `pip install "neural-memory[server]"`, then `nmem serve` and open
    `http://localhost:8000/ui`.

    [:octicons-arrow-right-24: Server API](api/server.md)

-   :material-microsoft-visual-studio-code:{ .lg .middle } **VS Code extension**

    ---

    Memory tree, graph explorer and CodeLens inside your editor.

    [:octicons-arrow-right-24: Marketplace](https://marketplace.visualstudio.com/items?itemName=neuralmem.neuralmemory)

-   :material-chart-bar:{ .lg .middle } **Benchmarks**

    ---

    Reproducible measurements, with the scripts to run them.

    [:octicons-arrow-right-24: Benchmarks](benchmarks.md)

</div>
