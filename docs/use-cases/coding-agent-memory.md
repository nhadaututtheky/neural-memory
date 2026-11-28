---
description: "Give Claude Code, Cursor or Windsurf persistent memory: decisions, bug fixes and project conventions that survive across sessions, locally and for free."
---

# Coding agent memory that survives the session

**The problem:** every new session, your coding agent starts from zero. You
re-explain the stack, the conventions, the bug you fixed last week and why
you picked PostgreSQL. Long sessions lose early context to compaction.

**With NeuralMemory:** the agent stores what matters as it works and recalls
it when it becomes relevant, in any later session and in any MCP client that
shares the brain.

## Set it up (2 minutes)

```bash
pip install neural-memory
nmem init --full      # brain, MCP entry, auto-capture hooks, health checks
```

Restart Claude Code, Cursor or Windsurf. For other clients, copy the config
from the [MCP server guide](../guides/mcp-server.md).

## What it looks like

Tell the agent in plain language. It calls `nmem_remember` for you:

> "Remember: this project uses PostgreSQL, never SQLite."
>
> "Remember: the auth bug was a null check in login.py:42."

A week later, in a new session:

> "Why are we on PostgreSQL again?"

The agent calls `nmem_recall`, and spreading activation brings back the
decision together with what is connected to it (the reason, the related
migration, the person who suggested it), even if your question does not use
the same words.

From the terminal it is the same brain:

```bash
nmem remember "We decided to use PostgreSQL for JSONB support" --type decision
nmem recall "database choice"
```

## Why it works well for coding agents

- **Auto-capture hooks** save decisions, errors and todos from the session
  without you asking; capture hygiene keeps tool output and secrets out.
- **Per-project context, automatically.** Memories are tagged with the git
  repo and branch, and recall prefers the project you are in. Want complete
  separation? Use one brain per project
  ([multi-brain setup](../guides/multi-brain-setup.md)).
- **Typed memories** (decision, error, preference, todo, fact…) decay at
  different speeds, so a fix stays while a passing note fades.
  ([Memory types](../concepts/memory-types.md))
- **Health you can see:** `nmem_health` grades the brain A–F and says what to
  fix; the web dashboard (`nmem serve`, then `/ui`) shows the graph.
- **Local and free.** One SQLite file, no API keys, works offline.

## When the brain gets big

Past roughly 10K memories, keyword-anchored recall starts to miss related
memories that use different words. Neural Memory Pro adds HNSW vector search
and cone queries, so recall also matches by meaning.
[See what Pro adds](../landing/pro.md)

## Next

- [Quickstart guide](../guides/quickstart-guide.md)
- [Agent memory governance](../guides/agent-memory-governance.md): what an agent should and should not store
- [Cloud sync](../guides/cloud-sync.md): the same brain on every machine
