---
description: "Should agent knowledge live in CLAUDE.md (or .cursorrules) or in NeuralMemory? What each is good at, the token cost, and how to use both together."
---

# NeuralMemory or CLAUDE.md?

**Short answer: both, for different things.** `CLAUDE.md` (and
`.cursorrules`, `AGENTS.md`, `GEMINI.md`…) holds the **rules** your agent must
always follow. NeuralMemory holds what the agent **learns** while it works,
and brings back only the part that matters for the task at hand.

## The difference in one table

| | `CLAUDE.md` / rules file | NeuralMemory |
|--|------------------------|--------------|
| What goes in | Rules and instructions you write by hand | Decisions, fixes, preferences, conventions the agent picks up as it works |
| When it is loaded | **All of it, every session**, into the context window | **Only what is relevant**, when the agent recalls it |
| Token cost | Grows with the file; you pay for every line on every turn | Small and bounded (`token_budget`, `compact=true`) |
| Who keeps it current | You, by editing the file | The agent: new memories, decay of unused ones, consolidation |
| Finding things | The model has to notice the line | Associative recall: related memories surface even with different words |
| History and "why" | Usually just the current rule | Causal and temporal links: why it was decided, what it replaced |
| Shared across tools | One file per tool format | One brain for every MCP client, synced across machines if you want |
| Versioned in git | Yes | The brain is a local SQLite file (export, snapshot and rollback built in) |

## Put it in `CLAUDE.md` when

- It must apply **every single time**: "never commit to main", "use pnpm",
  "answer in Vietnamese".
- It is short and stable, and you want it reviewed in pull requests.
- It tells the agent **how to use its memory** (see the template below).

## Put it in NeuralMemory when

- It was **learned**, not decreed: "the flaky test was a timezone bug",
  "Alice prefers small PRs", "we chose PostgreSQL for JSONB".
- It only matters **sometimes**: details you don't want to pay tokens for on
  every turn.
- You will want to ask **why** later, or what happened next.
- It should follow you **across projects or tools** (Claude Code today,
  Cursor tomorrow).

## The warning sign

If your `CLAUDE.md` keeps growing with "remember that…" notes, those are
memories, not rules. Move them into the brain (`nmem remember "…"` or ask the
agent) and keep the file short. The agent recalls them when they become
relevant instead of carrying all of them in every prompt.

## Use both: a minimal setup

1. Keep the rules in `CLAUDE.md`.
2. Add a few lines that tell the agent to use its memory. The ready-made
   [agent instructions template](../agent-instructions/CLAUDE.md) covers
   session start (`nmem_recap`), when to recall, what to store and what not
   to store.
3. Let NeuralMemory collect the rest. Check on it now and then with
   `nmem_health` or the dashboard.

MCP-aware clients also receive NeuralMemory's behavioral instructions
automatically when they connect, so the template is a concise reminder rather
than a requirement.

## Next

- [Quickstart](quickstart-guide.md) and [paste-to-agent prompt](quickstart-guide.md#paste-this-to-your-agent)
- [Agent memory governance](agent-memory-governance.md): what is worth storing
- [Coding agent memory](../use-cases/coding-agent-memory.md)
