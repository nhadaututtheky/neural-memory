---
description: "Give Grok Bot persistent memory with Neural Memory: add nmem-mcp as a local MCP connector, paste the connector instruction, and check it works."
---

# Grok Bot

Grok Bot loads MCP servers as **connectors**. Neural Memory runs as a local
stdio connector, so Grok Bot gets `nmem_recall`, `nmem_remember`,
`nmem_recap` and the rest of the standard tool set.

Grok Bot has **no lifecycle hooks** (nothing runs at session start, before
compaction or at the end of a turn), so Neural Memory can't capture anything
automatically. The model has to call the tools itself. The server's MCP
`instructions` already describe when to do that; a short connector
instruction makes it reliable.

## 1. Install

```bash
pip install neural-memory      # or skip this and use uvx below
```

## 2. Add the connector

In Grok Bot, add a **local (stdio) MCP server** connector:

| Field | Value |
|---|---|
| Name | `neural-memory` |
| Command | `nmem-mcp` |
| Arguments | *(none)* |

Without a pip install, use command `uvx` with arguments
`--from neural-memory nmem-mcp`. `nmem setup mcp --client grok-bot --print`
prints the values for your machine.

The connector exposes the **standard** tool tier (10 tools). Grok Bot can only
call tools the server lists, so run `nmem config tier full` if you want it to
see all 63 (for example `nmem_forget` to close TODOs early).

## 3. Paste the connector instruction

Put this in the connector's custom instruction field:

```text
Neural Memory = long-term project memory. No automatic hooks here, so do it yourself:
- When a task touches a project or past work, first call nmem_situation (or nmem_recall "<project> <topic>") once. Skip for unrelated one-off questions.
- After finishing a task, save only durable knowledge with nmem_remember: decisions (with why/alternatives), bug root cause + fix, user preferences, workflows, verified facts. Set type, priority, and tags [project, topic]. One fact per memory, causal wording ("chose X over Y because Z").
- Before ending a long session: nmem_auto(action="process", text="<2-3 sentence summary>").
- Never store secrets, tokens, passwords, personal data, or temporary debug state; don't save what is already in the repo or git log.
- Use compact=true. If recall finds nothing useful, carry on normally.
```

## 4. Check it works

Ask Grok Bot to call `nmem_situation`. A fresh brain answers with
`"suggestion": "Fresh brain — call nmem_session(...)"`. Then tell it a
decision ("we chose SQLite over Postgres because the app is single-user") and,
in a new chat, ask what database you chose.

## Notes

- **One brain for every bot:** the connector runs on the machine that hosts
  your bots, so every bot that has the connector shares the same brain
  (`~/.neuralmemory`). Use `nmem brain create <name>` plus
  `NEURALMEMORY_BRAIN=<name>` in the connector's environment to separate them.
- **Secrets are masked on output** (`[safety] redact_output`, on by default),
  but the instruction above still tells the model not to store them.
- **Projects:** recall is scoped to the current project when one is set;
  pass `project="*"` to search everything.

See the [setup matrix](clients.md) for every other agent.
