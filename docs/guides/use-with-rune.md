---
description: "How Rune’s neural-memory skill recalls and stores with Neural Memory. Install both, then cook, fix, debug, and rescue write across sessions."
---

# Use with Rune

[Rune](https://github.com/Rune-kit/rune) (`@rune-kit/rune`) is a skill mesh: it decides how an agent works. Neural Memory is what that work remembers the next time the agent starts. They are different jobs. Rune does not replace Neural Memory, and Neural Memory does not replace Rune.

Rune ships the bridge as a skill, not as a second memory store:

- `skills/neural-memory/SKILL.md`
- `agents/neural-memory.md`

The skill calls the Neural Memory MCP tools, including `nmem_recall` and `nmem_remember`. Session files under `.rune/` stay on disk. The skill copies the patterns worth keeping — decisions, error causes, fix approaches — into the neural graph.

## Who does what

| | Rune | Neural Memory |
|---|---|---|
| Job | How the agent works: cook, fix, debug, rescue, and the rest of the mesh | What survives the session: neurons, synapses, recall |
| Where it lives | Skills installed into the agent | One local brain, reached over MCP |
| What a later session gets | The same workflow | The memories the skills stored last time |

## Where the skill is called

Checked against the Rune repo. Names below are the skill’s own step names.

**cook.** Phase 0, Step 0.5 is Cross-Project Recall. Cook calls the `neural-memory` skill in Recall Mode with 3–5 topics for the current task. Queries are prefixed with the project name, so `"ProjectName auth pattern"` rather than `"auth pattern"`. At the end, Phase 8 Step 8.6 is Capture Learnings: Capture Mode stores 2–5 memories (decisions, patterns, error causes, trade-offs). Cook’s own call table lists `neural-memory` on phases 0 and 8 for that pair: recall at the start, capture at the end.

**fix.** After the fix is verified, Step 6b (Capture Fix Pattern) calls Capture Mode with what broke, why, and how it was fixed.

**debug.** After the root cause is identified, Step 5b (Capture Error Pattern) calls Capture Mode with the root cause, the symptoms, and the fix approach.

**rescue.** Phase 0 (Recon) calls Recall Mode for past refactoring patterns. When the rescue is complete, Capture Mode stores the refactoring patterns and decisions from that run.

The same skill also lists Capture Mode after `review` and `journal`, and Flush Mode at session end. Those are in `skills/neural-memory/SKILL.md`. This page only spells out the four workflows above.

## Install both

Neural Memory first, so the MCP tools exist before Rune tries to call them.

```bash
pip install neural-memory
nmem init --full
```

Python 3.11 or newer. `nmem init --full` writes the config, the brain, and the MCP entry. The server command is `nmem-mcp`. Client setup is in the [MCP server guide](mcp-server.md) and the [client matrix](clients.md).

Rune’s published one-line install, from its README:

```bash
npx skills add rune-kit/rune
```

That adds the skills, including `neural-memory`, through [skills.sh](https://skills.sh/rune-kit/rune). The npm package is [`@rune-kit/rune`](https://www.npmjs.com/package/@rune-kit/rune). Hooks and the full mesh use the native install for your agent, documented in the [Rune repo](https://github.com/Rune-kit/rune).

## A short run

1. Install Neural Memory and point the agent at `nmem-mcp`.
2. Install Rune so the `neural-memory` skill is available.
3. Start cook. Step 0.5 recalls 3–5 project-prefixed topics before the work.
4. Cook finishes. Step 8.6 stores a few learnings from that run.
5. If the task was a bug, debug’s Step 5b stores the error pattern and fix’s Step 6b stores the fix pattern. A rescue stores its refactoring notes the same way, at the end of the run.
6. A later session’s Step 0.5 can recall those memories. The words do not have to match. Recall walks the graph.

## Benchmark: coming soon

A benchmark with a Rune plus Neural Memory arm is being built. This section will carry the results when they exist. There are no numbers here yet.
