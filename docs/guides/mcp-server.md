---
description: "Copy-paste MCP config for NeuralMemory in Claude Code, Cursor, Devin/Windsurf, VS Code, Claude Desktop, Cline, Zed, Gemini CLI, Codex, Grok Bot and more."
---

# MCP Server Setup — All Editors & Clients

> **Copy-paste the config for your editor and you're done.**
> No `nmem init` needed — the server auto-initializes on first use.
>
> **Or let `nmem` do it:** `nmem setup mcp --client all` writes the config for every
> agent it detects, and `nmem setup hooks --client all` adds automatic capture where
> the agent supports hooks. The generated [setup matrix](clients.md) covers Codex CLI,
> Gemini CLI, Copilot CLI, Kiro, OpenCode, Goose, Amp, Continue and
> [Grok Bot](grok-bot.md) as well.

---

## Table of Contents

- [Requirements](#requirements)
- [Claude Code (Plugin)](#claude-code-plugin-recommended)
- [Claude Code (Manual MCP)](#claude-code-cli-recommended-for-manual-setup)
- [Cursor](#cursor)
- [Devin Desktop / Windsurf](#devin-desktop-windsurf)
- [VS Code](#vs-code)
- [Claude Desktop](#claude-desktop)
- [Cline](#cline)
- [Zed](#zed)
- [Google Antigravity](#google-antigravity)
- [JetBrains IDEs](#jetbrains-ides-intellij-pycharm-webstorm)
- [Gemini CLI](#gemini-cli)
- [Amazon Q Developer](#amazon-q-developer)
- [Neovim](#neovim)
- [Warp Terminal](#warp-terminal)
- [Custom / Other MCP Clients](#custom-other-mcp-clients)
- [Alternative: Python Module](#alternative-python-module-directly)
- [Alternative: Docker](#alternative-docker)
- [Environment Variables](#environment-variables)
- [Resource Usage](#resource-usage)
- [Available Tools](#available-tools)
- [Resources](#resources)
- [Agent Instructions](#agent-instructions)
- [Troubleshooting](#troubleshooting)

---

## Requirements

- **Python 3.11+**
- **pip** or **uv** package manager

```bash
# Install via pip
pip install neural-memory

# Or via uv (faster)
uv pip install neural-memory
```

> **Note:** If using `uvx` (recommended for Claude Code), you don't need to install manually — `uvx` handles it automatically.

---

## Claude Code (Plugin — Recommended)

The easiest way. One command installs everything:

```bash
/plugin marketplace add nhadaututtheky/neural-memory
/plugin install neural-memory@neural-memory-marketplace
```

This auto-configures the MCP server, skills, commands, agent, and hooks.

> The plugin's hooks call the `nmem-hook-*` commands, so also run
> `pip install neural-memory` (or `uv tool install neural-memory`) to put them on your PATH.

---

## Claude Code (CLI — Recommended for Manual Setup)

The official way to add MCP servers to Claude Code:

```bash
# Global (all projects):
claude mcp add --scope user neural-memory -- nmem-mcp

# Or with uvx (no pip install needed):
claude mcp add --scope user neural-memory -- uvx --from neural-memory nmem-mcp

# Project-only:
claude mcp add neural-memory -- nmem-mcp
```

**Alternatively**, add to your project's `.mcp.json` manually:

```json
{
  "mcpServers": {
    "neural-memory": {
      "command": "uvx",
      "args": ["--from", "neural-memory", "nmem-mcp"]
    }
  }
}
```

Or if you installed via pip (no `uvx`):

```json
{
  "mcpServers": {
    "neural-memory": {
      "command": "nmem-mcp"
    }
  }
}
```

> **Note:** Do NOT add MCP servers to `~/.claude/settings.json` or `~/.claude/mcp_servers.json` — Claude Code does not read MCP config from those files. Use `claude mcp add` or `.mcp.json`.

---

## Cursor

Add to `~/.cursor/mcp.json` (global) or `.cursor/mcp.json` (project):

```json
{
  "mcpServers": {
    "neural-memory": {
      "command": "nmem-mcp"
    }
  }
}
```

**With uvx (no pip install needed):**

```json
{
  "mcpServers": {
    "neural-memory": {
      "command": "uvx",
      "args": ["--from", "neural-memory", "nmem-mcp"]
    }
  }
}
```

Restart Cursor after adding the config.

---

## Devin Desktop / Windsurf

Windsurf is now **Devin Desktop**. Add to `~/.config/devin/mcp_config.json`
(older Windsurf installs: `~/.codeium/windsurf/mcp_config.json`):

```json
{
  "mcpServers": {
    "neural-memory": {
      "command": "nmem-mcp"
    }
  }
}
```

**With uvx:**

```json
{
  "mcpServers": {
    "neural-memory": {
      "command": "uvx",
      "args": ["--from", "neural-memory", "nmem-mcp"]
    }
  }
}
```

Restart the editor after adding.

---

## VS Code

### With Continue Extension

Create `.continue/mcpServers/neural-memory.yaml` in your workspace (MCP works in agent mode):

```yaml
name: Neural Memory
version: 0.0.1
schema: v1
mcpServers:
  - name: neural-memory
    type: stdio
    command: nmem-mcp
```

### With Copilot Chat (MCP support)

Run **MCP: Open User Configuration** (user `mcp.json`) or create `.vscode/mcp.json`
in the workspace — or run `nmem setup mcp --client vscode`:

```json
{
  "servers": {
    "neural-memory": {
      "type": "stdio",
      "command": "nmem-mcp"
    }
  }
}
```

### VS Code Extension (GUI)

For a graphical experience, install the [NeuralMemory VS Code Extension](https://marketplace.visualstudio.com/items?itemName=neuralmem.neuralmemory) from the marketplace.

---

## Claude Desktop

Add to `claude_desktop_config.json`:

- **macOS**: `~/Library/Application Support/Claude/claude_desktop_config.json`
- **Windows**: `%APPDATA%\Claude\claude_desktop_config.json`

```json
{
  "mcpServers": {
    "neural-memory": {
      "command": "nmem-mcp"
    }
  }
}
```

**With uvx:**

```json
{
  "mcpServers": {
    "neural-memory": {
      "command": "uvx",
      "args": ["--from", "neural-memory", "nmem-mcp"]
    }
  }
}
```

**Windows — full path (if `nmem-mcp` not in PATH):**

```json
{
  "mcpServers": {
    "neural-memory": {
      "command": "python",
      "args": ["-m", "neural_memory.mcp"]
    }
  }
}
```

Restart Claude Desktop after adding.

---

## Cline

Add to Cline MCP settings (`cline_mcp_settings.json` in your VS Code workspace):

```json
{
  "mcpServers": {
    "neural-memory": {
      "command": "nmem-mcp",
      "disabled": false
    }
  }
}
```

**With uvx:**

```json
{
  "mcpServers": {
    "neural-memory": {
      "command": "uvx",
      "args": ["--from", "neural-memory", "nmem-mcp"],
      "disabled": false
    }
  }
}
```

---

## Zed

Add to Zed `settings.json` (`~/.config/zed/settings.json`) under `context_servers`:

```json
{
  "context_servers": {
    "neural-memory": {
      "command": "nmem-mcp",
      "args": [],
      "env": {}
    }
  }
}
```

---

## Google Antigravity

Google's AI-powered editor with built-in MCP Store.

### Option 1: MCP Store (GUI)

1. Open the **MCP Store** via the `...` dropdown at the top of the editor's agent panel
2. Browse & install servers directly
3. Authenticate if prompted

### Option 2: Custom Config (for NeuralMemory)

1. Open MCP Store → click **"Manage MCP Servers"**
2. Click **"View raw config"**
3. Add NeuralMemory to `mcp_config.json` (`~/.gemini/config/mcp_config.json`):

```json
{
  "mcpServers": {
    "neural-memory": {
      "command": "nmem-mcp"
    }
  }
}
```

**With uvx:**

```json
{
  "mcpServers": {
    "neural-memory": {
      "command": "uvx",
      "args": ["--from", "neural-memory", "nmem-mcp"]
    }
  }
}
```

4. Save and restart the editor.

> **Tip:** Antigravity also supports connecting to NeuralMemory's FastAPI server mode. Run `nmem serve` and connect via HTTP if you prefer server-side integration.

---

## JetBrains IDEs (IntelliJ, PyCharm, WebStorm)

JetBrains IDEs support MCP via the built-in AI Assistant or the JetBrains AI plugin.

Go to **Settings → Tools → AI Assistant → MCP Servers → Add**, or edit the config file directly:

- **Location**: `.idea/mcpServers.json` (project) or global settings

```json
{
  "mcpServers": {
    "neural-memory": {
      "command": "nmem-mcp"
    }
  }
}
```

**With uvx:**

```json
{
  "mcpServers": {
    "neural-memory": {
      "command": "uvx",
      "args": ["--from", "neural-memory", "nmem-mcp"]
    }
  }
}
```

Restart the IDE after adding.

---

## Gemini CLI

Add to `~/.gemini/settings.json`:

```json
{
  "mcpServers": {
    "neural-memory": {
      "command": "nmem-mcp"
    }
  }
}
```

**With uvx:**

```json
{
  "mcpServers": {
    "neural-memory": {
      "command": "uvx",
      "args": ["--from", "neural-memory", "nmem-mcp"]
    }
  }
}
```

---

## Amazon Q Developer

> Amazon Q Developer is being wound down in favour of Kiro — see the
> [setup matrix](clients.md#kiro) for `~/.kiro/settings/mcp.json`.

Add to `~/.aws/amazonq/mcp.json`:

```json
{
  "mcpServers": {
    "neural-memory": {
      "command": "nmem-mcp"
    }
  }
}
```

**With uvx:**

```json
{
  "mcpServers": {
    "neural-memory": {
      "command": "uvx",
      "args": ["--from", "neural-memory", "nmem-mcp"]
    }
  }
}
```

---

## Neovim

With [mcp-hub.nvim](https://github.com/ravitemer/mcphub.nvim) or similar MCP plugin, add to your `mcpservers.json`:

```json
{
  "mcpServers": {
    "neural-memory": {
      "command": "nmem-mcp"
    }
  }
}
```

Or configure in Lua:

```lua
require("mcphub").setup({
  servers = {
    ["neural-memory"] = {
      command = "nmem-mcp",
    },
  },
})
```

---

## Warp Terminal

Add to Warp's MCP config (`~/.warp/mcp.json`):

```json
{
  "mcpServers": {
    "neural-memory": {
      "command": "nmem-mcp"
    }
  }
}
```

---

## Custom / Other MCP Clients

NeuralMemory uses **stdio transport** (JSON-RPC 2.0 over stdin/stdout). Any MCP-compatible client can connect:

```json
{
  "name": "neural-memory",
  "transport": "stdio",
  "command": "nmem-mcp"
}
```

Or with explicit Python:

```json
{
  "name": "neural-memory",
  "transport": "stdio",
  "command": "python",
  "args": ["-m", "neural_memory.mcp"]
}
```

---

## Alternative: Python Module Directly

If `nmem-mcp` is not in your PATH, use the Python module:

```json
{
  "neural-memory": {
    "command": "python",
    "args": ["-m", "neural_memory.mcp"]
  }
}
```

**macOS/Linux with specific Python:**

```json
{
  "neural-memory": {
    "command": "python3",
    "args": ["-m", "neural_memory.mcp"]
  }
}
```

**Windows with full path:**

```json
{
  "neural-memory": {
    "command": "C:\\Users\\YOU\\AppData\\Local\\Programs\\Python\\Python312\\python.exe",
    "args": ["-m", "neural_memory.mcp"]
  }
}
```

---

## Alternative: Docker

```bash
docker run -i --rm -v neuralmemory:/root/.neuralmemory ghcr.io/nhadaututtheky/neural-memory:latest nmem-mcp
```

```json
{
  "neural-memory": {
    "command": "docker",
    "args": [
      "run", "-i", "--rm",
      "-v", "neuralmemory:/root/.neuralmemory",
      "ghcr.io/nhadaututtheky/neural-memory:latest",
      "nmem-mcp"
    ]
  }
}
```

---

## Environment Variables

| Variable | Default | Description |
|----------|---------|-------------|
| `NEURALMEMORY_BRAIN` | `"default"` | Brain name to use |
| `NEURALMEMORY_DATA_DIR` | `~/.neuralmemory` | Data directory |
| `NEURAL_MEMORY_DEBUG` | `0` | Enable debug logging (`1` to enable) |
| `MEM0_API_KEY` | — | Mem0 API key (for import) |
| `COGNEE_API_KEY` | — | Cognee API key (for import) |

**Example with custom brain:**

```json
{
  "neural-memory": {
    "command": "nmem-mcp",
    "env": {
      "NEURALMEMORY_BRAIN": "work"
    }
  }
}
```

---

## Resource Usage

| Metric | Value |
|--------|-------|
| **RAM (idle)** | ~12-15 MB |
| **RAM (active, small brain)** | ~30-35 MB |
| **RAM (active, large brain)** | ~55-60 MB |
| **CPU** | Near 0% when idle |
| **Disk** | ~1-50 MB per brain (SQLite) |
| **Startup time** | < 2 seconds |

NeuralMemory is lightweight — it won't slow down your editor.

---

## Available Tools

**3 tools you need. 42 the agent handles automatically.**

64 tools are available, but most users only interact with three:

### Essential (You Use These)

| Tool | What You Do |
|------|-------------|
| `nmem_remember` | Tell the agent to remember something — auto-detects type, tags, connections |
| `nmem_recall` | Ask the agent to recall — spreading activation surfaces related memories |
| `nmem_health` | Check brain health — purity score, grade (A-F), actionable fix suggestions |

### Agent-Managed (Transparent)

These tools fire automatically via MCP instructions and hooks — you don't need to call them:

| Tool | When It Fires |
|------|---------------|
| `nmem_context` | Session start — loads recent context |
| `nmem_session` | Tracks task/feature/progress throughout session |
| `nmem_recap` | Session start — restores saved context |
| `nmem_auto` | Session end — captures remaining insights |
| `nmem_suggest` | During recall — autocomplete from brain |
| `nmem_habits` | Periodically — suggests workflow improvements |
| `nmem_stats` | On demand — brain statistics |
| `nmem_tool_stats` | On demand — tool usage analytics |
| `nmem_alerts` | On health check — surfaces warnings |

### Power User (Opt-In)

#### Knowledge Base

| Tool | Description |
|------|-------------|
| `nmem_train` | Train brain from docs (PDF, DOCX, PPTX, HTML, JSON, XLSX, CSV, MD) |
| `nmem_train_db` | Train brain from database schema |
| `nmem_index` | Index codebase for code-aware recall |
| `nmem_pin` | Pin/unpin memories (pinned = permanent, skip decay) |

#### Cognitive Reasoning

| Tool | Description |
|------|-------------|
| `nmem_hypothesize` | Create hypotheses with Bayesian confidence tracking |
| `nmem_evidence` | Submit evidence for/against — auto-updates confidence |
| `nmem_predict` | Falsifiable predictions with deadlines |
| `nmem_verify` | Verify predictions correct/wrong — propagates to hypotheses |
| `nmem_cognitive` | Hot index: ranked active hypotheses + predictions |
| `nmem_gaps` | Knowledge gap detection and tracking |
| `nmem_schema` | Schema evolution: evolve hypotheses via SUPERSEDES chain |
| `nmem_explain` | Trace shortest path between two concepts |

#### Analytics & Narrative

| Tool | Description |
|------|-------------|
| `nmem_evolution` | Brain evolution metrics (maturation, plasticity) |
| `nmem_narrative` | Generate timeline/topic/causal narratives |
| `nmem_review` | Spaced repetition reviews (Leitner box system) |
| `nmem_drift` | Detect and manage semantic drift in tags |

### Admin (Maintenance)

| Tool | Description |
|------|-------------|
| `nmem_edit` | Edit memory type, content, or priority |
| `nmem_forget` | Soft delete (set expiry) or hard delete |
| `nmem_gc` | Garbage report; optionally archive structural garbage (capped, never deletes) |
| `nmem_todo` | Quick TODO with 30-day expiry |
| `nmem_eternal` | Save project context, decisions, instructions |
| `nmem_version` | Brain version control (snapshot, rollback, diff) |
| `nmem_transplant` | Copy memories between brains |
| `nmem_conflicts` | View and resolve memory conflicts |
| `nmem_import` | Import from ChromaDB, Mem0, Cognee, Graphiti, LlamaIndex |
| `nmem_sync` | Cloud sync: push, pull, full, or seed |
| `nmem_sync_status` | Show pending changes, devices, last sync |
| `nmem_sync_config` | Configure hub URL, auto-sync, conflict strategy |
| `nmem_telegram_backup` | Send brain backup to Telegram |

---

## Tool Tiers

Fresh installs expose the **standard** tier (10 tools) to keep token overhead low. Configs created before tool tiers existed (no `[tool_tier]` section) keep **full** for compatibility. Hidden tools still work when called by name; the tier only controls which schemas are listed. Change it in `~/.neuralmemory/config.toml`:

```toml
[tool_tier]
tier = "standard"   # minimal | standard | full
parameters_alias = "auto"   # auto | always | never
```

`parameters_alias` controls the OpenAI-style `parameters` copy of `inputSchema`.
The MCP spec only defines `inputSchema`, and JSON has no references, so the copy
sends every schema twice over the wire:

- `auto` (default) — emit it for Streamable HTTP (where OpenAI-compatible bridges attach), skip it for stdio.
- `always` — pre-4.64 behaviour on every transport.
- `never` — smallest payload; MCP-native clients only.

Or via CLI:

```bash
nmem config tier --show       # show current tier
nmem config tier standard     # set to standard
nmem config tier full         # reset to full
```

| Tier | Tools | Approx. schema size* |
|------|-------|-------------|
| `minimal` | 4 | ~3.3K tokens |
| `standard` (default for new installs) | 10 | ~4.9K tokens |
| `full` | 63 | ~19.5K tokens |

\* JSON schema characters ÷ 4, stdio payload with `parameters_alias = "auto"`,
measured on v4.64. Add ~2x for `always`.

**Tier contents:**

- **minimal** — `remember`, `recall`, `context`, `recap`
- **standard** — minimal + `remember_batch`, `todo`, `session`, `situation`, `auto`, `eternal`
- **full** — all 64 tools

> Hidden tools remain callable — only the schema listing changes. If the AI model already knows a tool name, it can still call it even when the tool is not exposed in `tools/list`.

---

## Resources

The MCP server provides resources for system prompts:

| Resource URI | Description |
|-------------|-------------|
| `neuralmemory://prompt/system` | Full system prompt for AI assistants |
| `neuralmemory://prompt/compact` | Compact version for token-limited contexts |

### Get MCP Config via CLI

```bash
nmem mcp-config
```

### View System Prompt via CLI

```bash
nmem prompt            # Full prompt
nmem prompt --compact  # Compact version
nmem prompt --json     # As JSON
```

---

## Agent Instructions

`nmem setup rules` writes these for you: `--ide agents` (AGENTS.md — Codex, Copilot CLI,
OpenCode, Amp, Goose, Zed), `claude` (CLAUDE.md), `gemini` (GEMINI.md), `copilot`
(`.github/copilot-instructions.md`), `cursor` (`.cursor/rules/neural-memory.mdc`),
`windsurf` (`.windsurf/rules/`), `cline` (`.clinerules/`) and `kiro` (`.kiro/steering/`).
Shared files get a marked `<!-- neural-memory:start -->` section, so re-running is safe.
To copy them by hand:

### For Claude Code

See [`docs/agent-instructions/CLAUDE.md`](../agent-instructions/CLAUDE.md) for the full template.

### For Cursor

See [`docs/agent-instructions/.cursorrules`](https://github.com/nhadaututtheky/neural-memory/blob/main/docs/agent-instructions/.cursorrules) for the full template.

### Quick Version (any editor)

```markdown
## Memory System — NeuralMemory

This workspace uses NeuralMemory for persistent memory.
Use nmem_* MCP tools PROACTIVELY.

### Session Start (ALWAYS)
1. nmem_recap() — Resume context
2. nmem_context(limit=20, fresh_only=true) — Recent memories
3. nmem_session(action="get") — Current task

### Auto-Remember
- Decision made → nmem_remember(content="...", type="decision", priority=7)
- Bug fixed → nmem_remember(content="...", type="error", priority=7)
- TODO found → nmem_todo(task="...", priority=6)

### Auto-Recall
Before asking user → nmem_recall(query="<topic>", depth=1)

### Session End
nmem_auto(action="process", text="<session summary>")
nmem_session(action="set", feature="...", progress=0.8)
```

---

## Troubleshooting

### "nmem-mcp" not found

```bash
# Check if installed
pip show neural-memory

# Check if nmem-mcp is in PATH
which nmem-mcp    # macOS/Linux
where nmem-mcp    # Windows

# If not found, use Python module instead
python -m neural_memory.mcp
```

### Tools not appearing in editor

1. Verify the MCP config file path is correct for your editor
2. Restart the editor completely
3. Check editor logs for MCP connection errors
4. Test manually: `echo '{"jsonrpc":"2.0","method":"tools/list","id":1}' | nmem-mcp`

### Python version mismatch

```bash
# NeuralMemory requires Python 3.11+
python --version

# If you have multiple Python versions, specify the full path
```

### Windows: encoding errors

NeuralMemory handles Windows stdio encoding automatically. If you still see encoding issues:

```json
{
  "neural-memory": {
    "command": "python",
    "args": ["-m", "neural_memory.mcp"],
    "env": {
      "PYTHONIOENCODING": "utf-8"
    }
  }
}
```

### Permission denied (macOS/Linux)

```bash
chmod +x $(which nmem-mcp)
```

### uvx not found

```bash
# Install uv first
pip install uv

# Or use pipx
pipx install neural-memory
```

### Debug mode

```bash
# Run with debug logging
NEURAL_MEMORY_DEBUG=1 nmem-mcp
```

### Reset to fresh state

```bash
# macOS/Linux
rm -rf ~/.neuralmemory

# Windows
rmdir /s /q %USERPROFILE%\.neuralmemory
```

---

## Quick Reference

| Editor | Config File | Config Format |
|--------|-------------|---------------|
| **Claude Code** | `claude mcp add` or `.mcp.json` | `{ "mcpServers": { ... } }` |
| **Cursor** | `~/.cursor/mcp.json` | `{ "mcpServers": { ... } }` |
| **Devin Desktop / Windsurf** | `~/.config/devin/mcp_config.json` (legacy `~/.codeium/windsurf/mcp_config.json`) | `{ "mcpServers": { ... } }` |
| **Claude Desktop** | See [path above](#claude-desktop) | `{ "mcpServers": { ... } }` |
| **VS Code (Continue)** | `.continue/mcpServers/*.yaml` | `mcpServers: [ - name: ... ]` |
| **VS Code (Copilot)** | user `mcp.json` or `.vscode/mcp.json` | `{ "servers": { "x": { "type": "stdio", ... } } }` |
| **Cline** | `cline_mcp_settings.json` | `{ "mcpServers": { ... } }` |
| **Zed** | `~/.config/zed/settings.json` | `{ "context_servers": { ... } }` |
| **Antigravity** | `~/.gemini/config/mcp_config.json` (via MCP Store) | `{ "mcpServers": { ... } }` |
| **Codex CLI** | `~/.codex/config.toml` | `[mcp_servers.neural-memory]` |
| **Copilot CLI** | `~/.copilot/mcp-config.json` | `{ "mcpServers": { "x": { "type": "local", ... } } }` |
| **Kiro** | `~/.kiro/settings/mcp.json` | `{ "mcpServers": { ... } }` |
| **OpenCode** | `opencode.json` | `{ "mcp": { "servers": { ... } } }` |
| **Goose** | `~/.config/goose/config.yaml` | `extensions:` |
| **Grok Bot** | Connectors → local MCP server | see [Grok Bot](grok-bot.md) |
| **JetBrains** | `.idea/mcpServers.json` | `{ "mcpServers": { ... } }` |
| **Gemini CLI** | `~/.gemini/settings.json` | `{ "mcpServers": { ... } }` |
| **Amazon Q** | `~/.aws/amazonq/mcp.json` | `{ "mcpServers": { ... } }` |
| **Neovim** | `mcpservers.json` (plugin-dependent) | `{ "mcpServers": { ... } }` |
| **Warp** | `~/.warp/mcp.json` | `{ "mcpServers": { ... } }` |

**Minimum config for any editor:**

```json
{
  "neural-memory": {
    "command": "nmem-mcp"
  }
}
```

That's it. Copy, paste, restart. Done.
