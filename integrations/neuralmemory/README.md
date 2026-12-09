# NeuralMemory — OpenClaw Plugin

Brain-inspired persistent memory for AI agents. Stores experiences as interconnected neurons and recalls them through spreading activation, mimicking how the human brain works.

This is the **OpenClaw plugin** for [Neural Memory](https://github.com/nhadaututtheky/neural-memory).

## Prerequisites

```bash
pip install neural-memory
```

Python 3.11+ required. Verify the install:

```bash
nmem-mcp --help
```

## Install

```bash
npm install -g neuralmemory
```

Or add to your OpenClaw config directly.

## OpenClaw Setup

Add to `~/.openclaw/openclaw.json`:

```json
{
  "plugins": {
    "slots": {
      "memory": "neuralmemory"
    },
    "entries": {
      "neuralmemory": {
        "config": {
          "pythonPath": "python",
          "brain": "default",
          "autoContext": true,
          "autoCapture": true
        }
      }
    }
  }
}
```

> **Important**: Setting `slots.memory = "neuralmemory"` disables the default `memory-core` plugin. Without this, agents may still use `memory_search` instead of NeuralMemory tools.

## Tools

On startup the plugin lists the server's tools (`tools/list`) for diagnostics; the agent-facing tool set is the fixed core described below.

The server (4.64) provides **63 tools** in these categories. The default *standard* tier lists only 10 in `tools/list`; every tool stays callable by name:

| Category | Tools |
|----------|-------|
| **Core** | `nmem_remember`, `nmem_remember_batch`, `nmem_recall`, `nmem_context`, `nmem_todo`, `nmem_stats` |
| **Management** | `nmem_edit`, `nmem_forget`, `nmem_pin`, `nmem_health`, `nmem_evolution`, `nmem_alerts` |
| **Recall** | `nmem_suggest`, `nmem_narrative`, `nmem_explain`, `nmem_recap` |
| **Workflow** | `nmem_session`, `nmem_eternal`, `nmem_auto`, `nmem_habits`, `nmem_review` |
| **Cognitive** | `nmem_hypothesize`, `nmem_evidence`, `nmem_predict`, `nmem_verify`, `nmem_cognitive`, `nmem_gaps`, `nmem_schema` |
| **Training** | `nmem_train`, `nmem_train_db`, `nmem_index`, `nmem_import` |
| **Sync** | `nmem_sync`, `nmem_sync_status`, `nmem_sync_config`, `nmem_telegram_backup` |
| **Infra** | `nmem_version`, `nmem_transplant`, `nmem_conflicts` |

OpenClaw freezes its tool list during `register()`, so the plugin registers a fixed set of **8 core tools** up front — `nmem_remember`, `nmem_recall`, `nmem_context`, `nmem_recap`, `nmem_todo`, `nmem_auto`, `nmem_stats`, `nmem_health` (the neural-memory 4.x *standard* tier plus stats/health) — plus the `memory_search` / `memory_get` compatibility aliases. They auto-reconnect on first use, and their parameters (`project`, `tier`, `min_trust`, `compact`, ...) track the server schema.

The plugin talks to the server over **stdio** (`python -m neural_memory.mcp`). The HTTP transport added in neural-memory 4.64 (`nmem-mcp --http`: `/mcp` POST-only, `GET /mcp` → 405, `/health` for liveness, optional bearer token) is not used by this plugin.

Environment forwarded to the server process: `NEURALMEMORY_DIR`, `NEURALMEMORY_BRAIN` / `NMEM_BRAIN`, `NMEM_PROJECT` (project-scoped recall), `NMEM_AGENT_ID`, `NEURALMEMORY_SOURCE` plus the usual `PATH`/`HOME`/Python variables. Secrets such as provider API keys are deliberately not forwarded.

## Configuration

| Option | Type | Default | Description |
|--------|------|---------|-------------|
| `pythonPath` | string | `"python"` | Python executable with `neural-memory` installed |
| `brain` | string | `"default"` | Brain name (each workspace can have its own) |
| `autoContext` | boolean | `true` | Auto-inject relevant memories before each agent run |
| `autoCapture` | boolean | `true` | Auto-extract memories after each agent run |
| `contextDepth` | integer | `1` | Recall depth: 0=instant, 1=context, 2=habits, 3=deep |
| `maxContextTokens` | integer | `500` | Max tokens for auto-context injection |
| `timeout` | integer | `30000` | MCP request timeout (ms) |

## How It Works

```
OpenClaw Agent
    |
    v
NeuralMemory Plugin (this package)
    |  Spawns + manages lifecycle
    v
nmem-mcp (Python MCP server, stdio transport)
    |
    v
~/.neuralmemory/brains/<brain>.db (SQLite)
```

The plugin spawns `nmem-mcp` as a subprocess and communicates via JSON-RPC over stdio. Memories are stored in a local SQLite database.

## Troubleshooting

**Timeout on startup**: If you see `MCP timeout: initialize (30000ms)`, the Python process is slow to start. Fix:

```bash
# Pre-install to avoid cold start delays
pip install neural-memory

# Or increase the timeout in your config
"timeout": 60000
```

**"nmem-mcp not found"**: Ensure `neural-memory` is installed in the Python environment that `pythonPath` points to.

**Schema validation errors**: Upgrade to plugin `>=1.7.0` — schemas are now normalized for strict providers (Anthropic SDK, OpenAI strict mode, Gemini). The plugin strips constraint keywords, ensures `additionalProperties: false`, and adds missing `properties` fields automatically.

## How Schema Normalization Works

The plugin normalizes MCP schemas for cross-provider compatibility:

- Strips `minimum`, `maximum`, `maxLength`, `maxItems` (rejected by some providers)
- Replaces `integer` → `number` (Gemini compatibility)
- Adds `additionalProperties: false` to all objects (OpenAI strict mode)
- Ensures every object type has a `properties` field (Anthropic SDK requirement)

This means the MCP server can use full JSON Schema features while the plugin ensures the schemas work with any LLM provider.

## Claude Code (MCP Direct)

For Claude Code users, you can skip the plugin and use MCP directly for the full toolset:

```bash
claude mcp add --scope user neural-memory -- nmem-mcp
```

## Links

- [Neural Memory on GitHub](https://github.com/nhadaututtheky/neural-memory)
- [Neural Memory on PyPI](https://pypi.org/project/neural-memory/)
- [Documentation](https://neuralmemory.theio.vn/)

## License

MIT
