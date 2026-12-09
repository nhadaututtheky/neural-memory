/**
 * NeuralMemory dynamic tool proxy for OpenClaw.
 *
 * Fetches all available tools from the MCP server via `tools/list` and
 * converts them into OpenClaw tool definitions. This means the plugin
 * automatically exposes every tool the MCP server provides — no hardcoded
 * schemas to maintain.
 *
 * Provider compatibility:
 *   - Strips constraint keywords (`minimum`, `maximum`, `maxLength`,
 *     `maxItems`, `minLength`) that some providers reject
 *   - Adds `additionalProperties: false` on all object schemas for
 *     OpenAI strict mode
 *   - Ensures every object type has a `properties` field (required by
 *     Anthropic SDK validation)
 *   - Uses `number` instead of `integer` for Gemini compatibility
 */
// ── Schema normalization ───────────────────────────────────
/** Keywords that some LLM providers reject in function schemas. */
const STRIP_KEYS = new Set([
    "minimum",
    "maximum",
    "maxLength",
    "minLength",
    "maxItems",
    "minItems",
    "exclusiveMinimum",
    "exclusiveMaximum",
]);
/**
 * Recursively normalize a JSON Schema node for provider compatibility:
 * - Strip constraint keywords
 * - Replace `integer` with `number` (Gemini compat)
 * - Add `additionalProperties: false` to objects (OpenAI strict mode)
 * - Ensure every object has `properties` (Anthropic SDK)
 */
function normalizeSchema(node) {
    if (node === null || node === undefined || typeof node !== "object") {
        return node;
    }
    if (Array.isArray(node)) {
        return node.map(normalizeSchema);
    }
    const obj = node;
    const result = {};
    for (const [key, value] of Object.entries(obj)) {
        if (STRIP_KEYS.has(key))
            continue;
        if (key === "type" && value === "integer") {
            result[key] = "number";
        }
        else if (key === "properties" && typeof value === "object" && value !== null) {
            // Recurse into each property definition
            const props = {};
            for (const [propName, propSchema] of Object.entries(value)) {
                props[propName] = normalizeSchema(propSchema);
            }
            result[key] = props;
        }
        else if (key === "items" && typeof value === "object" && value !== null) {
            result[key] = normalizeSchema(value);
        }
        else if ((key === "anyOf" || key === "oneOf" || key === "allOf") &&
            Array.isArray(value)) {
            result[key] = value.map(normalizeSchema);
        }
        else {
            result[key] = value;
        }
    }
    // Ensure objects have `properties` and `additionalProperties`
    if (result["type"] === "object") {
        if (!("properties" in result) || result["properties"] === undefined) {
            result["properties"] = {};
        }
        if (!("additionalProperties" in result)) {
            result["additionalProperties"] = false;
        }
    }
    return result;
}
/**
 * Convert an MCP inputSchema into a provider-safe OpenClaw JsonSchema.
 * Falls back to an empty-properties object if the schema is missing/invalid.
 */
function toSafeSchema(inputSchema) {
    if (!inputSchema || typeof inputSchema !== "object") {
        return { type: "object", properties: {}, additionalProperties: false };
    }
    const normalized = normalizeSchema(inputSchema);
    return {
        type: "object",
        properties: (normalized["properties"] ?? {}),
        ...(Array.isArray(normalized["required"]) && normalized["required"].length > 0
            ? { required: normalized["required"] }
            : {}),
        additionalProperties: false,
    };
}
// ── Tool factory ───────────────────────────────────────────
/**
 * Create a tool call helper that auto-reconnects to MCP.
 */
function makeCallFn(mcp) {
    return async (toolName, args) => {
        if (!mcp.connected) {
            try {
                await mcp.ensureConnected();
            }
            catch (err) {
                return {
                    error: true,
                    message: `NeuralMemory auto-connect failed: ${err.message}`,
                };
            }
        }
        try {
            const raw = await mcp.callTool(toolName, args);
            try {
                return JSON.parse(raw);
            }
            catch {
                return { text: raw };
            }
        }
        catch (err) {
            return {
                error: true,
                message: `Tool ${toolName} failed: ${err.message}`,
            };
        }
    };
}
/**
 * Convert a single MCP tool definition into an OpenClaw ToolDefinition.
 */
function mcpToolToOpenClaw(mcpTool, call) {
    return {
        name: mcpTool.name,
        description: mcpTool.description ?? `NeuralMemory tool: ${mcpTool.name}`,
        parameters: toSafeSchema(mcpTool.inputSchema),
        execute: (_id, args) => call(mcpTool.name, args),
    };
}
/**
 * Fetch all tools from the MCP server and convert them to OpenClaw format.
 * Must be called after MCP connection is established.
 */
export async function createToolsFromMcp(mcp) {
    const mcpTools = await mcp.listTools();
    const call = makeCallFn(mcp);
    return mcpTools.map((t) => mcpToolToOpenClaw(t, call));
}
/**
 * Tools registered synchronously at plugin load (OpenClaw freezes the tool
 * list after register(), so MCP `tools/list` discovery cannot add to it).
 *
 * This mirrors the neural-memory 4.64 **standard** tier — the tools a fresh
 * install exposes — minus the ones that are only useful in long-lived
 * sessions (nmem_session, nmem_eternal, nmem_situation, nmem_remember_batch).
 * Every other server tool stays callable by name through the MCP process.
 *
 * Keep names/params in sync with `src/neural_memory/mcp/tool_schemas.py`;
 * `tests/unit/test_openclaw_plugin_parity.py` fails when a name drifts.
 */
export const FALLBACK_TOOL_NAMES = [
    "nmem_remember",
    "nmem_recall",
    "nmem_context",
    "nmem_recap",
    "nmem_todo",
    "nmem_auto",
    "nmem_stats",
    "nmem_health",
];
const COMPACT_PROP = {
    type: "boolean",
    description: "Compact response (saves 60-80% tokens). Default: true",
};
const TOKEN_BUDGET_PROP = {
    type: "number",
    description: "Maximum tokens for the response",
};
export function createFallbackTools(mcp) {
    const call = makeCallFn(mcp);
    return [
        {
            name: "nmem_remember",
            description: "Store a memory in NeuralMemory. Use this to remember facts, decisions, " +
                "insights, todos, errors, and other information that should persist across sessions.",
            parameters: {
                type: "object",
                properties: {
                    content: { type: "string", description: "The content to remember" },
                    type: {
                        type: "string",
                        enum: [
                            "fact", "decision", "preference", "todo", "insight",
                            "context", "instruction", "error", "workflow", "reference",
                            "boundary",
                        ],
                        description: "Memory type (auto-detected if not specified)",
                    },
                    priority: { type: "number", description: "Priority 0-10 (5=normal, 10=critical)" },
                    tags: {
                        type: "array",
                        items: { type: "string" },
                        description: "Tags for categorization",
                    },
                    project: {
                        type: "string",
                        description: "Project to associate the memory with (\"*\" = all projects)",
                    },
                    tier: {
                        type: "string",
                        enum: ["hot", "warm", "cold"],
                        description: "Memory tier (default: warm)",
                    },
                    ephemeral: {
                        type: "boolean",
                        description: "Scratch note: auto-expires and is never synced",
                    },
                    expires_days: { type: "number", description: "Expire the memory after N days" },
                    compact: COMPACT_PROP,
                    token_budget: TOKEN_BUDGET_PROP,
                },
                required: ["content"],
                additionalProperties: false,
            },
            execute: (_id, args) => call("nmem_remember", args),
        },
        {
            name: "nmem_recall",
            description: "Query memories from NeuralMemory. Use this to recall past information, " +
                "decisions, patterns, or context relevant to the current task.",
            parameters: {
                type: "object",
                properties: {
                    query: { type: "string", description: "The query to search memories" },
                    depth: { type: "number", description: "Search depth: 0=instant, 1=context, 2=habit, 3=deep" },
                    max_tokens: { type: "number", description: "Maximum tokens in response (default: 500)" },
                    min_confidence: { type: "number", description: "Minimum confidence 0.0-1.0" },
                    min_trust: {
                        type: "number",
                        description: "Only memories with trust_score >= this value (unscored are kept)",
                    },
                    tier: {
                        type: "string",
                        enum: ["hot", "warm", "cold"],
                        description: "Only return memories in this tier",
                    },
                    tags: {
                        type: "array",
                        items: { type: "string" },
                        description: "Only return memories with these tags",
                    },
                    project: {
                        type: "string",
                        description: "Project scope (default: current project; \"*\" = all projects)",
                    },
                    mode: {
                        type: "string",
                        enum: ["associative", "exact"],
                        description: "associative (default) or exact (raw per-memory content)",
                    },
                    compact: COMPACT_PROP,
                },
                required: ["query"],
                additionalProperties: false,
            },
            execute: (_id, args) => call("nmem_recall", args),
        },
        {
            name: "nmem_context",
            description: "Get recent context from NeuralMemory.",
            parameters: {
                type: "object",
                properties: {
                    limit: { type: "number", description: "Number of recent memories (default: 10)" },
                    project: { type: "string", description: "Project scope (\"*\" = all projects)" },
                    fresh_only: { type: "boolean", description: "Only recent (non-stale) memories" },
                    compact: COMPACT_PROP,
                    token_budget: TOKEN_BUDGET_PROP,
                },
                additionalProperties: false,
            },
            execute: (_id, args) => call("nmem_context", args),
        },
        {
            name: "nmem_recap",
            description: "Session-start recap: reload saved context (level 1-3) or a specific topic.",
            parameters: {
                type: "object",
                properties: {
                    level: { type: "number", description: "Detail level 1-3 (default: 1)" },
                    topic: { type: "string", description: "Recap a specific topic instead of the session" },
                    compact: COMPACT_PROP,
                    token_budget: TOKEN_BUDGET_PROP,
                },
                additionalProperties: false,
            },
            execute: (_id, args) => call("nmem_recap", args),
        },
        {
            name: "nmem_todo",
            description: "Add a TODO memory (auto-expires in 30 days).",
            parameters: {
                type: "object",
                properties: {
                    task: { type: "string", description: "The task to remember" },
                    priority: { type: "number", description: "Priority 0-10 (default: 5)" },
                    compact: COMPACT_PROP,
                    token_budget: TOKEN_BUDGET_PROP,
                },
                required: ["task"],
                additionalProperties: false,
            },
            execute: (_id, args) => call("nmem_todo", args),
        },
        {
            name: "nmem_auto",
            description: "Auto-capture memories from text (decisions, errors, facts, preferences). " +
                "Use action=\"process\" with a brief session summary at the end of a session.",
            parameters: {
                type: "object",
                properties: {
                    action: {
                        type: "string",
                        enum: ["status", "enable", "disable", "analyze", "process", "flush"],
                        description: "What to do (process = analyze + save)",
                    },
                    text: { type: "string", description: "Text to analyze/process" },
                    save: { type: "boolean", description: "Save detected memories (for action=analyze)" },
                    compact: COMPACT_PROP,
                    token_budget: TOKEN_BUDGET_PROP,
                },
                required: ["action"],
                additionalProperties: false,
            },
            execute: (_id, args) => call("nmem_auto", args),
        },
        {
            name: "nmem_stats",
            description: "Get brain statistics including memory counts and freshness.",
            parameters: { type: "object", properties: {}, additionalProperties: false },
            execute: (_id, args) => call("nmem_stats", args),
        },
        {
            name: "nmem_health",
            description: "Get brain health diagnostics including grade and recommendations.",
            parameters: { type: "object", properties: {}, additionalProperties: false },
            execute: (_id, args) => call("nmem_health", args),
        },
    ];
}
/**
 * Create backward-compatible shim tools that map legacy OpenClaw memory-core
 * tool names to NeuralMemory equivalents.
 *
 * This prevents "allowList contains unknown entries (memory_search, memory_get)"
 * warnings when NM occupies the `memory` plugin slot, which removes the built-in
 * memory-core tools but leaves the tools.profile allowList referencing them.
 */
export function createCompatibilityTools(mcp) {
    const call = makeCallFn(mcp);
    return [
        {
            name: "memory_search",
            description: "Search memories (legacy alias for nmem_recall). " +
                "Prefer nmem_recall for full NeuralMemory features.",
            parameters: {
                type: "object",
                properties: {
                    query: { type: "string", description: "The search query" },
                },
                required: ["query"],
                additionalProperties: false,
            },
            execute: (_id, args) => call("nmem_recall", { query: args.query, depth: 1 }),
        },
        {
            name: "memory_get",
            description: "Get a memory by ID (legacy alias for nmem_recall). " +
                "Prefer nmem_recall for full NeuralMemory features.",
            parameters: {
                type: "object",
                properties: {
                    id: { type: "string", description: "Memory identifier or query" },
                },
                required: ["id"],
                additionalProperties: false,
            },
            execute: (_id, args) => call("nmem_recall", { query: String(args.id), depth: 0 }),
        },
    ];
}
//# sourceMappingURL=tools.js.map