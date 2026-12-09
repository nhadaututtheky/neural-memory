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
import type { NeuralMemoryMcpClient } from "./mcp-client.js";
type JsonSchema = {
    readonly type: "object";
    readonly properties: Record<string, unknown>;
    readonly required?: readonly string[];
    readonly additionalProperties?: boolean;
};
export type ToolDefinition = {
    readonly name: string;
    readonly description: string;
    readonly parameters: JsonSchema;
    readonly execute: (id: string, args: Record<string, unknown>) => Promise<unknown>;
};
/**
 * Fetch all tools from the MCP server and convert them to OpenClaw format.
 * Must be called after MCP connection is established.
 */
export declare function createToolsFromMcp(mcp: NeuralMemoryMcpClient): Promise<ToolDefinition[]>;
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
export declare const FALLBACK_TOOL_NAMES: readonly ["nmem_remember", "nmem_recall", "nmem_context", "nmem_recap", "nmem_todo", "nmem_auto", "nmem_stats", "nmem_health"];
export declare function createFallbackTools(mcp: NeuralMemoryMcpClient): ToolDefinition[];
/**
 * Create backward-compatible shim tools that map legacy OpenClaw memory-core
 * tool names to NeuralMemory equivalents.
 *
 * This prevents "allowList contains unknown entries (memory_search, memory_get)"
 * warnings when NM occupies the `memory` plugin slot, which removes the built-in
 * memory-core tools but leaves the tools.profile allowList referencing them.
 */
export declare function createCompatibilityTools(mcp: NeuralMemoryMcpClient): ToolDefinition[];
export {};
