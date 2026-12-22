"""MCP server implementation for NeuralMemory.

Exposes NeuralMemory as tools via Model Context Protocol (MCP),
allowing Claude Code, Cursor, AntiGravity and other MCP clients to
store and recall memories.

All tools share the same SQLite database at ~/.neuralmemory/brains/<brain>.db
This enables seamless memory sharing between different AI tools.

Usage:
    # Run directly
    python -m neural_memory.mcp

    # Or add to Claude Code via CLI:
    claude mcp add --scope user neural-memory -- nmem-mcp

    # Or set NEURALMEMORY_BRAIN to use a specific brain:
    NEURALMEMORY_BRAIN=myproject python -m neural_memory.mcp
"""

from __future__ import annotations

import asyncio
import json
import logging
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any

from neural_memory import __version__
from neural_memory.engine.hooks import HookRegistry
from neural_memory.engine.scheduler import SchedulerCore
from neural_memory.mcp.alert_handler import AlertHandler
from neural_memory.mcp.auto_handler import AutoHandler
from neural_memory.mcp.cache_handler import CacheHandler
from neural_memory.mcp.cognitive_handler import CognitiveHandler
from neural_memory.mcp.conflict_handler import ConflictHandler
from neural_memory.mcp.connection_handler import ConnectionHandler
from neural_memory.mcp.db_train_handler import DBTrainHandler
from neural_memory.mcp.drift_handler import DriftHandler
from neural_memory.mcp.eternal_handler import EternalHandler
from neural_memory.mcp.expiry_cleanup_handler import ExpiryCleanupHandler
from neural_memory.mcp.goal_handler import GoalHandler
from neural_memory.mcp.index_handler import IndexHandler
from neural_memory.mcp.maintenance_handler import MaintenanceHandler
from neural_memory.mcp.mem0_sync_handler import Mem0SyncHandler
from neural_memory.mcp.milestone_handler import MilestoneHandler
from neural_memory.mcp.narrative_handler import NarrativeHandler
from neural_memory.mcp.onboarding_handler import OnboardingHandler
from neural_memory.mcp.prompt import get_mcp_instructions, get_system_prompt
from neural_memory.mcp.reflex_handler import ReflexHandler
from neural_memory.mcp.review_handler import ReviewHandler
from neural_memory.mcp.scheduled_consolidation_handler import ScheduledConsolidationHandler
from neural_memory.mcp.session_handler import SessionHandler
from neural_memory.mcp.surface_handler import SurfaceHandler
from neural_memory.mcp.sync_handler import SyncToolHandler
from neural_memory.mcp.telegram_handler import TelegramHandler
from neural_memory.mcp.tool_handlers import ToolHandler
from neural_memory.mcp.tool_schemas import get_tool_schemas_for_tier
from neural_memory.mcp.train_handler import TrainHandler
from neural_memory.mcp.version_check_handler import VersionCheckHandler
from neural_memory.mcp.visualize_handler import VisualizeHandler
from neural_memory.mcp.watch_handler import WatchHandler
from neural_memory.unified_config import get_config, get_shared_storage

if TYPE_CHECKING:
    from neural_memory.storage.base import NeuralStorage
    from neural_memory.unified_config import UnifiedConfig

logger = logging.getLogger(__name__)


def _sanitize_surrogates(obj: Any) -> Any:
    """Remove lone surrogate characters from strings in tool arguments.

    On Windows, stdio pipes can introduce surrogate characters (U+D800-U+DFFF)
    that cause UnicodeEncodeError when passed to UTF-8 encoders or SQLite.
    """
    if isinstance(obj, str):
        return obj.encode("utf-8", errors="surrogatepass").decode("utf-8", errors="replace")
    if isinstance(obj, dict):
        return {k: _sanitize_surrogates(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_sanitize_surrogates(item) for item in obj]
    return obj


class MCPServer(
    ToolHandler,
    SessionHandler,
    EternalHandler,
    AutoHandler,
    IndexHandler,
    ConflictHandler,
    TrainHandler,
    DBTrainHandler,
    MaintenanceHandler,
    AlertHandler,
    ReviewHandler,
    NarrativeHandler,
    VisualizeHandler,
    WatchHandler,
    ConnectionHandler,
    CognitiveHandler,
    Mem0SyncHandler,
    OnboardingHandler,
    ExpiryCleanupHandler,
    ScheduledConsolidationHandler,
    VersionCheckHandler,
    SurfaceHandler,
    SyncToolHandler,
    TelegramHandler,
    DriftHandler,
    MilestoneHandler,
    GoalHandler,
    ReflexHandler,
    CacheHandler,
):
    """MCP server that exposes NeuralMemory tools.

    Uses shared SQLite storage for cross-tool memory sharing.
    Configuration from ~/.neuralmemory/config.toml

    Handler mixins:
        SessionHandler      — _session, _get_active_session
        EternalHandler      — _eternal, _recap, _fire_eternal_trigger
        AutoHandler         — _auto, _passive_capture, _save_detected_memories
        IndexHandler        — _index, _import
        ConflictHandler     — _conflicts (list, resolve, check)
        TrainHandler        — _train (train docs into brain, status)
        DBTrainHandler      — _train_db (train DB schema into brain, status)
        MaintenanceHandler  — _check_maintenance, health pulse
        AlertHandler        — _alerts, persistent alert lifecycle
        ReviewHandler       — _review, spaced repetition queue/mark/schedule/stats
        NarrativeHandler    — _narrative, timeline/topic/causal narratives
        ConnectionHandler   — _explain, shortest-path connection explanation
        CognitiveHandler    — _hypothesize, _evidence, _predict, _verify, _cognitive, _gaps, _schema
        Mem0SyncHandler     — maybe_start_mem0_sync, background auto-sync
        OnboardingHandler   — _check_onboarding, fresh-brain guidance
        ExpiryCleanupHandler — _maybe_run_expiry_cleanup, auto-delete expired
        ScheduledConsolidationHandler — periodic background consolidation
        VersionCheckHandler  — background PyPI version check + update hints
        SyncToolHandler      — _sync, _sync_status, _sync_config (multi-device sync)
        TelegramHandler      — _telegram_backup (send brain to Telegram)
        SurfaceHandler       — _surface (knowledge surface generate/show)
        DriftHandler         — _drift (semantic drift detection + resolution)
        MilestoneHandler     — _milestone (growth milestones + reports)
    """

    def __init__(self) -> None:
        self.config: UnifiedConfig = get_config()
        self._storage: NeuralStorage | None = None
        self._eternal_ctx = None
        self.hooks: HookRegistry = HookRegistry()
        self._surface_text: str = ""
        self._surface_brain: str = ""
        self._agent_id: str = ""
        self._scheduler: SchedulerCore | None = None

    async def get_storage(self) -> NeuralStorage:
        """Get or create shared storage instance.

        Re-reads ``current_brain`` from disk on each call so that
        brain switches made by the CLI are picked up without
        restarting the MCP server.
        """
        # get_shared_storage() handles brain-change detection internally
        # and returns the correct (possibly cached) storage instance.
        self._storage = await get_shared_storage()

        # Reload surface if brain changed
        current_brain = self.config.current_brain or "default"
        if current_brain != self._surface_brain:
            self.load_surface(current_brain)

        return self._storage

    def load_surface(self, brain_name: str = "") -> str:
        """Load the Knowledge Surface for the current brain.

        Caches the result — only re-reads from disk when brain changes.

        Args:
            brain_name: Brain to load surface for. If empty, uses current brain.

        Returns:
            Surface text (empty string if not found).
        """
        if not brain_name:
            brain_name = self.config.current_brain or "default"

        # Cache hit: same brain, already loaded
        if brain_name == self._surface_brain and self._surface_text:
            return self._surface_text

        from neural_memory.surface.resolver import load_surface_text

        text = load_surface_text(brain_name)
        self._surface_text = text or ""
        self._surface_brain = brain_name
        return self._surface_text

    async def start_scheduler(self) -> None:
        """Build and start the unified scheduler with all background tasks."""
        from neural_memory.engine.scheduler_factory import build_scheduler

        maint = self.config.maintenance

        # Collect task implementations from handler mixins
        tasks: dict[str, Any] = {}

        # INTERVAL tasks — existing handler methods wrapped as standalone coroutines
        # _run_scheduled_consolidation(cfg) needs MaintenanceConfig; the scheduler
        # calls fn() with no args, so bind cfg via closure.
        if hasattr(self, "_run_scheduled_consolidation"):
            tasks["consolidation"] = lambda: self._run_scheduled_consolidation(maint)
        if hasattr(self, "_check_latest_version"):
            tasks["version_check"] = self._check_latest_version

        # EVENT tasks
        if hasattr(self, "run_session_end_consolidation"):
            tasks["session_end"] = self.run_session_end_consolidation

        # Enrichment outbox worker (Phase 5) — durable post-ack jobs
        async def _run_enrichment() -> None:
            try:
                storage = await self.get_storage()
                if not hasattr(storage, "claim_enrichment_jobs"):
                    return
                from neural_memory.engine.enrichment_worker import process_enrichment_batch

                provider = None
                try:
                    brain_id = getattr(storage, "brain_id", None) or getattr(
                        storage, "_current_brain_id", None
                    )
                    if brain_id:
                        brain = await storage.get_brain(str(brain_id))
                        if brain and getattr(brain.config, "embedding_enabled", False):
                            from neural_memory.engine.semantic_discovery import _create_provider

                            provider = _create_provider(brain.config)
                except Exception:
                    provider = None
                await process_enrichment_batch(
                    storage,
                    limit=50,
                    embedding_provider=provider,
                    worker_id="mcp-scheduler",
                )
            except Exception as e:
                logger.debug("Enrichment worker tick failed: %s", e)

        tasks["enrichment"] = _run_enrichment

        # Event-driven micro-GC (Phase 6): opt-in, capped, archive-only.
        tasks["micro_gc"] = lambda: self._run_micro_gc(maint)

        self._scheduler = build_scheduler(tasks=tasks, config=maint)
        await self._scheduler.start()

        # Warm-start: load activation cache for faster first recall
        if hasattr(self, "load_activation_cache"):
            try:
                await self.load_activation_cache()
            except Exception as e:
                logger.debug("Activation cache load skipped: %s", e)

    async def stop_scheduler(self) -> None:
        """Stop the unified scheduler and all background tasks."""
        # Save activation cache before stopping (warm-start for next session)
        if hasattr(self, "save_activation_cache"):
            try:
                await self.save_activation_cache()
            except Exception as e:
                logger.debug("Activation cache save skipped: %s", e)

        if self._scheduler is not None:
            # Fire session_end event before stopping
            await self._scheduler.trigger("session_end")
            # Release enrichment leases so pending work is claimable next start
            try:
                storage = await self.get_storage()
                if hasattr(storage, "release_enrichment_leases"):
                    await storage.release_enrichment_leases("mcp-scheduler")
            except Exception as e:
                logger.debug("Enrichment lease release skipped: %s", e)
            await self._scheduler.stop()

    def scheduler_tick(self) -> None:
        """Notify the scheduler of an operation (for OP_COUNTER tasks)."""
        if self._scheduler is not None:
            self._scheduler.tick()

    def get_resources(self) -> list[dict[str, Any]]:
        """Return list of available MCP resources."""
        return [
            {
                "uri": "neuralmemory://prompt/system",
                "name": "NeuralMemory System Prompt",
                "description": "Instructions for AI on when/how to use NeuralMemory",
                "mimeType": "text/plain",
            },
            {
                "uri": "neuralmemory://prompt/compact",
                "name": "NeuralMemory Compact Prompt",
                "description": "Short version of system prompt for limited context",
                "mimeType": "text/plain",
            },
        ]

    def get_resource_content(self, uri: str) -> str | None:
        """Get content for a specific resource URI."""
        if uri == "neuralmemory://prompt/system":
            return get_system_prompt(compact=False)
        elif uri == "neuralmemory://prompt/compact":
            return get_system_prompt(compact=True)
        return None

    def _include_parameters_alias(self, transport: str) -> bool:
        """Decide whether to emit the OpenAI-style ``parameters`` copy.

        ``auto`` (default) keeps it for Streamable HTTP, where OpenAI-compatible
        bridges attach, and drops it for stdio, where MCP-native clients read
        ``inputSchema`` and the duplicate only doubles the payload.
        """
        try:
            mode = self.config.tool_tier.parameters_alias
        except AttributeError:
            mode = "auto"
        if mode == "always":
            return True
        if mode == "never":
            return False
        return transport == "http"

    def get_tools(self, *, transport: str = "stdio") -> list[dict[str, Any]]:
        """Return list of available MCP tools, filtered by tier + plugin tools."""
        from neural_memory.plugins import get_plugin_tools

        tier = self.config.tool_tier.tier
        tools = get_tool_schemas_for_tier(
            tier, parameters_alias=self._include_parameters_alias(transport)
        )
        tools.extend(get_plugin_tools())
        return tools

    # Tools that modify brain state (need write access when ACL is enabled)
    _WRITE_TOOLS: frozenset[str] = frozenset(
        {
            "nmem_remember",
            "nmem_remember_batch",
            "nmem_edit",
            "nmem_forget",
            "nmem_consolidate",
            "nmem_gc",
            "nmem_pin",
            "nmem_reflex",
            "nmem_goal",
            "nmem_import",
            "nmem_train",
            "nmem_train_db",
            "nmem_lifecycle",
            "nmem_refine",
            "nmem_report_outcome",
            "nmem_tier",
            "nmem_boundaries",
            "nmem_milestone",
            "nmem_store",
            "nmem_evidence",
            "nmem_hypothesize",
            "nmem_predict",
            "nmem_verify",
            "nmem_schema",
            "nmem_provenance",
            "nmem_offload",
        }
    )

    async def call_tool(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        """Dispatch a tool call to the appropriate handler."""
        dispatch = {
            "nmem_remember": self._remember,
            "nmem_remember_batch": self._remember_batch,
            "nmem_recall": self._recall,
            "nmem_context": self._context,
            "nmem_todo": self._todo,
            "nmem_stats": self._stats,
            "nmem_auto": self._auto,
            "nmem_suggest": self._suggest,
            "nmem_session": self._session,
            "nmem_index": self._index,
            "nmem_import": self._import,
            "nmem_eternal": self._eternal,
            "nmem_recap": self._recap,
            "nmem_health": self._health,
            "nmem_evolution": self._evolution,
            "nmem_habits": self._habits,
            "nmem_version": self._version,
            "nmem_transplant": self._transplant,
            "nmem_conflicts": self._conflicts,
            "nmem_train": self._train,
            "nmem_train_db": self._train_db,
            "nmem_pin": self._pin,
            "nmem_alerts": self._alerts,
            "nmem_review": self._review,
            "nmem_narrative": self._narrative,
            "nmem_visualize": self._visualize,
            "nmem_watch": self._watch,
            "nmem_sync": self._sync,
            "nmem_sync_status": self._sync_status,
            "nmem_sync_config": self._sync_config,
            "nmem_telegram_backup": self._telegram_backup,
            "nmem_explain": self._explain,
            "nmem_hypothesize": self._hypothesize,
            "nmem_evidence": self._evidence,
            "nmem_predict": self._predict,
            "nmem_verify": self._verify,
            "nmem_cognitive": self._cognitive,
            "nmem_gaps": self._gaps,
            "nmem_schema": self._schema,
            "nmem_show": self._show,
            "nmem_source": self._source,
            "nmem_provenance": self._provenance,
            "nmem_edit": self._edit,
            "nmem_forget": self._forget,
            "nmem_consolidate": self._consolidate,
            "nmem_gc": self._gc,
            "nmem_drift": self._drift,
            "nmem_surface": self._surface,
            "nmem_tool_stats": self._tool_stats,
            "nmem_lifecycle": self._lifecycle,
            "nmem_refine": self._refine,
            "nmem_report_outcome": self._report_outcome,
            "nmem_budget": self._budget,
            "nmem_tier": self._tier,
            "nmem_boundaries": self._boundaries,
            "nmem_milestone": self._milestone,
            "nmem_store": self._store,
            "nmem_goal": self._goal,
            "nmem_causal": self._causal,
            "nmem_reflex": self._reflex,
            "nmem_cache": self._cache,
            "nmem_offload": self._offload,
            "nmem_inflate": self._inflate,
            "nmem_situation": self._situation,
        }
        handler = dispatch.get(name)
        if handler:
            # ACL enforcement (opt-in)
            try:
                from neural_memory.engine.brain_acl import (
                    AccessDeniedError,
                    require_read,
                    require_write,
                )
                from neural_memory.utils.config import get_config as get_app_config

                app_config = get_app_config()
                if app_config.enforce_brain_acl:
                    storage = await self.get_storage()
                    brain_id = getattr(storage, "_current_brain_id", None)
                    if brain_id:
                        brain = await storage.get_brain(brain_id)
                        if brain is not None:
                            user_id = self._agent_id or None
                            require_read(brain, user_id, enforce=True)
                            # Write tools need write access
                            if name in self._WRITE_TOOLS:
                                require_write(brain, user_id, enforce=True)
            except AccessDeniedError as e:
                return {"error": str(e)}
            except Exception:
                pass  # ACL check failure is non-blocking

            return await handler(arguments)

        # Check plugin-provided tools
        from neural_memory.plugins import get_plugin_tool_handler

        plugin_handler = get_plugin_tool_handler(name)
        if plugin_handler:
            return await plugin_handler(self, arguments)  # type: ignore[no-any-return]

        return {"error": f"Unknown tool: {name}"}


# ──────────────────── Tool event recording ────────────────────

# Tools that should NOT be recorded (meta/analytics tools → avoid recursion)
_SKIP_EVENT_TOOLS = frozenset({"nmem_tool_stats", "nmem_version", "nmem_stats"})


async def _record_tool_event(
    server: MCPServer,
    tool_name: str,
    tool_args: dict[str, Any],
    start_time: Any,
    *,
    success: bool,
) -> None:
    """Record a tool call event for analytics (fire-and-forget)."""
    if tool_name in _SKIP_EVENT_TOOLS:
        return

    from neural_memory.utils.timeutils import utcnow

    duration_ms = int((utcnow() - start_time).total_seconds() * 1000)

    # Build a short args summary (first 200 chars of key params)
    summary_parts: list[str] = []
    for key in ("query", "content", "action", "strategy", "topic"):
        val = tool_args.get(key)
        if val is not None:
            summary_parts.append(f"{key}={str(val)[:60]}")
    args_summary = ", ".join(summary_parts)[:200]

    try:
        storage = await server.get_storage()
        brain_name = server.config.current_brain
        brain = await storage.get_brain(brain_name)
        if not brain:
            return

        await storage.insert_tool_events(  # type: ignore[attr-defined]
            brain.id,
            [
                {
                    "tool_name": tool_name,
                    "server_name": "neural-memory",
                    "args_summary": args_summary,
                    "success": success,
                    "duration_ms": duration_ms,
                    "session_id": "",
                    "task_context": "",
                    "created_at": utcnow().isoformat(),
                }
            ],
        )
    except Exception:
        logger.debug("Failed to insert tool event for %s", tool_name, exc_info=True)


# ──────────────────── Module-level functions ────────────────────


def create_mcp_server() -> MCPServer:
    """Create an MCP server instance."""
    return MCPServer()


# MCP protocol revisions this server speaks, newest first. All of them share
# the initialize handshake and the tools/resources surface NeuralMemory uses.
SUPPORTED_PROTOCOL_VERSIONS: tuple[str, ...] = (
    "2025-11-25",
    "2025-06-18",
    "2025-03-26",
    "2024-11-05",
)
LATEST_PROTOCOL_VERSION = SUPPORTED_PROTOCOL_VERSIONS[0]


def negotiate_protocol_version(requested: Any) -> str:
    """Pick the protocol version for an ``initialize`` response.

    Per the MCP lifecycle spec: echo the client's version when we support it,
    otherwise answer with the latest version we support and let the client
    decide whether to continue.
    """
    if isinstance(requested, str) and requested in SUPPORTED_PROTOCOL_VERSIONS:
        return requested
    return LATEST_PROTOCOL_VERSION


async def handle_message(
    server: MCPServer, message: dict[str, Any], *, transport: str = "stdio"
) -> dict[str, Any]:
    """Handle a single MCP message.

    ``transport`` selects transport-specific schema shaping (see
    ``MCPServer.get_tools``). It does not change protocol behaviour.
    """
    method = message.get("method", "")
    msg_id = message.get("id")
    params = message.get("params", {})

    if method == "initialize":
        # Capture agent identity from MCP clientInfo
        client_info = params.get("clientInfo", {})
        server._agent_id = str(client_info.get("name", "")) or ""

        instructions = get_mcp_instructions()

        # Inject Knowledge Surface if available
        surface_text = server.load_surface()
        if surface_text:
            surface_text = _redact_text_output(server, surface_text)
            instructions = f"{instructions}\n\n## Knowledge Surface\n{surface_text}"

        return {
            "jsonrpc": "2.0",
            "id": msg_id,
            "result": {
                "protocolVersion": negotiate_protocol_version(params.get("protocolVersion")),
                "serverInfo": {"name": "neural-memory", "version": __version__},
                "capabilities": {"tools": {}, "resources": {}},
                "instructions": instructions,
            },
        }

    elif method == "server/discover":
        # MCP 2026-07-28 discovery probe. We advertise the stateful revisions
        # we implement so a newer client negotiates down to one of them.
        return {
            "jsonrpc": "2.0",
            "id": msg_id,
            "result": {
                "supportedVersions": list(SUPPORTED_PROTOCOL_VERSIONS),
                "serverInfo": {"name": "neural-memory", "version": __version__},
                "capabilities": {"tools": {}, "resources": {}},
                "instructions": get_mcp_instructions(),
            },
        }

    elif method == "ping":
        return {"jsonrpc": "2.0", "id": msg_id, "result": {}}

    elif method == "tools/list":
        return {
            "jsonrpc": "2.0",
            "id": msg_id,
            "result": {"tools": server.get_tools(transport=transport)},
        }

    elif method == "resources/list":
        return {"jsonrpc": "2.0", "id": msg_id, "result": {"resources": server.get_resources()}}

    elif method == "resources/read":
        uri = params.get("uri", "")
        content = server.get_resource_content(uri)
        if content is not None:
            content = _redact_text_output(server, content)
        if content is None:
            return {
                "jsonrpc": "2.0",
                "id": msg_id,
                "error": {"code": -32002, "message": f"Resource not found: {uri}"},
            }
        return {
            "jsonrpc": "2.0",
            "id": msg_id,
            "result": {"contents": [{"uri": uri, "mimeType": "text/plain", "text": content}]},
        }

    elif method == "tools/call":
        tool_name = params.get("name", "")
        raw_args = params.get("arguments", {})
        # Some MCP clients (e.g. OpenClaw) pass arguments as a JSON string
        # instead of a parsed dict. Parse it gracefully.
        if isinstance(raw_args, str):
            try:
                raw_args = json.loads(raw_args)
            except (json.JSONDecodeError, TypeError):
                raw_args = {"content": raw_args}
        tool_args = _sanitize_surrogates(raw_args)

        # Check compact mode before passing args to tool (pops 'compact' key)
        from neural_memory.mcp.response_compactor import (
            apply_token_budget,
            compact_response,
            needs_auto_compact,
            should_compact,
            strip_response_hints,
        )

        use_compact = should_compact(tool_args=tool_args, config=server.config.response)
        token_budget = tool_args.pop("token_budget", None)

        from neural_memory.utils.timeutils import utcnow

        t0 = utcnow()
        success = True
        try:
            result = await _call_tool_with_retry(
                server,
                tool_name,
                tool_args,
                timeout=_TOOL_CALL_TIMEOUT,
            )

            # Apply compact mode: explicit, global config, or auto-detect
            resp_config = server.config.response
            if isinstance(result, dict):
                if use_compact:
                    result = compact_response(result, resp_config)
                elif needs_auto_compact(result, resp_config.auto_compact_threshold):
                    logger.debug("Auto-compact: %s exceeded threshold", tool_name)
                    result = compact_response(result, resp_config)
                else:
                    result = strip_response_hints(result, resp_config)

                # Apply token budget if requested
                if token_budget is not None:
                    result = apply_token_budget(result, int(token_budget))

                # Check if tool returned an error
                if result.get("error"):
                    success = False

                # Mask secrets before anything leaves the server (and before
                # post-tool capture sees the text).
                result = _redact_tool_output(server, tool_name, result)

            result_text = json.dumps(result)

            # Post-tool passive capture (fire-and-forget, never blocks response)
            try:
                await server._post_tool_capture(tool_name, tool_args, result_text)
            except Exception:
                logger.debug("Post-tool passive capture failed", exc_info=True)

            # Record tool event for analytics (fire-and-forget)
            try:
                await _record_tool_event(server, tool_name, tool_args, t0, success=success)
            except Exception:
                logger.debug("Tool event recording failed", exc_info=True)

            return {
                "jsonrpc": "2.0",
                "id": msg_id,
                "result": {"content": [{"type": "text", "text": result_text}]},
            }
        except TimeoutError:
            try:
                await _record_tool_event(server, tool_name, tool_args, t0, success=False)
            except Exception:
                logger.debug("Tool event recording failed", exc_info=True)
            return {
                "jsonrpc": "2.0",
                "id": msg_id,
                "error": {
                    "code": -32000,
                    "message": f"Tool '{tool_name}' timed out after {_TOOL_CALL_TIMEOUT}s",
                },
            }
        except Exception:
            logger.error("Tool '%s' raised an exception", tool_name, exc_info=True)
            try:
                await _record_tool_event(server, tool_name, tool_args, t0, success=False)
            except Exception:
                logger.debug("Tool event recording failed", exc_info=True)
            return {
                "jsonrpc": "2.0",
                "id": msg_id,
                "error": {"code": -32000, "message": f"Tool '{tool_name}' failed unexpectedly"},
            }

    elif method == "notifications/initialized" or (method and method.startswith("notifications/")):
        return None  # type: ignore[return-value]

    else:
        if msg_id is None:
            return None  # type: ignore[return-value]
        return {
            "jsonrpc": "2.0",
            "id": msg_id,
            "error": {"code": -32601, "message": f"Method not found: {method}"},
        }


_TOOL_CALL_TIMEOUT = 30.0  # seconds
_MAX_MESSAGE_SIZE = 10 * 1024 * 1024  # 10 MB
_DB_LOCKED_MAX_RETRIES = 3
_DB_LOCKED_BASE_DELAY = 0.5  # seconds


# Tools whose output is config/sync plumbing rather than memory content.
# Their payloads may be round-tripped (export/import), so they are not masked.
_REDACT_EXEMPT_TOOLS: frozenset[str] = frozenset(
    {
        "nmem_sync",
        "nmem_sync_config",
        "nmem_sync_status",
        "nmem_telegram_backup",
        "nmem_import",
    }
)


def _output_redaction_severity(server: Any) -> int | None:
    """Return the min severity to mask on output, or None when disabled."""
    safety = getattr(getattr(server, "config", None), "safety", None)
    if safety is not None and getattr(safety, "redact_output", True) is False:
        return None
    try:
        return int(getattr(safety, "auto_redact_min_severity", 3))
    except (TypeError, ValueError):
        return 3


def _redact_text_output(server: Any, text: str) -> str:
    """Mask secrets in plain text that is sent to the client (surface, resources)."""
    min_severity = _output_redaction_severity(server)
    if min_severity is None or not isinstance(text, str):
        return text
    try:
        from neural_memory.safety.sensitive import redact_text

        return redact_text(text, min_severity=min_severity)
    except Exception:
        logger.debug("Text output redaction failed", exc_info=True)
        return text


def _redact_tool_output(server: Any, tool_name: str, result: dict[str, Any]) -> dict[str, Any]:
    """Mask stored secrets in a tool result before it reaches the agent.

    Encode-time redaction only protects memories stored after a pattern
    existed, via paths that call it. Masking on the way out closes the gap for
    older memories and every read tool (recall, context, recap, show, ...).
    Disable with ``[safety] redact_output = false``.
    """
    if tool_name in _REDACT_EXEMPT_TOOLS:
        return result
    min_severity = _output_redaction_severity(server)
    if min_severity is None:
        return result
    try:
        from neural_memory.safety.sensitive import redact_payload

        redacted = redact_payload(result, min_severity=min_severity)
    except Exception:
        logger.debug("Output redaction failed for %s", tool_name, exc_info=True)
        return result
    return redacted if isinstance(redacted, dict) else result


async def _call_tool_with_retry(
    server: MCPServer,
    tool_name: str,
    tool_args: dict[str, Any],
    *,
    timeout: float,
) -> dict[str, Any]:
    """Call a tool with retry on SQLite 'database is locked' errors.

    Multi-process access (MCP + ``nmem serve``) can cause transient lock
    contention even with WAL mode and a 30-second busy_timeout.  This
    wrapper retries up to 3 times with exponential back-off so callers
    see a successful result rather than ``-32000``.
    """
    import sqlite3

    last_exc: Exception | None = None
    for attempt in range(_DB_LOCKED_MAX_RETRIES):
        try:
            return await asyncio.wait_for(
                server.call_tool(tool_name, tool_args),
                timeout=timeout,
            )
        except sqlite3.OperationalError as exc:
            if "locked" not in str(exc).lower():
                raise
            last_exc = exc
            delay = _DB_LOCKED_BASE_DELAY * (2**attempt)
            logger.warning(
                "DB locked on '%s' (attempt %d/%d), retrying in %.1fs",
                tool_name,
                attempt + 1,
                _DB_LOCKED_MAX_RETRIES,
                delay,
            )
            await asyncio.sleep(delay)
        except Exception:
            raise

    # Exhausted retries — re-raise the last locked error
    assert last_exc is not None
    raise last_exc


def _running_under_plugin() -> bool:
    """Detect whether this MCP server was launched from a Claude Code plugin.

    Plugins ship their own ``.claude-plugin/hooks/hooks.json`` that Claude Code
    loads directly — so the MCP server must NOT also write hooks into
    ``~/.claude/settings.json``, or every hook fires twice (issue #169).

    Heuristic: the Claude Code plugin cache lives at
    ``~/.claude/plugins/cache/<marketplace>/<plugin>/<version>/``. If a
    ``neural-memory`` plugin directory exists there, the plugin is installed
    and owns hook registration.
    """
    cache_root = Path.home() / ".claude" / "plugins" / "cache"
    if not cache_root.is_dir():
        return False
    try:
        for marketplace_dir in cache_root.iterdir():
            plugin_dir = marketplace_dir / "neural-memory"
            if plugin_dir.is_dir():
                return True
    except OSError:
        return False
    return False


def _lazy_init() -> None:
    """Run first-time setup if NeuralMemory has never been initialized.

    Safe to call on every MCP start — no-ops if config already exists.
    Only touches config/brain; never writes to stdout (reserved for JSON-RPC).

    Hook registration is intentionally skipped here. When installed via the
    Claude Code plugin, ``.claude-plugin/hooks/hooks.json`` is the canonical
    source; injecting into ``~/.claude/settings.json`` would duplicate every
    hook fire (issue #169). pip-only users should run ``nmem init`` which
    calls ``setup_hooks_claude()`` explicitly.
    """
    from neural_memory.unified_config import get_neuralmemory_dir

    data_dir = get_neuralmemory_dir()
    config_path = data_dir / "config.toml"
    if config_path.exists():
        return  # Already initialized — fast path, no heavy imports

    # Only import cli.setup when first-time init is actually needed
    from neural_memory.cli.setup import setup_brain, setup_config, setup_hooks_claude

    try:
        setup_config(data_dir)
        setup_brain(data_dir)
        if _running_under_plugin():
            logger.info(
                "NeuralMemory: first-time auto-init complete (plugin detected, "
                "skipping hook injection — plugin hooks.json owns registration)"
            )
        else:
            hook_status = setup_hooks_claude()
            logger.info("NeuralMemory: first-time auto-init complete (hook: %s)", hook_status)
    except Exception:
        logger.debug("NeuralMemory: auto-init failed (non-critical)", exc_info=True)


def _check_sandbox_or_exit() -> None:
    """Probe aiosqlite once; if broken, write a diagnostic and exit (2).

    The MCP server cannot speak the protocol if storage hangs on first
    use — clients then time out without ever seeing an error. We detect
    the sandbox case (issue #151) before any handler is registered and
    surface a single stderr line so MCP clients log the real reason.
    """
    from neural_memory.utils.sandbox import SANDBOX_HINT, probe_aiosqlite_compat

    result = probe_aiosqlite_compat()
    if result.ok:
        return

    print(
        f"neural-memory MCP server cannot start: {result.detail}",
        file=sys.stderr,
        flush=True,
    )
    for line in SANDBOX_HINT.splitlines():
        print(line, file=sys.stderr, flush=True)
    sys.exit(2)


async def run_mcp_server() -> None:
    """Run the MCP server over stdio."""
    _check_sandbox_or_exit()
    _lazy_init()

    server = create_mcp_server()

    # Start background Mem0 auto-sync if configured
    try:
        await server.maybe_start_mem0_sync()
    except Exception:
        logger.debug("Mem0 auto-sync startup failed (non-critical)", exc_info=True)

    # Start unified scheduler (consolidation, version check, session_end, etc.)
    try:
        await server.start_scheduler()
    except Exception:
        logger.debug("Unified scheduler startup failed, falling back", exc_info=True)
        # Fallback: start tasks individually (backward compat)
        try:
            await server.maybe_start_scheduled_consolidation()
        except Exception:
            logger.debug("Scheduled consolidation startup failed", exc_info=True)
        try:
            await server.maybe_start_version_check()
        except Exception:
            logger.debug("Version check startup failed", exc_info=True)

    try:
        while True:
            try:
                line = await asyncio.get_running_loop().run_in_executor(None, sys.stdin.readline)
                if not line:
                    break

                line = line.strip()
                if not line:
                    continue

                if len(line) > _MAX_MESSAGE_SIZE:
                    error_resp = {
                        "jsonrpc": "2.0",
                        "id": None,
                        "error": {"code": -32000, "message": "Message too large"},
                    }
                    print(json.dumps(error_resp), flush=True)
                    continue

                message = json.loads(line)
                response = await handle_message(server, message)

                if response is not None:
                    print(json.dumps(response), flush=True)

            except json.JSONDecodeError:
                error_resp = {
                    "jsonrpc": "2.0",
                    "id": None,
                    "error": {"code": -32700, "message": "Parse error"},
                }
                print(json.dumps(error_resp), flush=True)
                continue
            except EOFError:
                break
            except KeyboardInterrupt:
                break
    finally:
        # Stop unified scheduler (fires session_end event, then cancels all)
        try:
            await server.stop_scheduler()
        except Exception:
            logger.debug("Scheduler shutdown failed, cleaning up manually", exc_info=True)
            # Fallback: manual cleanup
            try:
                await server.run_session_end_consolidation()
            except Exception:
                logger.debug("Session-end consolidation skipped", exc_info=True)

        # Cancel any remaining background tasks (Mem0, legacy handlers)
        server.cancel_mem0_sync()
        server.cancel_expiry_cleanup()
        server.cancel_scheduled_consolidation()
        server.cancel_version_check()

        # Close aiosqlite connection before event loop exits to prevent
        # "Event loop is closed" noise from the background thread.
        if server._storage is not None:
            await server._storage.close()


def main() -> None:
    """Entry point for the MCP server.

    Supports two transports:
        nmem-mcp              → stdio (default, 1 process per client)
        nmem-mcp --http       → HTTP (single shared server, multi-client)
        nmem-mcp --http 9000  → HTTP on custom port
    """
    import argparse

    parser = argparse.ArgumentParser(description="NeuralMemory MCP server")
    parser.add_argument(
        "--http",
        nargs="?",
        const=8765,
        type=int,
        metavar="PORT",
        help="Run HTTP transport on PORT (default: 8765) instead of stdio",
    )
    parser.add_argument(
        "--host",
        default="127.0.0.1",
        help="HTTP bind address (default: 127.0.0.1). Non-loopback hosts require a token.",
    )
    parser.add_argument(
        "--token",
        default=None,
        help="Bearer token HTTP clients must send (prefer the NMEM_MCP_TOKEN env var)",
    )
    parser.add_argument(
        "--allow-origin",
        action="append",
        default=[],
        metavar="ORIGIN",
        help="Extra browser Origin allowed to call the HTTP endpoint (repeatable)",
    )
    args = parser.parse_args()

    if args.http is not None:
        from neural_memory.mcp.http_transport import resolve_http_settings, run_http_server

        try:
            resolve_http_settings(args.host, args.token, args.allow_origin)
        except ValueError as exc:
            print(f"nmem-mcp: {exc}", file=sys.stderr)
            raise SystemExit(2) from exc

        # Probe before binding the socket so HTTP clients aren't left
        # connecting to a server that will hang on first storage call.
        _check_sandbox_or_exit()

        asyncio.run(
            run_http_server(
                port=args.http,
                host=args.host,
                token=args.token,
                allowed_origins=args.allow_origin,
            )
        )
    else:
        asyncio.run(run_mcp_server())
