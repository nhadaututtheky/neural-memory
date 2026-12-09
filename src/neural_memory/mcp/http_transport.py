"""Streamable HTTP transport for the NeuralMemory MCP server.

Allows multiple MCP clients (agents, sub-agents) to share a single
server process instead of each spawning its own stdio process.

Usage:
    nmem-mcp --http                    # default port 8765, 127.0.0.1 only
    nmem-mcp --http 9000               # custom port
    NMEM_MCP_TOKEN=... nmem-mcp --http --host 0.0.0.0   # remote, token required

Client configuration (Claude Code ~/.claude.json):
    {
        "mcpServers": {
            "neural-memory": {
                "type": "http",
                "url": "http://127.0.0.1:8765/mcp"
            }
        }
    }

Spec compliance (MCP Streamable HTTP, revisions 2025-03-26 … 2025-11-25):
    - Single ``/mcp`` endpoint; JSON-RPC requests are answered with
      ``application/json`` (no SSE stream is opened).
    - Notifications and client responses get ``202 Accepted`` with no body.
    - ``GET`` / ``DELETE`` return ``405`` — the server offers no standalone SSE
      stream and mints no ``Mcp-Session-Id`` (both optional in the spec, and
      both removed in the 2026-07-28 revision).
    - The ``Origin`` header is validated on every request (DNS-rebinding
      protection): loopback origins and ``--allow-origin`` values pass,
      anything else gets ``403``.
    - An unsupported ``MCP-Protocol-Version`` header gets ``400``.
    - Optional bearer-token auth (``--token`` / ``NMEM_MCP_TOKEN``) — required
      when binding to a non-loopback host.

Note: All clients share a single MCPServer instance. This means:
    - Session state (nmem_session) is shared — last writer wins
    - Passive capture rate limit (3/60s) is shared across all clients
    - Eternal context message counter is shared
    These are acceptable tradeoffs for multi-agent setups on the same
    brain, and match the behavior of sharing a single SQLite database.
"""

from __future__ import annotations

import hmac
import json
import logging
import os
from collections.abc import Iterable
from typing import TYPE_CHECKING, Any
from urllib.parse import urlsplit

if TYPE_CHECKING:
    from starlette.applications import Starlette
    from starlette.requests import Request
    from starlette.responses import Response

logger = logging.getLogger(__name__)

_MAX_MESSAGE_SIZE = 10 * 1024 * 1024  # 10 MB
_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})
TOKEN_ENV = "NMEM_MCP_TOKEN"  # noqa: S105 — env var name, not a secret
ALLOWED_ORIGINS_ENV = "NMEM_MCP_ALLOWED_ORIGINS"


def is_loopback_host(host: str) -> bool:
    """True for hosts that only accept connections from this machine."""
    return host.strip("[]").lower() in _LOOPBACK_HOSTS or host.startswith("127.")


def origin_allowed(origin: str | None, allowed_origins: Iterable[str] = ()) -> bool:
    """Validate an ``Origin`` header against loopback + the explicit allowlist.

    Requests without an ``Origin`` header (CLI agents, server-side clients)
    are allowed; browsers always send one, which is what DNS rebinding abuses.
    """
    if not origin:
        return True
    normalised = origin.rstrip("/").lower()
    if normalised in {o.rstrip("/").lower() for o in allowed_origins}:
        return True
    if normalised == "null":
        return False
    try:
        hostname = urlsplit(normalised).hostname or ""
    except ValueError:
        return False
    return is_loopback_host(hostname)


def _token_matches(header: str | None, token: str) -> bool:
    if not header or not header.lower().startswith("bearer "):
        return False
    supplied = header[7:].strip()
    return hmac.compare_digest(supplied.encode("utf-8"), token.encode("utf-8"))


def _error(code: int, message: str, status: int, headers: dict[str, str] | None = None) -> Response:
    from starlette.responses import JSONResponse

    return JSONResponse(
        {"jsonrpc": "2.0", "id": None, "error": {"code": code, "message": message}},
        status_code=status,
        headers=headers,
    )


def build_app(
    server: Any,
    *,
    token: str | None = None,
    allowed_origins: Iterable[str] = (),
) -> Starlette:
    """Build the Starlette app serving ``server`` over Streamable HTTP."""
    from starlette.applications import Starlette
    from starlette.responses import JSONResponse, Response
    from starlette.routing import Route

    from neural_memory.mcp.server import SUPPORTED_PROTOCOL_VERSIONS, handle_message

    origins = tuple(allowed_origins)

    async def mcp_endpoint(request: Request) -> Response:
        if not origin_allowed(request.headers.get("origin"), origins):
            return _error(-32000, "Forbidden origin", 403)

        if token and not _token_matches(request.headers.get("authorization"), token):
            return _error(
                -32001, "Unauthorized", 401, headers={"WWW-Authenticate": 'Bearer realm="nmem"'}
            )

        if request.method != "POST":
            # No standalone SSE stream and no sessions to DELETE.
            return Response(status_code=405, headers={"Allow": "POST"})

        version = request.headers.get("mcp-protocol-version")
        if version and version not in SUPPORTED_PROTOCOL_VERSIONS:
            return _error(-32600, f"Unsupported MCP-Protocol-Version: {version}", 400)

        body = await request.body()
        if len(body) > _MAX_MESSAGE_SIZE:
            return _error(-32000, "Message too large", 413)

        try:
            message = json.loads(body)
        except (json.JSONDecodeError, ValueError):
            return _error(-32700, "Parse error", 400)

        if not isinstance(message, dict):
            # JSON-RPC batching was removed from MCP in 2025-06-18.
            return _error(-32600, "Invalid request: expected a single JSON-RPC object", 400)

        if "method" not in message:
            # A JSON-RPC response from the client (e.g. to a server request).
            return Response(status_code=202)

        response = await handle_message(server, message, transport="http")
        if response is None:
            # Notification accepted — no body.
            return Response(status_code=202)
        return JSONResponse(response)

    async def health_endpoint(request: Request) -> Response:
        """Liveness probe plus transport info (no memory data)."""
        return JSONResponse(
            {
                "status": "ok",
                "server": "neural-memory-mcp",
                "transport": "streamable-http",
                "endpoint": "/mcp",
                "auth": "bearer" if token else "none",
            }
        )

    return Starlette(
        routes=[
            Route("/mcp", mcp_endpoint, methods=["GET", "POST", "DELETE"]),
            Route("/health", health_endpoint, methods=["GET"]),
        ],
    )


def resolve_http_settings(
    host: str,
    token: str | None,
    allowed_origins: Iterable[str] | None,
) -> tuple[str | None, tuple[str, ...]]:
    """Merge CLI values with env vars and enforce the remote-bind rule.

    Raises ``ValueError`` when binding to a non-loopback host without a token.
    """
    token = token or os.environ.get(TOKEN_ENV) or None
    origins = list(allowed_origins or [])
    env_origins = os.environ.get(ALLOWED_ORIGINS_ENV, "")
    origins += [o.strip() for o in env_origins.split(",") if o.strip()]
    if not is_loopback_host(host) and not token:
        raise ValueError(
            f"Refusing to bind {host} without auth. Set {TOKEN_ENV} (or --token) "
            "so remote clients must send 'Authorization: Bearer <token>'."
        )
    return token, tuple(origins)


async def run_http_server(
    port: int = 8765,
    host: str = "127.0.0.1",
    *,
    token: str | None = None,
    allowed_origins: Iterable[str] | None = None,
) -> None:
    """Start the MCP server with Streamable HTTP transport.

    Binds to 127.0.0.1 by default for security (no external access).
    Uses the same MCPServer and handle_message() as stdio transport.
    """
    from neural_memory.mcp.server import (
        _lazy_init,
        create_mcp_server,
    )

    token, origins = resolve_http_settings(host, token, allowed_origins)

    _lazy_init()
    server = create_mcp_server()

    # Start background tasks (same as stdio transport)
    try:
        await server.maybe_start_mem0_sync()
    except Exception:
        logger.debug("Mem0 auto-sync startup failed (non-critical)", exc_info=True)

    try:
        await server.maybe_start_scheduled_consolidation()
    except Exception:
        logger.debug("Scheduled consolidation startup failed", exc_info=True)

    try:
        await server.maybe_start_version_check()
    except Exception:
        logger.debug("Version check startup failed", exc_info=True)

    app = build_app(server, token=token, allowed_origins=origins)

    import uvicorn

    config = uvicorn.Config(
        app,
        host=host,
        port=port,
        log_level="info",
        access_log=False,
    )
    uv_server = uvicorn.Server(config)

    logger.info("NeuralMemory MCP HTTP transport on http://%s:%d/mcp", host, port)
    print(
        f"NeuralMemory MCP server (HTTP) listening on http://{host}:{port}/mcp"
        + (" (bearer token required)" if token else ""),
        flush=True,
    )

    try:
        await uv_server.serve()
    finally:
        server.cancel_mem0_sync()
        server.cancel_expiry_cleanup()
        server.cancel_scheduled_consolidation()
        server.cancel_version_check()

        if server._storage is not None:
            await server._storage.close()
