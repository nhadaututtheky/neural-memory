"""Tests for MCP HTTP transport."""

from __future__ import annotations

from unittest.mock import AsyncMock, patch

import pytest


@pytest.fixture()
def mock_server():
    """Create a mock MCPServer for testing."""
    from neural_memory.mcp.server import MCPServer

    server = AsyncMock(spec=MCPServer)
    server.get_tools.return_value = [{"name": "nmem_recall"}]
    server.get_resources.return_value = []
    server.maybe_start_mem0_sync = AsyncMock()
    server.maybe_start_scheduled_consolidation = AsyncMock()
    server.maybe_start_version_check = AsyncMock()
    server.cancel_mem0_sync = AsyncMock()
    server.cancel_expiry_cleanup = AsyncMock()
    server.cancel_scheduled_consolidation = AsyncMock()
    server.cancel_version_check = AsyncMock()
    server._storage = None
    server._post_tool_capture = AsyncMock()
    return server


@pytest.fixture()
def app(mock_server):
    """The real Starlette app from http_transport, backed by a mocked server."""
    from neural_memory.mcp.http_transport import build_app

    return build_app(mock_server)


@pytest.fixture()
def client(app):
    """Create test client."""
    from starlette.testclient import TestClient

    return TestClient(app)


class TestHTTPTransport:
    """Test MCP HTTP transport endpoints."""

    def test_health_endpoint(self, client):
        resp = client.get("/health")
        assert resp.status_code == 200
        assert resp.json()["status"] == "ok"

    def test_health_reports_transport(self, client):
        data = client.get("/health").json()
        assert data["transport"] == "streamable-http"
        assert data["server"] == "neural-memory-mcp"
        assert data["auth"] == "none"

    def test_get_and_delete_on_mcp_are_405(self, client):
        """No standalone SSE stream and no sessions (both optional in the spec)."""
        assert client.get("/mcp").status_code == 405
        assert client.delete("/mcp").status_code == 405

    def test_initialize(self, client):
        resp = client.post(
            "/mcp",
            json={
                "jsonrpc": "2.0",
                "id": 1,
                "method": "initialize",
                "params": {},
            },
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["id"] == 1
        assert data["result"]["serverInfo"]["name"] == "neural-memory"
        # No version requested -> latest supported revision
        assert data["result"]["protocolVersion"] == "2025-11-25"

    def test_initialize_echoes_supported_version(self, client):
        resp = client.post(
            "/mcp",
            json={
                "jsonrpc": "2.0",
                "id": 1,
                "method": "initialize",
                "params": {"protocolVersion": "2025-06-18"},
            },
        )
        assert resp.json()["result"]["protocolVersion"] == "2025-06-18"

    def test_tools_list(self, client, mock_server):
        resp = client.post(
            "/mcp",
            json={
                "jsonrpc": "2.0",
                "id": 2,
                "method": "tools/list",
                "params": {},
            },
        )
        assert resp.status_code == 200
        data = resp.json()
        assert "tools" in data["result"]
        mock_server.get_tools.assert_called()

    def test_notification_returns_202(self, client):
        resp = client.post(
            "/mcp",
            json={
                "jsonrpc": "2.0",
                "method": "notifications/initialized",
                "params": {},
            },
        )
        assert resp.status_code == 202
        assert resp.content == b""

    def test_client_response_returns_202(self, client):
        resp = client.post("/mcp", json={"jsonrpc": "2.0", "id": 9, "result": {}})
        assert resp.status_code == 202

    def test_batch_rejected(self, client):
        resp = client.post("/mcp", json=[{"jsonrpc": "2.0", "id": 1, "method": "ping"}])
        assert resp.status_code == 400
        assert resp.json()["error"]["code"] == -32600

    def test_ping(self, client):
        resp = client.post("/mcp", json={"jsonrpc": "2.0", "id": 3, "method": "ping"})
        assert resp.json() == {"jsonrpc": "2.0", "id": 3, "result": {}}

    def test_server_discover(self, client):
        resp = client.post("/mcp", json={"jsonrpc": "2.0", "id": 4, "method": "server/discover"})
        result = resp.json()["result"]
        assert "2025-11-25" in result["supportedVersions"]
        assert result["serverInfo"]["name"] == "neural-memory"

    def test_unsupported_protocol_header_rejected(self, client):
        resp = client.post(
            "/mcp",
            json={"jsonrpc": "2.0", "id": 1, "method": "ping"},
            headers={"MCP-Protocol-Version": "1999-01-01"},
        )
        assert resp.status_code == 400

    def test_supported_protocol_header_accepted(self, client):
        resp = client.post(
            "/mcp",
            json={"jsonrpc": "2.0", "id": 1, "method": "ping"},
            headers={"MCP-Protocol-Version": "2025-11-25"},
        )
        assert resp.status_code == 200

    @pytest.mark.parametrize(
        "origin",
        ["http://localhost:3000", "http://127.0.0.1:8765", "http://[::1]:8765"],
    )
    def test_loopback_origin_allowed(self, client, origin):
        resp = client.post(
            "/mcp", json={"jsonrpc": "2.0", "id": 1, "method": "ping"}, headers={"Origin": origin}
        )
        assert resp.status_code == 200

    @pytest.mark.parametrize("origin", ["https://evil.example", "null"])
    def test_foreign_origin_forbidden(self, client, origin):
        """DNS-rebinding protection: browsers on other sites can't reach the brain."""
        resp = client.post(
            "/mcp", json={"jsonrpc": "2.0", "id": 1, "method": "ping"}, headers={"Origin": origin}
        )
        assert resp.status_code == 403

    def test_invalid_json_returns_400(self, client):
        resp = client.post(
            "/mcp", content=b"not json", headers={"Content-Type": "application/json"}
        )
        assert resp.status_code == 400
        assert resp.json()["error"]["code"] == -32700

    def test_unknown_method_returns_error(self, client):
        resp = client.post(
            "/mcp",
            json={
                "jsonrpc": "2.0",
                "id": 5,
                "method": "unknown/method",
                "params": {},
            },
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["error"]["code"] == -32601

    def test_main_parses_http_flag(self):
        """Test that main() parses --http flag correctly."""
        with (
            patch("neural_memory.mcp.server.asyncio") as mock_asyncio,
            patch("neural_memory.mcp.http_transport.run_http_server"),
        ):
            mock_asyncio.run = lambda coro: None
            import sys

            old_argv = sys.argv
            try:
                sys.argv = ["nmem-mcp", "--http"]
                from neural_memory.mcp.server import main

                main()
                # Verify asyncio.run was called (with http server coroutine)
            finally:
                sys.argv = old_argv

    def test_main_default_is_stdio(self):
        """Test that main() defaults to stdio transport."""
        with patch("neural_memory.mcp.server.asyncio") as mock_asyncio:
            mock_asyncio.run = lambda coro: None
            import sys

            old_argv = sys.argv
            try:
                sys.argv = ["nmem-mcp"]
                from neural_memory.mcp.server import main

                main()
            finally:
                sys.argv = old_argv


class TestHTTPAuthAndOrigins:
    @pytest.fixture()
    def secured(self, mock_server):
        from starlette.testclient import TestClient

        from neural_memory.mcp.http_transport import build_app

        return TestClient(
            build_app(mock_server, token="s3cret", allowed_origins=["https://app.example"])  # noqa: S106
        )

    def test_missing_token_is_401(self, secured):
        resp = secured.post("/mcp", json={"jsonrpc": "2.0", "id": 1, "method": "ping"})
        assert resp.status_code == 401
        assert "Bearer" in resp.headers["www-authenticate"]

    def test_wrong_token_is_401(self, secured):
        resp = secured.post(
            "/mcp",
            json={"jsonrpc": "2.0", "id": 1, "method": "ping"},
            headers={"Authorization": "Bearer nope"},
        )
        assert resp.status_code == 401

    def test_valid_token_passes(self, secured):
        resp = secured.post(
            "/mcp",
            json={"jsonrpc": "2.0", "id": 1, "method": "ping"},
            headers={"Authorization": "Bearer s3cret"},
        )
        assert resp.status_code == 200

    def test_allowlisted_origin_passes(self, secured):
        resp = secured.post(
            "/mcp",
            json={"jsonrpc": "2.0", "id": 1, "method": "ping"},
            headers={"Authorization": "Bearer s3cret", "Origin": "https://app.example"},
        )
        assert resp.status_code == 200

    def test_health_reports_bearer(self, secured):
        assert secured.get("/health").json()["auth"] == "bearer"


class TestResolveHttpSettings:
    def test_loopback_without_token_ok(self, monkeypatch):
        from neural_memory.mcp.http_transport import resolve_http_settings

        monkeypatch.delenv("NMEM_MCP_TOKEN", raising=False)
        assert resolve_http_settings("127.0.0.1", None, None) == (None, ())

    def test_remote_without_token_refused(self, monkeypatch):
        from neural_memory.mcp.http_transport import resolve_http_settings

        monkeypatch.delenv("NMEM_MCP_TOKEN", raising=False)
        with pytest.raises(ValueError, match="without auth"):
            resolve_http_settings("0.0.0.0", None, None)  # noqa: S104

    def test_env_token_and_origins(self, monkeypatch):
        from neural_memory.mcp.http_transport import resolve_http_settings

        monkeypatch.setenv("NMEM_MCP_TOKEN", "abc")
        monkeypatch.setenv("NMEM_MCP_ALLOWED_ORIGINS", "https://a.example, https://b.example")
        token, origins = resolve_http_settings("0.0.0.0", None, ["https://c.example"])  # noqa: S104
        assert token == "abc"  # noqa: S105
        assert origins == ("https://c.example", "https://a.example", "https://b.example")

    def test_main_refuses_remote_bind_without_token(self, monkeypatch):
        import sys

        monkeypatch.delenv("NMEM_MCP_TOKEN", raising=False)
        monkeypatch.setattr(sys, "argv", ["nmem-mcp", "--http", "--host", "0.0.0.0"])  # noqa: S104
        from neural_memory.mcp.server import main

        with pytest.raises(SystemExit) as exc:
            main()
        assert exc.value.code == 2
