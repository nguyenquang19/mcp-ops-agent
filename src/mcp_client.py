"""MCP stdio client manager with per-server AsyncExitStack and 1x reconnect (`SPEC.md §7`).

Rules (see CLAUDE.md):
- Strictly no `print()` in `src/` (stdout is reserved for MCP JSON-RPC; log to stderr).
- No silent fallback: unknown tools return `status="error"`; dead servers are reconnected
  at most once and return `status="tool_unavailable"` if reconnect or retry fails.
- Per-server startup latency is recorded in `self.startup_ms` and never added to turn
  `latency_ms`.
"""

from __future__ import annotations

import asyncio
import contextlib
import io
import json
import logging
import os
import sys
import time
from contextlib import AsyncExitStack
from dataclasses import dataclass, field
from pathlib import Path
from types import TracebackType
from typing import Any, TextIO

import yaml
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from mcp.types import CallToolResult, TextContent

from src import config
from src.schemas import ToolSpec

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ServerLaunchConfig:
    """Resolved launch parameters for a single MCP stdio server."""

    name: str
    command: str
    args: list[str]
    cwd: Path
    env_overrides: dict[str, str] = field(default_factory=dict)

    def build_env(self) -> dict[str, str]:
        """Merge current `os.environ` with YAML `env` overrides."""
        merged = dict(os.environ)
        merged.update(self.env_overrides)
        return merged


def load_server_configs(config_path: Path | None = None) -> dict[str, ServerLaunchConfig]:
    """Load and validate server definitions from `mcp_servers.yaml`."""
    resolved_path = (
        config.MCP_SERVERS_CONFIG if config_path is None else Path(config_path)
    ).resolve()
    if not resolved_path.is_file():
        raise FileNotFoundError(f"MCP servers config not found: {resolved_path}")

    raw_data = yaml.safe_load(resolved_path.read_text(encoding="utf-8"))
    if raw_data is None:
        raw_data = {}
    if not isinstance(raw_data, dict):
        raise ValueError(f"Invalid MCP config root in {resolved_path}: expected mapping")

    raw_servers = raw_data.get("servers", {})
    if raw_servers is None:
        raw_servers = {}
    if not isinstance(raw_servers, dict):
        raise ValueError(f"Invalid 'servers' section in {resolved_path}: expected mapping")

    yaml_dir = resolved_path.parent
    configs: dict[str, ServerLaunchConfig] = {}

    for raw_name, spec in raw_servers.items():
        server_name = str(raw_name)
        if not isinstance(spec, dict):
            raise ValueError(f"Invalid config for MCP server {server_name!r}: expected mapping")

        raw_cmd = spec.get("command")
        if not isinstance(raw_cmd, str) or not raw_cmd.strip():
            raise ValueError(f"MCP server {server_name!r} missing non-empty 'command'")

        command = sys.executable if raw_cmd == "python" else raw_cmd

        raw_args = spec.get("args", [])
        if raw_args is None:
            raw_args = []
        if not isinstance(raw_args, list):
            raise ValueError(f"MCP server {server_name!r} 'args' must be a list")
        args = [str(item) for item in raw_args]

        raw_cwd = spec.get("cwd", ".")
        cwd_path = Path("." if raw_cwd is None else str(raw_cwd))
        resolved_cwd = (
            cwd_path.resolve() if cwd_path.is_absolute() else (yaml_dir / cwd_path).resolve()
        )

        raw_env = spec.get("env", {})
        if raw_env is None:
            raw_env = {}
        if not isinstance(raw_env, dict):
            raise ValueError(f"MCP server {server_name!r} 'env' must be a mapping")
        env_overrides = {str(k): str(v) for k, v in raw_env.items()}

        configs[server_name] = ServerLaunchConfig(
            name=server_name,
            command=command,
            args=args,
            cwd=resolved_cwd,
            env_overrides=env_overrides,
        )

    return configs


def _safe_errlog() -> TextIO:
    """Return a file-descriptor-backed stderr stream for child process stderr."""
    for candidate in (sys.stderr, sys.__stderr__):
        if candidate is not None:
            try:
                candidate.fileno()
                return candidate
            except (AttributeError, OSError, io.UnsupportedOperation):
                continue
    return sys.stderr


def parse_call_tool_result(result: CallToolResult) -> dict[str, Any]:
    """Parse an MCP `CallToolResult` into a structured dict without silent fallback."""
    if result.isError:
        if isinstance(result.structuredContent, dict) and "status" in result.structuredContent:
            return dict(result.structuredContent)
        error_texts = [
            item.text
            for item in result.content
            if isinstance(item, TextContent) or getattr(item, "type", None) == "text"
        ]
        detail = "; ".join(t for t in error_texts if t) or "MCP tool returned isError=True"
        return {"status": "error", "error": detail}

    if result.structuredContent is not None:
        if isinstance(result.structuredContent, dict):
            return dict(result.structuredContent)
        return {
            "status": "error",
            "error": (
                f"expected dict structuredContent, got {type(result.structuredContent).__name__}"
            ),
        }

    for item in result.content:
        if isinstance(item, TextContent) or getattr(item, "type", None) == "text":
            raw_text = getattr(item, "text", None)
            if not isinstance(raw_text, str):
                return {"status": "error", "error": "TextContent missing string 'text' field"}
            try:
                parsed = json.loads(raw_text)
            except json.JSONDecodeError as exc:
                return {"status": "error", "error": f"malformed JSON in tool output: {exc}"}
            if not isinstance(parsed, dict):
                return {
                    "status": "error",
                    "error": f"expected JSON object in tool output, got {type(parsed).__name__}",
                }
            return parsed

    return {
        "status": "error",
        "error": "MCP CallToolResult contained neither structuredContent nor TextContent",
    }


class MCPClientManager:
    """Async context manager managing persistent stdio MCP sessions with 1x reconnect."""

    def __init__(
        self,
        config_path: Path | None = None,
        *,
        call_timeout_s: float | None = None,
    ) -> None:
        self.config_path: Path = (
            config.MCP_SERVERS_CONFIG if config_path is None else Path(config_path)
        ).resolve()
        self._call_timeout_override: float | None = call_timeout_s
        self.startup_ms: dict[str, float] = {}

        self._server_configs: dict[str, ServerLaunchConfig] = {}
        self._stacks: dict[str, AsyncExitStack] = {}
        self._sessions: dict[str, ClientSession] = {}
        self._stop_events: dict[str, asyncio.Event] = {}
        self._owner_tasks: dict[str, asyncio.Task[None]] = {}
        self._server_locks: dict[str, asyncio.Lock] = {}

        self._tool_to_server: dict[str, str] = {}
        self._tool_specs: dict[str, ToolSpec] = {}
        self._tools_loaded: bool = False

    @property
    def call_timeout_s(self) -> float:
        if self._call_timeout_override is not None:
            return self._call_timeout_override
        return config.MCP_CALL_TIMEOUT_S

    async def __aenter__(self) -> MCPClientManager:
        self._server_configs = load_server_configs(self.config_path)
        self._server_locks = {name: asyncio.Lock() for name in self._server_configs}
        try:
            for server_name in self._server_configs:
                await self._connect_server(server_name)
        except BaseException:
            await self._close_all_servers()
            raise
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        await self._close_all_servers()

    async def _server_owner_loop(
        self,
        server_name: str,
        ready_fut: asyncio.Future[ClientSession],
        stop_event: asyncio.Event,
    ) -> None:
        """Own a single server's `AsyncExitStack` within one dedicated asyncio Task.

        Entering and exiting `stdio_client` / `ClientSession` inside the same task avoids
        anyio cancel-scope task-affinity errors when reconnecting from child tasks (such
        as LangGraph node tasks).
        """
        stack = AsyncExitStack()
        self._stacks[server_name] = stack
        try:
            srv = self._server_configs[server_name]
            params = StdioServerParameters(
                command=srv.command,
                args=srv.args,
                env=srv.build_env(),
                cwd=str(srv.cwd),
            )
            read_stream, write_stream = await stack.enter_async_context(
                stdio_client(params, errlog=_safe_errlog())
            )
            session = await stack.enter_async_context(ClientSession(read_stream, write_stream))
            await asyncio.wait_for(session.initialize(), timeout=self.call_timeout_s)
            if not ready_fut.done():
                ready_fut.set_result(session)
            await stop_event.wait()
        except asyncio.CancelledError:
            if not ready_fut.done():
                ready_fut.cancel()
            raise
        except BaseException as exc:
            if not ready_fut.done():
                ready_fut.set_exception(exc)
        finally:
            self._stacks.pop(server_name, None)
            with contextlib.suppress(Exception):
                await stack.aclose()

    async def _connect_server(self, server_name: str) -> None:
        t0 = time.monotonic()
        loop = asyncio.get_running_loop()
        ready_fut: asyncio.Future[ClientSession] = loop.create_future()
        stop_event = asyncio.Event()
        owner_task = asyncio.create_task(
            self._server_owner_loop(server_name, ready_fut, stop_event),
            name=f"mcp-server-{server_name}",
        )
        try:
            session = await ready_fut
        except BaseException:
            stop_event.set()
            with contextlib.suppress(Exception):
                await owner_task
            raise

        elapsed_ms = (time.monotonic() - t0) * 1000.0
        self.startup_ms[server_name] = elapsed_ms
        self._sessions[server_name] = session
        self._stop_events[server_name] = stop_event
        self._owner_tasks[server_name] = owner_task
        logger.info("MCP server '%s' ready in %.1f ms", server_name, elapsed_ms)

    async def _close_server(self, server_name: str) -> None:
        self._sessions.pop(server_name, None)
        stop_event = self._stop_events.pop(server_name, None)
        owner_task = self._owner_tasks.pop(server_name, None)
        if stop_event is not None:
            stop_event.set()
        if owner_task is not None:
            try:
                await owner_task
            except Exception as exc:
                logger.warning("Error while closing MCP server '%s': %s", server_name, exc)

    async def _close_all_servers(self) -> None:
        server_names = list(reversed(list(self._server_configs.keys())))
        for name in server_names:
            await self._close_server(name)
        for leftover in list(self._owner_tasks.keys()):
            await self._close_server(leftover)

    async def list_tools(self) -> list[ToolSpec]:
        """List tools across all connected servers and map `tool_name -> server_name`."""
        new_tool_to_server: dict[str, str] = {}
        new_tool_specs: dict[str, ToolSpec] = {}
        ordered_specs: list[ToolSpec] = []

        for server_name in self._server_configs:
            session = self._sessions.get(server_name)
            if session is None:
                raise RuntimeError(f"MCP server '{server_name}' is not connected")
            resp = await asyncio.wait_for(session.list_tools(), timeout=self.call_timeout_s)
            for tool in resp.tools:
                existing_server = new_tool_to_server.get(tool.name)
                if existing_server is not None:
                    raise ValueError(
                        f"Duplicate tool name {tool.name!r} exposed by both "
                        f"{existing_server!r} and {server_name!r}"
                    )
                spec = ToolSpec(
                    name=tool.name,
                    description=tool.description or "",
                    input_schema=dict(tool.inputSchema) if tool.inputSchema else {},
                )
                new_tool_to_server[tool.name] = server_name
                new_tool_specs[tool.name] = spec
                ordered_specs.append(spec)

        self._tool_to_server = new_tool_to_server
        self._tool_specs = new_tool_specs
        self._tools_loaded = True
        return ordered_specs

    def get_tool_specs_map(self) -> dict[str, ToolSpec]:
        """Return a copy of the cached `tool_name -> ToolSpec` mapping."""
        return dict(self._tool_specs)

    async def _raw_call_tool(
        self,
        server_name: str,
        name: str,
        arguments: dict[str, Any],
    ) -> CallToolResult:
        session = self._sessions.get(server_name)
        if session is None:
            raise RuntimeError(f"MCP server '{server_name}' is disconnected")
        return await asyncio.wait_for(
            session.call_tool(name, arguments),
            timeout=self.call_timeout_s,
        )

    async def call_tool(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        """Call an MCP tool by name with 1x per-server reconnect on session/transport failure."""
        if not self._tools_loaded:
            try:
                await self.list_tools()
            except Exception as exc:
                logger.error("Failed to load MCP tools before calling '%s': %s", name, exc)
                return {"status": "tool_unavailable", "error": f"list_tools: {exc}"}

        server_name = self._tool_to_server.get(name)
        if server_name is None:
            return {"status": "error", "error": f"unknown tool: {name}"}

        lock = self._server_locks[server_name]
        async with lock:
            try:
                raw_result = await self._raw_call_tool(server_name, name, arguments)
            except Exception as first_exc:
                logger.warning(
                    "Tool '%s' on MCP server '%s' failed (%s: %s); reconnecting once",
                    name,
                    server_name,
                    type(first_exc).__name__,
                    first_exc,
                )
                try:
                    await self._close_server(server_name)
                    await self._connect_server(server_name)
                    raw_result = await self._raw_call_tool(server_name, name, arguments)
                except Exception as retry_exc:
                    await self._close_server(server_name)
                    logger.error(
                        "MCP server '%s' unavailable after 1x reconnect: %s: %s",
                        server_name,
                        type(retry_exc).__name__,
                        retry_exc,
                    )
                    return {
                        "status": "tool_unavailable",
                        "error": f"{server_name}: {retry_exc}",
                    }

        return parse_call_tool_result(raw_result)
