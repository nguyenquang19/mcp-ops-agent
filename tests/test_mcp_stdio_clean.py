"""Stdio protocol cleanliness tests for MCP servers (`SPEC.md §5`).

Spawns MCP servers as child processes (`sys.executable -m ...`) over stdio, drives a
full JSON-RPC 2.0 session (`initialize` -> `notifications/initialized` -> `tools/list` ->
`tools/call`), closes stdin, and asserts that **every single line** emitted on stdout is
valid JSON-RPC 2.0 (`json.loads` succeeds and `"jsonrpc" == "2.0"`), with zero stray
prints, banners, or log leakage on stdout.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from mcp.types import LATEST_PROTOCOL_VERSION

from data.build_db import build_database
from src import config
from tests.test_sql_server import write_olist_csv_fixture


@pytest.fixture(scope="module")
def stdio_fixture_db(tmp_path_factory: pytest.TempPathFactory) -> Path:
    base = tmp_path_factory.mktemp("stdio_sql_fixture")
    csv_dir = base / "csv"
    db_path = base / "ops.db"
    write_olist_csv_fixture(csv_dir, n_orders=12)
    build_database(csv_dir=csv_dir, db_path=db_path, expected_as_of_date=config.AS_OF_DATE)
    return db_path


def _assert_valid_jsonrpc_line(raw_line: str) -> dict[str, Any]:
    stripped = raw_line.rstrip("\r\n")
    assert stripped != "", "MCP server emitted an empty line on stdout"
    parsed = json.loads(stripped)
    assert isinstance(parsed, dict), f"Expected JSON-RPC object on stdout, got: {parsed!r}"
    assert parsed.get("jsonrpc") == "2.0", f"Missing jsonrpc='2.0' in stdout line: {parsed!r}"
    return parsed


def _send_and_recv(
    proc: subprocess.Popen[str],
    request: dict[str, Any],
    captured_stdout_lines: list[str],
) -> dict[str, Any]:
    assert proc.stdin is not None and proc.stdout is not None
    proc.stdin.write(json.dumps(request) + "\n")
    proc.stdin.flush()
    line = proc.stdout.readline()
    assert line != "", (
        f"Server closed stdout before replying to request id={request.get('id')}. "
        f"stderr={proc.stderr.read() if proc.stderr else ''}"
    )
    captured_stdout_lines.append(line)
    msg = _assert_valid_jsonrpc_line(line)
    assert msg.get("id") == request["id"]
    return msg


def test_sql_server_stdout_is_100_percent_clean_jsonrpc(stdio_fixture_db: Path) -> None:
    env = os.environ.copy()
    env["OPS_DB_PATH"] = str(stdio_fixture_db)
    env["LOG_LEVEL"] = "DEBUG"

    proc = subprocess.Popen(
        [sys.executable, "-m", "src.mcp_servers.sql_server"],
        cwd=str(config.PROJECT_ROOT),
        env=env,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
    )
    captured_lines: list[str] = []
    try:
        # 1. initialize
        init_resp = _send_and_recv(
            proc,
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "initialize",
                "params": {
                    "protocolVersion": LATEST_PROTOCOL_VERSION,
                    "capabilities": {},
                    "clientInfo": {"name": "stdio-clean-test", "version": "0.1.0"},
                },
            },
            captured_lines,
        )
        assert init_resp["result"]["serverInfo"]["name"] == "ops-sql"

        # 2. notifications/initialized (no response expected)
        assert proc.stdin is not None
        proc.stdin.write(
            json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized"}) + "\n"
        )
        proc.stdin.flush()

        # 3. tools/list
        tools_resp = _send_and_recv(
            proc,
            {"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}},
            captured_lines,
        )
        tool_names = {t["name"] for t in tools_resp["result"]["tools"]}
        assert tool_names == {"get_schema", "get_as_of_date", "run_readonly_sql"}

        # 4. tools/call: get_as_of_date
        as_of_resp = _send_and_recv(
            proc,
            {
                "jsonrpc": "2.0",
                "id": 3,
                "method": "tools/call",
                "params": {"name": "get_as_of_date", "arguments": {}},
            },
            captured_lines,
        )
        assert as_of_resp["result"]["isError"] is False
        assert as_of_resp["result"]["structuredContent"]["as_of_date"] == config.AS_OF_DATE

        # 5. tools/call: valid run_readonly_sql
        ok_resp = _send_and_recv(
            proc,
            {
                "jsonrpc": "2.0",
                "id": 4,
                "method": "tools/call",
                "params": {
                    "name": "run_readonly_sql",
                    "arguments": {"query": "SELECT COUNT(*) AS n FROM orders"},
                },
            },
            captured_lines,
        )
        ok_payload = ok_resp["result"]["structuredContent"]
        assert ok_payload["status"] == "ok"
        assert ok_payload["rows"] == [[12]]

        # 6. tools/call: blocked run_readonly_sql ('now')
        blocked_resp = _send_and_recv(
            proc,
            {
                "jsonrpc": "2.0",
                "id": 5,
                "method": "tools/call",
                "params": {
                    "name": "run_readonly_sql",
                    "arguments": {"query": "SELECT date('now')"},
                },
            },
            captured_lines,
        )
        blocked_payload = blocked_resp["result"]["structuredContent"]
        assert blocked_payload["status"] == "blocked"
        assert blocked_payload["guard_layer"] == "realtime"

        # Close stdin and verify zero non-JSON-RPC trailing output before exit
        proc.stdin.close()
        proc.stdin = None
        assert proc.stdout is not None
        trailing = proc.stdout.read()
        if trailing:
            for extra_line in trailing.splitlines(keepends=True):
                captured_lines.append(extra_line)
                _assert_valid_jsonrpc_line(extra_line)

        rc = proc.wait(timeout=10)
        assert rc == 0, (
            f"sql_server exited with code {rc}; stderr={proc.stderr.read() if proc.stderr else ''}"
        )
        assert len(captured_lines) == 5
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=5)


async def test_sql_server_via_mcp_stdio_client(stdio_fixture_db: Path) -> None:
    env = os.environ.copy()
    env["OPS_DB_PATH"] = str(stdio_fixture_db)

    params = StdioServerParameters(
        command=sys.executable,
        args=["-m", "src.mcp_servers.sql_server"],
        cwd=str(config.PROJECT_ROOT),
        env=env,
    )
    async with stdio_client(params) as (read_stream, write_stream):
        async with ClientSession(read_stream, write_stream) as session:
            await session.initialize()
            tools = await session.list_tools()
            assert {t.name for t in tools.tools} == {
                "get_schema",
                "get_as_of_date",
                "run_readonly_sql",
            }
            res = await session.call_tool("get_schema", {})
            assert res.isError is False
            assert res.structuredContent is not None
            assert res.structuredContent["status"] == "ok"
            assert len(res.structuredContent["tables"]) == 8


@pytest.mark.needs_index
def test_rag_server_stdout_is_100_percent_clean_jsonrpc() -> None:
    env = os.environ.copy()
    env["LAWS_DIR"] = str(config.LAWS_DIR)
    env["QDRANT_PATH"] = str(config.QDRANT_PATH)
    env["FASTEMBED_CACHE_PATH"] = str(config.EMBED_CACHE_DIR)
    env["LOG_LEVEL"] = "DEBUG"

    proc = subprocess.Popen(
        [sys.executable, "-m", "src.mcp_servers.rag_server"],
        cwd=str(config.PROJECT_ROOT),
        env=env,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
    )
    captured_lines: list[str] = []
    try:
        init_resp = _send_and_recv(
            proc,
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "initialize",
                "params": {
                    "protocolVersion": LATEST_PROTOCOL_VERSION,
                    "capabilities": {},
                    "clientInfo": {"name": "stdio-clean-test", "version": "0.1.0"},
                },
            },
            captured_lines,
        )
        assert init_resp["result"]["serverInfo"]["name"] == "ops-rag"

        assert proc.stdin is not None
        proc.stdin.write(
            json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized"}) + "\n"
        )
        proc.stdin.flush()

        tools_resp = _send_and_recv(
            proc,
            {"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}},
            captured_lines,
        )
        tool_names = {t["name"] for t in tools_resp["result"]["tools"]}
        assert "search_policy" in tool_names

        search_resp = _send_and_recv(
            proc,
            {
                "jsonrpc": "2.0",
                "id": 3,
                "method": "tools/call",
                "params": {
                    "name": "search_policy",
                    "arguments": {"query": "arrependimento prazo 7 dias", "top_k": 3},
                },
            },
            captured_lines,
        )
        assert search_resp["result"]["isError"] is False
        assert search_resp["result"]["structuredContent"]["status"] == "ok"

        proc.stdin.close()
        proc.stdin = None
        assert proc.stdout is not None
        trailing = proc.stdout.read()
        if trailing:
            for extra_line in trailing.splitlines(keepends=True):
                captured_lines.append(extra_line)
                _assert_valid_jsonrpc_line(extra_line)

        rc = proc.wait(timeout=15)
        assert rc == 0, (
            f"rag_server exited with code {rc}; stderr={proc.stderr.read() if proc.stderr else ''}"
        )
        assert len(captured_lines) == 3
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=5)
