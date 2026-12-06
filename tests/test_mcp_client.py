"""Tests for `src/mcp_client.py` (`SPEC.md §7`).

Covers:
- YAML config loading (`cwd` relative to YAML dir, `os.environ` + server `env` merge,
  `command == "python"` -> `sys.executable`, other commands kept verbatim)
- `CallToolResult` parsing (`structuredContent` preferred, `TextContent` JSON fallback,
  malformed JSON / unexpected output / `isError=True` -> `status="error"`)
- Live stdio session against fixture SQLite DB (`sql_server`): `startup_ms` recording and
  stderr logging, `list_tools`, `get_tool_specs_map`, `call_tool`, unknown tool error
- Duplicate tool names across servers -> `ValueError`
- Simulated server crash/disconnect -> 1x reconnect succeeds (including from child Task)
- Persistent server crash & call timeout -> `status="tool_unavailable"` without crashing
  healthy sibling servers
"""

from __future__ import annotations

import asyncio
import logging
import sys
import textwrap
from pathlib import Path

import pytest
import yaml
from mcp.types import CallToolResult, ImageContent, TextContent

from data.build_db import build_database
from src import config
from src.mcp_client import MCPClientManager, load_server_configs, parse_call_tool_result
from tests.test_sql_server import write_olist_csv_fixture


@pytest.fixture(scope="module")
def mcp_fixture_db(tmp_path_factory: pytest.TempPathFactory) -> Path:
    base = tmp_path_factory.mktemp("mcp_client_sql_fixture")
    csv_dir = base / "csv"
    db_path = base / "ops.db"
    write_olist_csv_fixture(csv_dir, n_orders=15)
    build_database(csv_dir=csv_dir, db_path=db_path, expected_as_of_date=config.AS_OF_DATE)
    return db_path


@pytest.fixture(scope="module")
def mock_mcp_server_script(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Write a controllable FastMCP stdio server script for crash/reconnect/duplicate tests."""
    base = tmp_path_factory.mktemp("mcp_mock_server")
    script = base / "controllable_server.py"
    script.write_text(
        textwrap.dedent(
            """\
            from __future__ import annotations

            import asyncio
            import os
            import sys
            from pathlib import Path

            from mcp.server.fastmcp import FastMCP

            mode = os.environ.get("MOCK_MODE", "healthy")
            state_file = Path(os.environ["MOCK_STATE_FILE"])
            tool_name = os.environ.get("MOCK_TOOL_NAME", "ping_mock")

            boot_count = 0
            if state_file.exists():
                raw = state_file.read_text(encoding="utf-8").strip()
                boot_count = int(raw) if raw else 0
            boot_count += 1
            state_file.write_text(str(boot_count), encoding="utf-8")

            if mode == "fail_on_second_boot" and boot_count >= 2:
                sys.stderr.write("Simulated boot crash on reconnect\\n")
                sys.stderr.flush()
                os._exit(1)

            mcp = FastMCP("mock-controllable")

            async def _impl(payload: str = "hi") -> dict[str, object]:
                if mode == "crash_first_call" and boot_count == 1:
                    sys.stderr.write("Simulated mid-call process crash\\n")
                    sys.stderr.flush()
                    os._exit(1)
                if mode == "always_crash_call":
                    sys.stderr.write("Simulated persistent mid-call crash\\n")
                    sys.stderr.flush()
                    os._exit(1)
                if mode == "hang_forever":
                    await asyncio.sleep(30.0)
                return {"status": "ok", "echo": payload, "boot_count": boot_count}

            _impl.__name__ = tool_name
            mcp.tool(name=tool_name, description="Controllable test tool")(_impl)

            if __name__ == "__main__":
                mcp.run(transport="stdio")
            """
        ),
        encoding="utf-8",
    )
    return script


def _write_yaml(path: Path, data: dict[str, object]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
    return path


def test_load_server_configs_resolves_cwd_env_and_python_command(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("INHERITED_VAR", "from_os")
    monkeypatch.setenv("OVERRIDDEN_VAR", "from_os_old")

    work_dir = tmp_path / "workspace_dir"
    work_dir.mkdir()
    yaml_path = _write_yaml(
        tmp_path / "nested" / "mcp_servers.yaml",
        {
            "servers": {
                "py_srv": {
                    "command": "python",
                    "args": ["-m", "src.mcp_servers.sql_server"],
                    "cwd": "../workspace_dir",
                    "env": {"OVERRIDDEN_VAR": "from_yaml", "CUSTOM_PORT": 9000},
                },
                "uv_srv": {
                    "command": "uv",
                    "args": ["run", "python", "-m", "src.mcp_servers.rag_server"],
                    "cwd": ".",
                },
            }
        },
    )

    loaded = load_server_configs(yaml_path)
    assert set(loaded.keys()) == {"py_srv", "uv_srv"}

    py_srv = loaded["py_srv"]
    assert py_srv.command == sys.executable
    assert py_srv.args == ["-m", "src.mcp_servers.sql_server"]
    assert py_srv.cwd == work_dir.resolve()
    env = py_srv.build_env()
    assert env["INHERITED_VAR"] == "from_os"
    assert env["OVERRIDDEN_VAR"] == "from_yaml"
    assert env["CUSTOM_PORT"] == "9000"

    uv_srv = loaded["uv_srv"]
    assert uv_srv.command == "uv"
    assert uv_srv.args == ["run", "python", "-m", "src.mcp_servers.rag_server"]
    assert uv_srv.cwd == (tmp_path / "nested").resolve()


def test_load_server_configs_repo_default_and_errors(tmp_path: Path) -> None:
    repo_cfgs = load_server_configs()
    assert "sql" in repo_cfgs and "rag" in repo_cfgs
    assert repo_cfgs["sql"].cwd == config.PROJECT_ROOT

    with pytest.raises(FileNotFoundError):
        load_server_configs(tmp_path / "missing.yaml")

    bad_yaml = tmp_path / "bad.yaml"
    bad_yaml.write_text("servers:\n  broken:\n    args: [1]\n", encoding="utf-8")
    with pytest.raises(ValueError, match="command"):
        load_server_configs(bad_yaml)


def test_parse_call_tool_result_variants() -> None:
    # 1. structuredContent preferred over TextContent
    res_structured = CallToolResult(
        content=[TextContent(type="text", text='{"status": "ignored"}')],
        structuredContent={"status": "ok", "value": 42},
        isError=False,
    )
    assert parse_call_tool_result(res_structured) == {"status": "ok", "value": 42}

    # 2. Fallback to JSON in first TextContent
    res_text = CallToolResult(
        content=[TextContent(type="text", text='{"status": "ok", "from_text": true}')],
        structuredContent=None,
        isError=False,
    )
    assert parse_call_tool_result(res_text) == {"status": "ok", "from_text": True}

    # 3. Malformed JSON in TextContent -> status="error"
    res_bad_json = CallToolResult(
        content=[TextContent(type="text", text="not valid json {")],
        structuredContent=None,
        isError=False,
    )
    parsed_bad = parse_call_tool_result(res_bad_json)
    assert parsed_bad["status"] == "error"
    assert "malformed JSON" in parsed_bad["error"]

    # 4. Non-object JSON in TextContent -> status="error"
    res_list_json = CallToolResult(
        content=[TextContent(type="text", text="[1, 2, 3]")],
        structuredContent=None,
        isError=False,
    )
    parsed_list = parse_call_tool_result(res_list_json)
    assert parsed_list["status"] == "error"
    assert "expected JSON object" in parsed_list["error"]

    # 5. No TextContent / structuredContent -> status="error"
    res_empty = CallToolResult(
        content=[ImageContent(type="image", data="AAAA", mimeType="image/png")],
        structuredContent=None,
        isError=False,
    )
    parsed_empty = parse_call_tool_result(res_empty)
    assert parsed_empty["status"] == "error"

    # 6. isError=True -> status="error"
    res_err = CallToolResult(
        content=[TextContent(type="text", text="ValidationError: query required")],
        structuredContent=None,
        isError=True,
    )
    parsed_err = parse_call_tool_result(res_err)
    assert parsed_err["status"] == "error"
    assert "ValidationError" in parsed_err["error"]


async def test_mcp_client_manager_sql_server_end_to_end(
    tmp_path: Path,
    mcp_fixture_db: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    yaml_path = _write_yaml(
        tmp_path / "mcp_sql.yaml",
        {
            "servers": {
                "sql": {
                    "command": "python",
                    "args": ["-m", "src.mcp_servers.sql_server"],
                    "cwd": str(config.PROJECT_ROOT),
                    "env": {"OPS_DB_PATH": str(mcp_fixture_db), "LOG_LEVEL": "WARNING"},
                }
            }
        },
    )

    with caplog.at_level(logging.INFO, logger="src.mcp_client"):
        async with MCPClientManager(yaml_path) as manager:
            assert "sql" in manager.startup_ms
            assert manager.startup_ms["sql"] > 0.0
            assert any("MCP server 'sql' ready" in rec.message for rec in caplog.records)

            tools = await manager.list_tools()
            tool_names = {t.name for t in tools}
            assert tool_names == {"get_schema", "get_as_of_date", "run_readonly_sql"}

            specs_map = manager.get_tool_specs_map()
            assert set(specs_map.keys()) == tool_names
            assert "query" in specs_map["run_readonly_sql"].input_schema.get("properties", {})

            as_of = await manager.call_tool("get_as_of_date", {})
            assert as_of == {"status": "ok", "as_of_date": config.AS_OF_DATE, "error": None}

            sql_ok = await manager.call_tool(
                "run_readonly_sql",
                {"query": "SELECT COUNT(*) AS n FROM orders"},
            )
            assert sql_ok["status"] == "ok"
            assert sql_ok["rows"] == [[15]]

            sql_blocked = await manager.call_tool(
                "run_readonly_sql",
                {"query": "DELETE FROM orders"},
            )
            assert sql_blocked["status"] == "blocked"
            assert sql_blocked["guard_layer"] == "parse"

            unknown = await manager.call_tool("does_not_exist", {})
            assert unknown == {"status": "error", "error": "unknown tool: does_not_exist"}


async def test_mcp_client_duplicate_tool_names_raises_value_error(
    tmp_path: Path,
    mock_mcp_server_script: Path,
) -> None:
    yaml_path = _write_yaml(
        tmp_path / "dup.yaml",
        {
            "servers": {
                "s1": {
                    "command": "python",
                    "args": [str(mock_mcp_server_script)],
                    "cwd": str(config.PROJECT_ROOT),
                    "env": {
                        "MOCK_MODE": "healthy",
                        "MOCK_STATE_FILE": str(tmp_path / "s1.txt"),
                        "MOCK_TOOL_NAME": "shared_tool",
                    },
                },
                "s2": {
                    "command": "python",
                    "args": [str(mock_mcp_server_script)],
                    "cwd": str(config.PROJECT_ROOT),
                    "env": {
                        "MOCK_MODE": "healthy",
                        "MOCK_STATE_FILE": str(tmp_path / "s2.txt"),
                        "MOCK_TOOL_NAME": "shared_tool",
                    },
                },
            }
        },
    )

    async with MCPClientManager(yaml_path) as manager:
        with pytest.raises(ValueError, match="shared_tool"):
            await manager.list_tools()


async def test_mcp_client_crash_reconnects_once_and_preserves_sibling_server(
    tmp_path: Path,
    mcp_fixture_db: Path,
    mock_mcp_server_script: Path,
) -> None:
    state_file = tmp_path / "flaky_boots.txt"
    yaml_path = _write_yaml(
        tmp_path / "reconnect.yaml",
        {
            "servers": {
                "sql": {
                    "command": "python",
                    "args": ["-m", "src.mcp_servers.sql_server"],
                    "cwd": str(config.PROJECT_ROOT),
                    "env": {"OPS_DB_PATH": str(mcp_fixture_db), "LOG_LEVEL": "ERROR"},
                },
                "flaky": {
                    "command": "python",
                    "args": [str(mock_mcp_server_script)],
                    "cwd": str(config.PROJECT_ROOT),
                    "env": {
                        "MOCK_MODE": "crash_first_call",
                        "MOCK_STATE_FILE": str(state_file),
                        "MOCK_TOOL_NAME": "ping_mock",
                    },
                },
            }
        },
    )

    async with MCPClientManager(yaml_path) as manager:
        await manager.list_tools()

        # Run inside a child asyncio.Task (mirroring LangGraph node execution) to verify
        # reconnecting in a child task + closing in parent __aexit__ is 100% clean.
        res = await asyncio.create_task(manager.call_tool("ping_mock", {"payload": "hello"}))
        assert res == {"status": "ok", "echo": "hello", "boot_count": 2}
        assert int(state_file.read_text(encoding="utf-8").strip()) == 2

        # Sibling sql server remains connected and healthy
        sql_res = await manager.call_tool("get_as_of_date", {})
        assert sql_res["status"] == "ok"


async def test_mcp_client_persistent_crash_and_timeout_return_tool_unavailable(
    tmp_path: Path,
    mcp_fixture_db: Path,
    mock_mcp_server_script: Path,
) -> None:
    always_crash_state = tmp_path / "always_crash_boots.txt"
    boot_crash_state = tmp_path / "boot_crash_boots.txt"
    hang_state = tmp_path / "hang_boots.txt"

    yaml_path = _write_yaml(
        tmp_path / "unavailable.yaml",
        {
            "servers": {
                "sql": {
                    "command": "python",
                    "args": ["-m", "src.mcp_servers.sql_server"],
                    "cwd": str(config.PROJECT_ROOT),
                    "env": {"OPS_DB_PATH": str(mcp_fixture_db), "LOG_LEVEL": "ERROR"},
                },
                "crash_call": {
                    "command": "python",
                    "args": [str(mock_mcp_server_script)],
                    "cwd": str(config.PROJECT_ROOT),
                    "env": {
                        "MOCK_MODE": "always_crash_call",
                        "MOCK_STATE_FILE": str(always_crash_state),
                        "MOCK_TOOL_NAME": "crash_every_call",
                    },
                },
                "crash_reconnect": {
                    "command": "python",
                    "args": [str(mock_mcp_server_script)],
                    "cwd": str(config.PROJECT_ROOT),
                    "env": {
                        "MOCK_MODE": "fail_on_second_boot",
                        "MOCK_STATE_FILE": str(boot_crash_state),
                        "MOCK_TOOL_NAME": "ok_until_dead",
                    },
                },
                "slow": {
                    "command": "python",
                    "args": [str(mock_mcp_server_script)],
                    "cwd": str(config.PROJECT_ROOT),
                    "env": {
                        "MOCK_MODE": "hang_forever",
                        "MOCK_STATE_FILE": str(hang_state),
                        "MOCK_TOOL_NAME": "slow_tool",
                    },
                },
            }
        },
    )

    async with MCPClientManager(yaml_path, call_timeout_s=1.5) as manager:
        await manager.list_tools()

        # 1. Server crashes on both initial call and the 1x retry -> tool_unavailable (2 boots max)
        r1 = await manager.call_tool("crash_every_call", {"payload": "x"})
        assert r1["status"] == "tool_unavailable"
        assert r1["error"].startswith("crash_call:")
        assert int(always_crash_state.read_text(encoding="utf-8").strip()) == 2

        # 2. Server disconnects and fails to boot on reconnect -> tool_unavailable
        await manager._close_server("crash_reconnect")
        r2 = await manager.call_tool("ok_until_dead", {"payload": "y"})
        assert r2["status"] == "tool_unavailable"
        assert r2["error"].startswith("crash_reconnect:")

        # 3. Tool call exceeds MCP_CALL_TIMEOUT_S on initial + 1x retry -> tool_unavailable
        manager._call_timeout_override = 0.4
        r3 = await manager.call_tool("slow_tool", {"payload": "z"})
        assert r3["status"] == "tool_unavailable"
        assert r3["error"].startswith("slow:")

        # 4. Sibling SQL server is still completely unaffected
        manager._call_timeout_override = 5.0
        sql_ok = await manager.call_tool("get_as_of_date", {})
        assert sql_ok["status"] == "ok"
