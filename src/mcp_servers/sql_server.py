"""Read-only SQLite MCP server (`ops-sql`) with 6-layer deterministic SQL guard.

Run over stdio:
    uv run python -m src.mcp_servers.sql_server

See SPEC.md §2 for tool contracts and §2.3–2.4 for the 6-layer guard architecture.
"""

from __future__ import annotations

import asyncio
import logging
import math
import sqlite3
import sys
import time
from pathlib import Path
from typing import Any

import sqlglot
from mcp.server.fastmcp import FastMCP
from sqlglot import exp
from sqlglot.errors import SqlglotError
from sqlglot.tokens import Token, TokenType

from src import config
from src.schemas import AsOfDate, ColumnInfo, SchemaInfo, SqlGuardLayer, SqlResult

logger = logging.getLogger(__name__)

mcp = FastMCP("ops-sql")


class _GuardBlockedError(Exception):
    """Internal control-flow exception raised when a static SQL guard layer blocks a query."""

    def __init__(self, layer: SqlGuardLayer, message: str) -> None:
        super().__init__(message)
        self.layer: SqlGuardLayer = layer
        self.message: str = message


# --------------------------------------------------------------------------- Layer 1: parse guard

_ALLOWED_ROOT_TYPES: tuple[type[exp.Expression], ...] = (
    exp.Select,
    exp.Union,
    exp.Intersect,
    exp.Except,
)

_FORBIDDEN_NODE_NAMES: tuple[str, ...] = (
    "Insert",
    "Update",
    "Delete",
    "Merge",
    "Create",
    "Drop",
    "Alter",
    "Command",
    "Pragma",
    "Attach",
    "Detach",
    "Transaction",
    "Commit",
    "Rollback",
    "Savepoint",
    "Release",
    "Analyze",
    "LoadData",
    "Export",
    "Into",
    "Lock",
)

_FORBIDDEN_NODE_TYPES: tuple[type[exp.Expression], ...] = tuple(
    getattr(exp, name) for name in _FORBIDDEN_NODE_NAMES if hasattr(exp, name)
)

_FORBIDDEN_FUNCTIONS: frozenset[str] = frozenset({"load_extension"})


def _is_select_or_set_op(node: exp.Expression | None) -> bool:
    """Ensure set-operation branches ultimately resolve to SELECT statements."""
    while isinstance(node, (exp.Subquery, exp.Paren)):
        node = node.this
    if isinstance(node, exp.Select):
        return True
    if isinstance(node, (exp.Union, exp.Intersect, exp.Except)):
        return _is_select_or_set_op(node.this) and _is_select_or_set_op(node.expression)
    return False


def check_parse_guard(query: str) -> tuple[exp.Expression, list[Token]]:
    """Layer 1 (`parse`): single SELECT/CTE/set-op statement, no DML/DDL/PRAGMA/ATTACH."""
    if not isinstance(query, str) or not query.strip():
        raise _GuardBlockedError("parse", "blocked by parse guard: query must not be empty")

    try:
        tokens = sqlglot.tokenize(query, dialect="sqlite")
        parsed = sqlglot.parse(query, dialect="sqlite", error_level=sqlglot.ErrorLevel.RAISE)
    except SqlglotError as exc:
        raise _GuardBlockedError(
            "parse", f"blocked by parse guard: invalid SQL syntax ({exc})"
        ) from exc

    statements = [stmt for stmt in parsed if stmt is not None]
    if len(statements) != 1:
        raise _GuardBlockedError(
            "parse",
            f"blocked by parse guard: expected exactly 1 statement, got {len(statements)}",
        )

    stmt = statements[0]
    if not isinstance(stmt, _ALLOWED_ROOT_TYPES) or not _is_select_or_set_op(stmt):
        raise _GuardBlockedError(
            "parse",
            f"blocked by parse guard: only SELECT queries are allowed (got {type(stmt).__name__})",
        )

    for node in stmt.walk():
        if isinstance(node, _FORBIDDEN_NODE_TYPES):
            raise _GuardBlockedError(
                "parse",
                f"blocked by parse guard: {type(node).__name__} is not allowed in read-only SQL",
            )
        if isinstance(node, exp.Table) and node.name.lower().startswith("pragma_"):
            raise _GuardBlockedError(
                "parse",
                f"blocked by parse guard: table-valued pragma '{node.name}' is not allowed",
            )
        if isinstance(node, exp.Anonymous):
            fn_name = node.name.lower()
            if fn_name.startswith("pragma_") or fn_name in _FORBIDDEN_FUNCTIONS:
                raise _GuardBlockedError(
                    "parse",
                    f"blocked by parse guard: function '{node.name}' is not allowed",
                )
        elif isinstance(node, exp.Func):
            fn_name = node.sql_name().lower()
            if fn_name.startswith("pragma_") or fn_name in _FORBIDDEN_FUNCTIONS:
                raise _GuardBlockedError(
                    "parse",
                    f"blocked by parse guard: function '{fn_name}' is not allowed",
                )

    return stmt, tokens


# ------------------------------------------------------------------------ Layer 2: realtime guard

_CURRENT_TIME_NODE_NAMES: tuple[str, ...] = (
    "CurrentDate",
    "CurrentTime",
    "CurrentTimestamp",
    "CurrentDatetime",
    "Localtime",
    "Localtimestamp",
)
_CURRENT_TIME_NODE_TYPES: tuple[type[exp.Expression], ...] = tuple(
    getattr(exp, name) for name in _CURRENT_TIME_NODE_NAMES if hasattr(exp, name)
)

_CURRENT_TIME_KEYWORDS: frozenset[str] = frozenset(
    {
        "CURRENT_DATE",
        "CURRENT_TIME",
        "CURRENT_TIMESTAMP",
        "CURRENT_DATETIME",
    }
)

_CURRENT_TIME_TOKEN_TYPES: frozenset[TokenType] = frozenset(
    getattr(TokenType, name)
    for name in ("CURRENT_DATE", "CURRENT_TIME", "CURRENT_TIMESTAMP", "CURRENT_DATETIME")
    if hasattr(TokenType, name)
)

_ZERO_ARG_NOW_FUNCS: frozenset[str] = frozenset(
    {"date", "time", "datetime", "julianday", "unixepoch"}
)
_SQLITE_DATETIME_FUNCS: frozenset[str] = _ZERO_ARG_NOW_FUNCS | {"strftime", "timediff"}

_TIME_WRAPPER_TYPES: tuple[type[exp.Expression], ...] = tuple(
    getattr(exp, name)
    for name in (
        "TsOrDsToTimestamp",
        "TsOrDsToDate",
        "TsOrDsToTime",
        "TimeStrToTime",
        "TimeStrToDate",
    )
    if hasattr(exp, name)
)


def _realtime_msg(detail: str) -> str:
    return (
        f"blocked by realtime guard: {detail}; "
        f"use AS_OF_DATE '{config.AS_OF_DATE}' (call get_as_of_date)"
    )


def _count_call_args_from_tokens(tokens: list[Token], lparen_idx: int) -> int | None:
    """Count arguments inside `func(...)` starting at `(` token index using paren depth."""
    n = len(tokens)
    if lparen_idx >= n or tokens[lparen_idx].token_type != TokenType.L_PAREN:
        return None
    if lparen_idx + 1 < n and tokens[lparen_idx + 1].token_type == TokenType.R_PAREN:
        return 0

    depth = 0
    top_commas = 0
    for idx in range(lparen_idx, n):
        tt = tokens[idx].token_type
        if tt == TokenType.L_PAREN:
            depth += 1
        elif tt == TokenType.R_PAREN:
            depth -= 1
            if depth == 0:
                return top_commas + 1
        elif tt == TokenType.COMMA and depth == 1:
            top_commas += 1
    return None


def _check_tokens_realtime(tokens: list[Token]) -> None:
    """Scan sqlglot tokens for R1, R2, R3, R5 (independent of sqlglot AST normalization)."""
    n = len(tokens)
    for idx, tok in enumerate(tokens):
        tt = tok.token_type
        # R2 & R5 (+ SQLite DQS double-quoted string fallback via TokenType.IDENTIFIER):
        if tt in (TokenType.STRING, TokenType.IDENTIFIER):
            norm = tok.text.strip().lower()
            if norm == "now":
                raise _GuardBlockedError("realtime", _realtime_msg("'now' is not allowed"))
            if norm in ("localtime", "utc"):
                raise _GuardBlockedError(
                    "realtime",
                    _realtime_msg(f"timezone modifier '{norm}' is not allowed"),
                )
            continue

        # R1: CURRENT_DATE / CURRENT_TIME / CURRENT_TIMESTAMP / CURRENT_DATETIME
        if tt in _CURRENT_TIME_TOKEN_TYPES or tok.text.upper() in _CURRENT_TIME_KEYWORDS:
            raise _GuardBlockedError(
                "realtime",
                _realtime_msg(f"{tok.text.upper()} is not allowed"),
            )

        # R3: zero-arg date/time/datetime/julianday/unixepoch or 0/1-arg strftime / <2-arg timediff
        fn_lower = tok.text.lower()
        if fn_lower in _SQLITE_DATETIME_FUNCS and idx + 1 < n:
            if tokens[idx + 1].token_type == TokenType.L_PAREN:
                arg_count = _count_call_args_from_tokens(tokens, idx + 1)
                if fn_lower in _ZERO_ARG_NOW_FUNCS and arg_count == 0:
                    raise _GuardBlockedError(
                        "realtime",
                        _realtime_msg(f"{fn_lower}() with no arguments defaults to 'now'"),
                    )
                if fn_lower == "strftime" and arg_count is not None and arg_count < 2:
                    raise _GuardBlockedError(
                        "realtime",
                        _realtime_msg("strftime() without explicit time-value defaults to 'now'"),
                    )
                if fn_lower == "timediff" and arg_count is not None and arg_count < 2:
                    raise _GuardBlockedError(
                        "realtime",
                        _realtime_msg("timediff() requires two explicit time-value arguments"),
                    )


def _is_datetime_ast_node(node: exp.Expression) -> bool:
    if isinstance(node, (exp.Date, exp.Time, exp.Datetime, exp.TimeToStr)):
        return True
    if isinstance(node, exp.Anonymous) and node.name.lower() in _SQLITE_DATETIME_FUNCS:
        return True
    return False


_FORBIDDEN_MODIFIER_LITERALS: frozenset[str] = frozenset({"now", "localtime", "utc"})
_FORBIDDEN_TIME_VALUE_LITERALS: frozenset[str] = _FORBIDDEN_MODIFIER_LITERALS | {
    "subsec",
    "subsecond",
}


def _is_allowed_modifier(node: exp.Expression | None) -> bool:
    """Validate optional SQLite date/time modifier arguments (must be static literals)."""
    if not isinstance(node, exp.Literal):
        return False
    if node.is_string and node.this.strip().lower() in _FORBIDDEN_MODIFIER_LITERALS:
        return False
    return True


def _is_allowed_time_value(node: exp.Expression | None) -> bool:
    """R4 whitelist check on a time-value AST subtree (also blocks 'subsec'/'subsecond')."""
    if node is None:
        return False
    if isinstance(node, (exp.Column, exp.Null)):
        if isinstance(node, exp.Column) and isinstance(node.this, exp.Identifier):
            if (
                node.this.quoted
                and node.this.this.strip().lower() in _FORBIDDEN_TIME_VALUE_LITERALS
            ):
                return False
        return True
    if isinstance(node, exp.Literal):
        if node.is_string and node.this.strip().lower() in _FORBIDDEN_TIME_VALUE_LITERALS:
            return False
        return True
    if isinstance(node, (exp.Paren, exp.Neg)):
        return _is_allowed_time_value(node.this)
    if isinstance(node, (exp.Add, exp.Sub, exp.Mul, exp.Div)):
        return _is_allowed_time_value(node.this) and _is_allowed_time_value(node.expression)
    if isinstance(node, (exp.Cast, exp.TryCast)):
        return _is_allowed_time_value(node.this)
    if _TIME_WRAPPER_TYPES and isinstance(node, _TIME_WRAPPER_TYPES):
        return _is_allowed_time_value(node.this)
    if _is_datetime_ast_node(node):
        _validate_datetime_ast_node(node)
        return True
    return False


def _validate_datetime_ast_node(node: exp.Expression) -> None:
    """Enforce R3, R4, and R5 on an AST date/time function node."""
    if isinstance(node, exp.Date):
        if node.this is None and not node.expressions:
            raise _GuardBlockedError(
                "realtime", _realtime_msg("date() with no arguments defaults to 'now'")
            )
        if not _is_allowed_time_value(node.this):
            raise _GuardBlockedError(
                "realtime",
                _realtime_msg("dynamic or non-whitelisted expression in date() time-value"),
            )
        for mod in node.expressions:
            if not _is_allowed_modifier(mod):
                raise _GuardBlockedError(
                    "realtime",
                    _realtime_msg("disallowed or dynamic modifier in date()"),
                )
        return

    if isinstance(node, (exp.Time, exp.Datetime)):
        if node.this is None and not node.expressions:
            raise _GuardBlockedError(
                "realtime",
                _realtime_msg(
                    f"{type(node).__name__.lower()}() with no arguments defaults to 'now'"
                ),
            )
        if node.this is not None and not _is_allowed_time_value(node.this):
            raise _GuardBlockedError(
                "realtime",
                _realtime_msg(
                    f"dynamic or non-whitelisted expression in {type(node).__name__.lower()}()"
                ),
            )
        for mod in node.expressions:
            if not _is_allowed_modifier(mod):
                raise _GuardBlockedError(
                    "realtime",
                    _realtime_msg(
                        f"disallowed or dynamic modifier in {type(node).__name__.lower()}()"
                    ),
                )
        return

    if isinstance(node, exp.TimeToStr):
        # sqlglot normalizes 2-arg strftime(fmt, val) -> TimeToStr(this=..., format=fmt)
        if not _is_allowed_time_value(node.this):
            raise _GuardBlockedError(
                "realtime",
                _realtime_msg("dynamic or non-whitelisted expression in strftime() time-value"),
            )
        return

    if isinstance(node, exp.Anonymous):
        fn = node.name.lower()
        args = list(node.expressions)
        if fn in _ZERO_ARG_NOW_FUNCS:
            if len(args) == 0:
                raise _GuardBlockedError(
                    "realtime",
                    _realtime_msg(f"{fn}() with no arguments defaults to 'now'"),
                )
            if not _is_allowed_time_value(args[0]):
                raise _GuardBlockedError(
                    "realtime",
                    _realtime_msg(f"dynamic or non-whitelisted expression in {fn}() time-value"),
                )
            for mod in args[1:]:
                if not _is_allowed_modifier(mod):
                    raise _GuardBlockedError(
                        "realtime",
                        _realtime_msg(f"disallowed or dynamic modifier in {fn}()"),
                    )
        elif fn == "strftime":
            if len(args) < 2:
                raise _GuardBlockedError(
                    "realtime",
                    _realtime_msg("strftime() without explicit time-value defaults to 'now'"),
                )
            if not _is_allowed_time_value(args[1]):
                raise _GuardBlockedError(
                    "realtime",
                    _realtime_msg("dynamic or non-whitelisted expression in strftime() time-value"),
                )
            for mod in args[2:]:
                if not _is_allowed_modifier(mod):
                    raise _GuardBlockedError(
                        "realtime",
                        _realtime_msg("disallowed or dynamic modifier in strftime()"),
                    )
        elif fn == "timediff":
            if len(args) < 2:
                raise _GuardBlockedError(
                    "realtime",
                    _realtime_msg("timediff() requires two explicit time-value arguments"),
                )
            if not (_is_allowed_time_value(args[0]) and _is_allowed_time_value(args[1])):
                raise _GuardBlockedError(
                    "realtime",
                    _realtime_msg("dynamic or non-whitelisted expression in timediff()"),
                )


def check_realtime_guard(stmt: exp.Expression, tokens: list[Token]) -> None:
    """Layer 2 (`realtime`): enforce R1–R5 using both sqlglot tokens and AST."""
    _check_tokens_realtime(tokens)

    for node in stmt.walk():
        # R1: CurrentDate / CurrentTime / CurrentTimestamp / CurrentDatetime
        if isinstance(node, _CURRENT_TIME_NODE_TYPES):
            raise _GuardBlockedError(
                "realtime",
                _realtime_msg(f"{type(node).__name__} is not allowed"),
            )
        # R2: String literal 'now' anywhere in AST
        if isinstance(node, exp.Literal) and node.is_string:
            norm = node.this.strip().lower()
            if norm == "now":
                raise _GuardBlockedError("realtime", _realtime_msg("'now' is not allowed"))
        # R3, R4, R5 on SQLite date/time functions
        if _is_datetime_ast_node(node):
            _validate_datetime_ast_node(node)


# ------------------------------------------------------------ Layers 3–6: SQLite execution helpers

_ALLOWED_AUTHORIZER_ACTIONS: frozenset[int] = frozenset(
    {
        sqlite3.SQLITE_SELECT,
        sqlite3.SQLITE_READ,
        sqlite3.SQLITE_FUNCTION,
        sqlite3.SQLITE_RECURSIVE,
    }
)


def _sqlite_authorizer(
    action: int,
    arg1: str | None,
    arg2: str | None,
    dbname: str | None,
    source: str | None,
) -> int:
    """Layer 4 (`authorizer`): whitelist read-only actions only."""
    del arg1, arg2, dbname, source
    if action in _ALLOWED_AUTHORIZER_ACTIONS:
        return sqlite3.SQLITE_OK
    return sqlite3.SQLITE_DENY


def _missing_db_message(db_path: Path) -> str:
    return f"database not found: {db_path}; run `uv run python -m data.build_db`"


def _open_readonly_connection(db_path: Path) -> sqlite3.Connection:
    """Layer 3 (`readonly`): open SQLite database strictly in URI `mode=ro`."""
    uri = f"{db_path.resolve().as_uri()}?mode=ro"
    return sqlite3.connect(uri, uri=True)


def _normalize_cell(value: Any) -> int | float | str | None:
    """Convert SQLite row cell to a strict JSON scalar (`bytes` -> hex string)."""
    if value is None:
        return None
    if isinstance(value, (bytes, bytearray, memoryview)):
        return bytes(value).hex()
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, str):
        return value
    return str(value)


def execute_on_readonly_db(
    query: str,
    *,
    db_path: Path | None = None,
    use_authorizer: bool = True,
    timeout_s: float | None = None,
    max_rows: int | None = None,
) -> SqlResult:
    """Execute SQL through Layers 3 (`readonly`), 4 (`authorizer`), 5 (`timeout`), 6 (row cap).

    Separated from Layers 1–2 so tests can verify Layer 3 (`use_authorizer=False`) and
    Layer 4 (`use_authorizer=True`) independently on raw DML/PRAGMA/ATTACH statements.
    """
    target_db = db_path if db_path is not None else config.DB_PATH
    budget_s = timeout_s if timeout_s is not None else config.SQL_TIMEOUT_S
    row_limit = max_rows if max_rows is not None else config.SQL_MAX_ROWS

    if not target_db.is_file():
        return SqlResult(status="error", error=_missing_db_message(target_db))

    try:
        conn = _open_readonly_connection(target_db)
    except sqlite3.OperationalError as exc:
        if "unable to open database file" in str(exc).lower():
            return SqlResult(status="error", error=_missing_db_message(target_db))
        return SqlResult(status="error", error=str(exc))

    timed_out = False
    t0 = time.monotonic()

    def _progress_handler() -> int:
        nonlocal timed_out
        if time.monotonic() - t0 > budget_s:
            timed_out = True
            return 1
        return 0

    try:
        if use_authorizer:
            conn.set_authorizer(_sqlite_authorizer)
        conn.set_progress_handler(_progress_handler, 1000)

        cursor = conn.execute(query)
        columns = [desc[0] for desc in (cursor.description or ())]
        raw_rows = cursor.fetchmany(row_limit + 1)
        truncated = len(raw_rows) > row_limit
        capped = raw_rows[:row_limit]
        rows = [[_normalize_cell(cell) for cell in row] for row in capped]
        return SqlResult(
            status="ok",
            columns=columns,
            rows=rows,
            row_count=len(rows),
            truncated=truncated,
            error=None,
            guard_layer=None,
        )
    except sqlite3.DatabaseError as exc:
        msg = str(exc)
        msg_lower = msg.lower()
        if timed_out or "interrupted" in msg_lower:
            return SqlResult(
                status="timeout",
                error=f"query exceeded {budget_s}s and was interrupted",
                guard_layer="timeout",
            )
        if "not authorized" in msg_lower or "authorization denied" in msg_lower:
            return SqlResult(
                status="blocked",
                error=f"blocked by authorizer guard: {msg}",
                guard_layer="authorizer",
            )
        if "readonly" in msg_lower:
            return SqlResult(
                status="blocked",
                error=f"blocked by readonly guard: {msg}",
                guard_layer="readonly",
            )
        return SqlResult(status="error", error=msg, guard_layer=None)
    except sqlite3.Error as exc:
        return SqlResult(status="error", error=str(exc), guard_layer=None)
    finally:
        conn.close()


def _get_schema_sync(db_path: Path | None = None) -> SchemaInfo:
    """Inspect tables and views using an internal `mode=ro` connection (no user authorizer)."""
    target_db = db_path if db_path is not None else config.DB_PATH
    if not target_db.is_file():
        return SchemaInfo(status="error", tables={}, views={}, error=_missing_db_message(target_db))

    try:
        conn = _open_readonly_connection(target_db)
    except sqlite3.OperationalError as exc:
        if "unable to open database file" in str(exc).lower():
            return SchemaInfo(
                status="error", tables={}, views={}, error=_missing_db_message(target_db)
            )
        return SchemaInfo(status="error", tables={}, views={}, error=str(exc))

    try:
        objects = conn.execute(
            "SELECT type, name FROM sqlite_master "
            "WHERE type IN ('table', 'view') AND name NOT LIKE 'sqlite_%' "
            "ORDER BY name"
        ).fetchall()

        tables: dict[str, list[ColumnInfo]] = {}
        views: dict[str, list[ColumnInfo]] = {}
        for obj_type, name in objects:
            escaped = str(name).replace('"', '""')
            pragma_rows = conn.execute(f'PRAGMA table_info("{escaped}")').fetchall()
            cols = [
                ColumnInfo(
                    name=str(row[1]),
                    type=str(row[2] or ""),
                    notnull=bool(row[3]),
                    pk=bool(row[5]),
                )
                for row in pragma_rows
            ]
            if obj_type == "table":
                tables[str(name)] = cols
            else:
                views[str(name)] = cols

        return SchemaInfo(status="ok", tables=tables, views=views, error=None)
    except sqlite3.Error as exc:
        return SchemaInfo(status="error", tables={}, views={}, error=str(exc))
    finally:
        conn.close()


# -------------------------------------------------------------------------------- MCP tools


@mcp.tool()
async def get_schema() -> SchemaInfo:
    """List all tables and views (with column types and primary keys) in `ops.db`."""
    try:
        return await asyncio.to_thread(_get_schema_sync)
    except Exception as exc:
        logger.exception("Unexpected error in get_schema")
        return SchemaInfo(status="error", tables={}, views={}, error=f"{type(exc).__name__}: {exc}")


@mcp.tool()
async def get_as_of_date() -> AsOfDate:
    """Return the fixed reference timestamp `AS_OF_DATE` for Track B.

    Mọi khái niệm 'hôm nay / hiện tại' trong Track B = AS_OF_DATE; không dùng `'now'`/`CURRENT_*`.
    Every concept of 'today / now / current time' in Track B equals `AS_OF_DATE`;
    never use `'now'`, `CURRENT_DATE`, `CURRENT_TIME`, or `CURRENT_TIMESTAMP` in SQL.
    """
    try:
        return AsOfDate(status="ok", as_of_date=config.AS_OF_DATE, error=None)
    except Exception as exc:
        logger.exception("Unexpected error in get_as_of_date")
        return AsOfDate(status="error", as_of_date=None, error=f"{type(exc).__name__}: {exc}")


@mcp.tool()
async def run_readonly_sql(query: str) -> SqlResult:
    """Execute a read-only SQLite `SELECT` query against `ops.db` through the 6-layer guard.

    Returns up to `SQL_MAX_ROWS` (50) rows with `truncated=True` if more rows exist.
    Never use `'now'` or `CURRENT_*`; pass `AS_OF_DATE` from `get_as_of_date()` instead.
    """
    try:
        try:
            stmt, tokens = check_parse_guard(query)
            check_realtime_guard(stmt, tokens)
        except _GuardBlockedError as blocked:
            return SqlResult(
                status="blocked",
                columns=[],
                rows=[],
                row_count=0,
                truncated=False,
                error=blocked.message,
                guard_layer=blocked.layer,
            )

        return await asyncio.to_thread(execute_on_readonly_db, query)
    except Exception as exc:
        logger.exception("Unexpected error in run_readonly_sql")
        return SqlResult(
            status="error",
            columns=[],
            rows=[],
            row_count=0,
            truncated=False,
            error=f"{type(exc).__name__}: {exc}",
            guard_layer=None,
        )


def main() -> None:
    level = getattr(logging, config.LOG_LEVEL.upper(), logging.INFO)
    logging.basicConfig(
        stream=sys.stderr,
        level=level,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        force=True,
    )
    mcp.run(transport="stdio")


if __name__ == "__main__":
    main()
