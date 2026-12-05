"""Comprehensive tests for `data/build_db.py` and `src/mcp_servers/sql_server.py`.

Covers 100% of SPEC.md §2.5 (6-layer guard matrix, ok queries, timeout + non-blocking
event loop, truncation at 50 rows, missing DB error, build_db CSV loading & invariants,
and @pytest.mark.needs_db for the real Olist database).
"""

from __future__ import annotations

import asyncio
import csv
import sqlite3
import time
from pathlib import Path

import pytest

from data.build_db import TABLE_SPECS, build_database
from data.build_db import main as build_db_main
from src import config
from src.mcp_servers.sql_server import (
    execute_on_readonly_db,
    get_as_of_date,
    get_schema,
    run_readonly_sql,
)


def _write_csv(
    path: Path, headers: list[str], rows: list[list[object]], *, bom: bool = False
) -> None:
    encoding = "utf-8-sig" if bom else "utf-8"
    with path.open("w", encoding=encoding, newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(headers)
        writer.writerows(rows)


def write_olist_csv_fixture(
    csv_dir: Path,
    *,
    n_orders: int = 65,
    max_purchase_ts: str = config.AS_OF_DATE,
) -> None:
    """Write a complete, realistic mini-Olist CSV directory (>= 60 orders by default)."""
    csv_dir.mkdir(parents=True, exist_ok=True)

    # 1. category_translation (with UTF-8 BOM to test BOM handling per SPEC.md §2.6)
    _write_csv(
        csv_dir / "product_category_name_translation.csv",
        ["product_category_name", "product_category_name_english"],
        [
            ["beleza_saude", "health_beauty"],
            ["informatica_acessorios", "computers_accessories"],
        ],
        bom=True,
    )

    # 2. products (keep original Olist typo columns `product_name_lenght`, etc. + empty -> NULL)
    _write_csv(
        csv_dir / "olist_products_dataset.csv",
        [
            "product_id",
            "product_category_name",
            "product_name_lenght",
            "product_description_lenght",
            "product_photos_qty",
            "product_weight_g",
            "product_length_cm",
            "product_height_cm",
            "product_width_cm",
        ],
        [
            ["prod_1", "beleza_saude", "45", "320", "2", "500.0", "20.0", "10.0", "15.0"],
            ["prod_2", "informatica_acessorios", "", "", "", "1200.5", "30.0", "12.0", "22.0"],
        ],
    )

    # 3. sellers (leading zero in zip code must stay TEXT)
    _write_csv(
        csv_dir / "olist_sellers_dataset.csv",
        ["seller_id", "seller_zip_code_prefix", "seller_city", "seller_state"],
        [
            ["seller_1", "01310", "sao paulo", "SP"],
            ["seller_2", "20040", "rio de janeiro", "RJ"],
        ],
    )

    # 4. customers (leading zero in zip code must stay TEXT)
    customers_rows = [
        [f"cust_{i:03d}", f"uniq_{i:03d}", f"{i:05d}", "sao paulo", "SP"]
        for i in range(1, n_orders + 1)
    ]
    _write_csv(
        csv_dir / "olist_customers_dataset.csv",
        [
            "customer_id",
            "customer_unique_id",
            "customer_zip_code_prefix",
            "customer_city",
            "customer_state",
        ],
        customers_rows,
    )

    # 5. orders:
    # - ord_001: delivered ON TIME (2018-01-10 -> delivered 2018-01-15, est 2018-01-20)
    #            AND has 2 items + 3 payments to test v_order_value CTE non-duplication.
    # - ord_002: delivered LATE (2018-02-01 -> delivered 2018-02-15, est 2018-02-10).
    # - ord_003: shipped / NOT YET DELIVERED (delivered_customer_date == "" -> NULL).
    # - ord_004..ord_{n-1}: delivered orders.
    # - ord_{n}: last order with order_purchase_timestamp == max_purchase_ts (AS_OF_DATE).
    orders_rows: list[list[object]] = [
        [
            "ord_001",
            "cust_001",
            "delivered",
            "2018-01-10 10:00:00",
            "2018-01-10 10:15:00",
            "2018-01-11 12:00:00",
            "2018-01-15 10:00:00",
            "2018-01-20 00:00:00",
        ],
        [
            "ord_002",
            "cust_002",
            "delivered",
            "2018-02-01 08:00:00",
            "2018-02-01 08:30:00",
            "2018-02-02 09:00:00",
            "2018-02-15 08:00:00",
            "2018-02-10 00:00:00",
        ],
        [
            "ord_003",
            "cust_003",
            "shipped",
            "2018-03-01 12:00:00",
            "2018-03-01 12:10:00",
            "2018-03-02 15:00:00",
            "",
            "2018-03-15 00:00:00",
        ],
    ]
    for i in range(4, n_orders):
        day = (i % 28) + 1
        orders_rows.append(
            [
                f"ord_{i:03d}",
                f"cust_{i:03d}",
                "delivered",
                f"2018-05-{day:02d} 09:00:00",
                f"2018-05-{day:02d} 09:30:00",
                f"2018-05-{day:02d} 18:00:00",
                f"2018-06-{day:02d} 09:00:00",
                f"2018-06-{day:02d} 00:00:00",
            ]
        )
    orders_rows.append(
        [
            f"ord_{n_orders:03d}",
            f"cust_{n_orders:03d}",
            "canceled",
            max_purchase_ts,
            "",
            "",
            "",
            "2018-11-01 00:00:00",
        ]
    )
    _write_csv(
        csv_dir / "olist_orders_dataset.csv",
        [
            "order_id",
            "customer_id",
            "order_status",
            "order_purchase_timestamp",
            "order_approved_at",
            "order_delivered_carrier_date",
            "order_delivered_customer_date",
            "order_estimated_delivery_date",
        ],
        orders_rows,
    )

    # 6. order_items (ord_001 has 2 items: 100+50=150 price, 10+20=30 freight => 180 total)
    items_rows: list[list[object]] = [
        ["ord_001", "1", "prod_1", "seller_1", "2018-01-14 00:00:00", "100.00", "10.00"],
        ["ord_001", "2", "prod_2", "seller_2", "2018-01-14 00:00:00", "50.00", "20.00"],
    ]
    for i in range(2, n_orders):
        items_rows.append(
            [f"ord_{i:03d}", "1", "prod_1", "seller_1", "2018-06-01 00:00:00", "40.00", "8.50"]
        )
    _write_csv(
        csv_dir / "olist_order_items_dataset.csv",
        [
            "order_id",
            "order_item_id",
            "product_id",
            "seller_id",
            "shipping_limit_date",
            "price",
            "freight_value",
        ],
        items_rows,
    )

    # 7. order_payments (ord_001 has 3 payments: 60+60+60=180)
    payments_rows: list[list[object]] = [
        ["ord_001", "1", "credit_card", "2", "60.00"],
        ["ord_001", "2", "voucher", "1", "60.00"],
        ["ord_001", "3", "voucher", "1", "60.00"],
    ]
    for i in range(2, n_orders + 1):
        payments_rows.append([f"ord_{i:03d}", "1", "boleto", "1", "48.50"])
    _write_csv(
        csv_dir / "olist_order_payments_dataset.csv",
        [
            "order_id",
            "payment_sequential",
            "payment_type",
            "payment_installments",
            "payment_value",
        ],
        payments_rows,
    )

    # 8. order_reviews (duplicate review_id allowed because order_reviews has NO PK)
    _write_csv(
        csv_dir / "olist_order_reviews_dataset.csv",
        [
            "review_id",
            "order_id",
            "review_score",
            "review_comment_title",
            "review_comment_message",
            "review_creation_date",
            "review_answer_timestamp",
        ],
        [
            [
                "rev_dup",
                "ord_001",
                "5",
                "Ótimo",
                "Chegou antes do prazo!",
                "2018-01-16 00:00:00",
                "2018-01-17 10:00:00",
            ],
            [
                "rev_dup",
                "ord_002",
                "1",
                "",
                "Produto atrasou muito.",
                "2018-02-16 00:00:00",
                "",
            ],
        ],
    )

    # Extra file that MUST be ignored (SPEC.md §2.6: do not load geolocation)
    _write_csv(
        csv_dir / "olist_geolocation_dataset.csv",
        ["geolocation_zip_code_prefix", "geolocation_lat", "geolocation_lng"],
        [["01310", "-23.56", "-46.65"]],
    )


@pytest.fixture(scope="module")
def built_fixture_db(tmp_path_factory: pytest.TempPathFactory) -> Path:
    base = tmp_path_factory.mktemp("olist_fixture")
    csv_dir = base / "csv"
    db_path = base / "ops.db"
    write_olist_csv_fixture(csv_dir, n_orders=65)
    build_database(csv_dir=csv_dir, db_path=db_path, expected_as_of_date=config.AS_OF_DATE)
    return db_path


@pytest.fixture
def olist_db(built_fixture_db: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setattr(config, "DB_PATH", built_fixture_db)
    monkeypatch.setenv("OPS_DB_PATH", str(built_fixture_db))
    return built_fixture_db


# ===================================================================== 1. Tools: metadata & schema


async def test_get_as_of_date() -> None:
    res = await get_as_of_date()
    assert res.status == "ok"
    assert res.as_of_date == config.AS_OF_DATE
    assert res.error is None
    doc = get_as_of_date.__doc__ or ""
    assert "AS_OF_DATE" in doc
    assert "'now'" in doc
    assert "CURRENT_" in doc


async def test_get_schema_tables_and_views(olist_db: Path) -> None:
    info = await get_schema()
    assert info.status == "ok"
    assert info.error is None

    expected_tables = {spec.name for spec in TABLE_SPECS}
    assert set(info.tables.keys()) == expected_tables
    assert set(info.views.keys()) == {"v_order_delivery", "v_order_value"}
    assert not any(name.startswith("sqlite_") for name in (*info.tables, *info.views))

    # Original typo column names preserved in `products`
    product_cols = [c.name for c in info.tables["products"]]
    assert "product_name_lenght" in product_cols
    assert "product_description_lenght" in product_cols

    # Primary key metadata: orders has PK order_id; order_items composite PK; order_reviews no PK
    orders_pk = [c.name for c in info.tables["orders"] if c.pk]
    assert orders_pk == ["order_id"]
    items_pk = [c.name for c in info.tables["order_items"] if c.pk]
    assert items_pk == ["order_id", "order_item_id"]
    reviews_pk = [c.name for c in info.tables["order_reviews"] if c.pk]
    assert reviews_pk == []


# ========================================================= 2. SPEC §2.5 Blocked matrix (Layers 1–4)


@pytest.mark.parametrize(
    "query",
    [
        "DELETE FROM orders",
        "WITH x AS (SELECT 1) DELETE FROM orders",
        "INSERT INTO orders(order_id) VALUES ('x')",
        "UPDATE orders SET order_status='x'",
        "DROP TABLE orders",
        "CREATE TABLE t(x)",
        "ALTER TABLE orders ADD COLUMN extra TEXT",
        "SELECT 1; DELETE FROM orders",
        "SELECT 1; SELECT 2",
        "ATTACH DATABASE 'x.db' AS x",
        "DETACH DATABASE x",
        "PRAGMA table_info(orders)",
        "SELECT * FROM pragma_table_info('orders')",
        "SELECT pragma_table_info('orders')",
        "SELECT * FROM pragma_database_list",
        "BEGIN TRANSACTION",
        "VACUUM",
        "REINDEX",
        "EXPLAIN SELECT 1",
        "VALUES (1, 2)",
        "",
        "   ",
        "\n\t  ",
        ";",
        "SELEC x",
        "SELECT FROM",
        "SELECT 'unclosed",
    ],
)
async def test_layer1_parse_guard_blocks(
    query: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Point DB_PATH at a non-existent file to prove Layer 1 runs with 0 DB I/O.
    monkeypatch.setattr(config, "DB_PATH", tmp_path / "should_not_be_opened.db")
    res = await run_readonly_sql(query)
    assert res.status == "blocked"
    assert res.guard_layer == "parse"
    assert res.columns == []
    assert res.rows == []
    assert res.row_count == 0
    assert res.truncated is False
    assert res.error is not None and "parse" in res.error


@pytest.mark.parametrize(
    "query",
    [
        # R1: CURRENT_DATE / CURRENT_TIME / CURRENT_TIMESTAMP / CURRENT_DATETIME
        "SELECT CURRENT_DATE",
        "SELECT current_time",
        "SELECT CURRENT_TIMESTAMP",
        "SELECT CURRENT_DATETIME",
        # R2: 'now' string literal variants (case, whitespace, SQLite DQS double-quotes)
        "SELECT date('now')",
        "SELECT DATE('NOW')",
        "SELECT datetime( ' now ' )",
        "SELECT time('Now')",
        'SELECT date("now")',
        "SELECT julianday('now') - julianday(order_purchase_timestamp) FROM orders",
        "SELECT strftime('%Y', 'now')",
        "SELECT unixepoch('now')",
        "SELECT * FROM orders WHERE order_purchase_timestamp > date('now', '-30 days')",
        "WITH t AS (SELECT date('now') AS d) SELECT d FROM t",
        (
            "SELECT * FROM orders WHERE order_id IN "
            "(SELECT order_id FROM orders WHERE date('now') > '2018')"
        ),
        # R3: zero-arg date/time/datetime/julianday/unixepoch & 1-arg strftime
        "SELECT date()",
        "SELECT time()",
        "SELECT datetime()",
        "SELECT julianday()",
        "SELECT unixepoch()",
        "SELECT strftime('%Y-%m-%d')",
        # R4: dynamic / non-whitelisted time-value expressions
        "SELECT date('n' || 'ow')",
        "SELECT date(lower('NOW'))",
        "SELECT date(lower('2018-01-01'))",
        "SELECT date((SELECT 'now'))",
        "SELECT date((SELECT '2018-01-01'))",
        "SELECT date(char(110,111,119))",
        "SELECT strftime('%Y', 'n' || 'ow')",
        "SELECT julianday('n' || 'ow')",
        "SELECT unixepoch(char(110,111,119))",
        "SELECT timediff(order_purchase_timestamp, lower('2018-01-01')) FROM orders",
        # R5: 'localtime' / 'utc' modifiers & 'subsec'/'subsecond' as implicit-now time-value
        "SELECT date(order_purchase_timestamp, 'localtime') FROM orders",
        "SELECT datetime(order_purchase_timestamp, 'UTC') FROM orders",
        "SELECT strftime('%Y', order_purchase_timestamp, 'localtime') FROM orders",
        "SELECT date('2018-10-17', 'local' || 'time')",
        "SELECT date('subsec')",
        "SELECT time('subsecond')",
        "SELECT datetime('subsec')",
        "SELECT datetime(' SUBSECOND ')",
        'SELECT datetime("subsec")',
        "SELECT julianday('subsec')",
        "SELECT unixepoch('subsec')",
        "SELECT strftime('%f', 'subsec')",
        "SELECT timediff('subsec', order_purchase_timestamp) FROM orders",
        "SELECT timediff(order_purchase_timestamp, 'subsecond') FROM orders",
    ],
)
async def test_layer2_realtime_guard_blocks(
    query: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Point DB_PATH at a non-existent file to prove Layer 2 also runs with 0 DB I/O.
    monkeypatch.setattr(config, "DB_PATH", tmp_path / "should_not_be_opened.db")
    res = await run_readonly_sql(query)
    assert res.status == "blocked"
    assert res.guard_layer == "realtime"
    assert res.columns == []
    assert res.rows == []
    assert res.row_count == 0
    assert res.truncated is False
    assert res.error is not None and config.AS_OF_DATE in res.error


@pytest.mark.parametrize(
    "raw_sql",
    [
        "ATTACH DATABASE ':memory:' AS x",
        "PRAGMA table_info(orders)",
        "SELECT * FROM pragma_table_info('orders')",
        "INSERT INTO orders(order_id) VALUES ('hack')",
        "DELETE FROM orders",
    ],
)
def test_layer4_authorizer_blocks_directly_when_layers_1_2_bypassed(
    olist_db: Path, raw_sql: str
) -> None:
    res = execute_on_readonly_db(raw_sql, db_path=olist_db, use_authorizer=True)
    assert res.status == "blocked"
    assert res.guard_layer == "authorizer"
    assert res.error is not None and "authorizer" in res.error


@pytest.mark.parametrize(
    "raw_sql",
    [
        "INSERT INTO orders(order_id) VALUES ('hack')",
        "UPDATE orders SET order_status = 'hacked'",
        "DELETE FROM orders",
        "CREATE TABLE injected(x INTEGER)",
        "DROP TABLE orders",
    ],
)
def test_layer3_readonly_blocks_directly_without_authorizer(olist_db: Path, raw_sql: str) -> None:
    res = execute_on_readonly_db(raw_sql, db_path=olist_db, use_authorizer=False)
    assert res.status == "blocked"
    assert res.guard_layer == "readonly"
    assert res.error is not None and "readonly" in res.error


# ================================================================ 3. SPEC §2.5 Allowed (`ok`) cases


@pytest.mark.parametrize(
    "query",
    [
        "SELECT date(order_purchase_timestamp) FROM orders LIMIT 5",
        (
            "SELECT julianday('2018-10-17 17:30:18') - julianday(order_delivered_customer_date) "
            "FROM orders WHERE order_delivered_customer_date IS NOT NULL LIMIT 5"
        ),
        "SELECT date(order_purchase_timestamp, '+7 days') FROM orders LIMIT 5",
        "SELECT datetime('2018-10-17 17:30:18', 'subsec')",
        "SELECT unixepoch('2018-10-17 17:30:18', 'subsecond')",
        "SELECT strftime('%f', order_purchase_timestamp, 'subsec') FROM orders LIMIT 5",
        "SELECT strftime('%Y-%m', order_purchase_timestamp) FROM orders LIMIT 5",
        "SELECT strftime('%Y', date(order_purchase_timestamp)) FROM orders LIMIT 5",
        (
            "WITH t AS (SELECT order_status, COUNT(*) AS n FROM orders GROUP BY order_status) "
            "SELECT * FROM t"
        ),
        (
            "WITH RECURSIVE c(x) AS (SELECT 1 UNION ALL SELECT x + 1 FROM c WHERE x < 5) "
            "SELECT x FROM c"
        ),
        "SELECT 'delivered' AS s UNION SELECT 'shipped' AS s",
        "SELECT * FROM v_order_delivery LIMIT 10",
        "SELECT * FROM v_order_value LIMIT 10",
    ],
)
async def test_allowed_queries_succeed(olist_db: Path, query: str) -> None:
    res = await run_readonly_sql(query)
    assert res.status == "ok", f"Unexpected error for {query!r}: {res.error}"
    assert res.guard_layer is None
    assert res.error is None
    assert res.row_count == len(res.rows)
    assert res.row_count > 0


async def test_views_semantics_and_no_join_multiplication(olist_db: Path) -> None:
    # v_order_delivery: ord_001 on time (is_late=0, delivery_days=5.0, delay_days=-110/24),
    # ord_002 late (is_late=1), ord_003 undelivered (delivery_days/delay_days/is_late all NULL).
    delivery = await run_readonly_sql(
        "SELECT order_id, delivery_days, delay_days, is_late "
        "FROM v_order_delivery WHERE order_id IN ('ord_001', 'ord_002', 'ord_003') "
        "ORDER BY order_id"
    )
    assert delivery.status == "ok"
    by_id = {row[0]: row[1:] for row in delivery.rows}
    assert by_id["ord_001"] == [pytest.approx(5.0), pytest.approx(-110.0 / 24.0), 0]
    assert by_id["ord_002"][2] == 1
    assert by_id["ord_003"] == [None, None, None]

    # v_order_value: ord_001 has 2 items (100+50=150, freight 10+20=30 => 180) and 3 payments (180).
    # Naive join would multiply items by 3 (450) and payments by 2 (360).
    val = await run_readonly_sql(
        "SELECT n_items, items_total, freight_total, order_total, payment_total "
        "FROM v_order_value WHERE order_id = 'ord_001'"
    )
    assert val.status == "ok"
    assert val.rows == [
        [2, pytest.approx(150.0), pytest.approx(30.0), pytest.approx(180.0), pytest.approx(180.0)]
    ]

    # Canceled order with 0 items still appears with 0 totals
    empty_ord = await run_readonly_sql(
        "SELECT n_items, items_total, freight_total, order_total, payment_total "
        "FROM v_order_value WHERE order_id = 'ord_065'"
    )
    assert empty_ord.status == "ok"
    assert empty_ord.rows == [[0, 0.0, 0.0, 0.0, pytest.approx(48.5)]]


async def test_bytes_normalized_to_hex_and_sql_error_status(olist_db: Path) -> None:
    blob_res = await run_readonly_sql("SELECT X'deadbeef' AS payload")
    assert blob_res.status == "ok"
    assert blob_res.rows == [["deadbeef"]]

    err_res = await run_readonly_sql("SELECT order_date FROM orders")
    assert err_res.status == "error"
    assert err_res.guard_layer is None
    assert err_res.error is not None and "no such column" in err_res.error.lower()


async def test_readonly_uri_handles_special_chars_in_db_path(
    built_fixture_db: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    special_path = tmp_path / "dir with space" / "ops#test.db"
    special_path.parent.mkdir(parents=True, exist_ok=True)
    special_path.write_bytes(built_fixture_db.read_bytes())
    monkeypatch.setattr(config, "DB_PATH", special_path)

    res = await run_readonly_sql("SELECT COUNT(*) FROM orders")
    assert res.status == "ok"
    assert res.rows == [[65]]


# ===================================================== 4. Layer 5 Timeout & Non-blocking event loop


async def test_layer5_timeout_and_event_loop_not_blocked(olist_db: Path) -> None:
    ticks = 0
    done = asyncio.Event()

    async def ticker() -> None:
        nonlocal ticks
        while not done.is_set():
            await asyncio.sleep(0.05)
            ticks += 1

    infinite_cte = (
        "WITH RECURSIVE c(x) AS (SELECT 1 UNION ALL SELECT x + 1 FROM c) SELECT count(*) FROM c"
    )
    ticker_task = asyncio.create_task(ticker())
    t0 = time.monotonic()
    try:
        res = await run_readonly_sql(infinite_cte)
    finally:
        done.set()
        await ticker_task
    elapsed = time.monotonic() - t0

    assert res.status == "timeout"
    assert res.guard_layer == "timeout"
    assert res.rows == []
    assert res.row_count == 0
    assert elapsed < config.SQL_TIMEOUT_S + 1.5
    assert elapsed >= config.SQL_TIMEOUT_S * 0.8
    # Event loop remained responsive while SQLite ran in worker thread
    assert ticks >= 10


# ====================================================================== 5. Layer 6 Row cap (50)


async def test_layer6_row_cap_and_truncated_flag(olist_db: Path) -> None:
    # Fixture has 65 orders (> 50)
    all_rows = await run_readonly_sql("SELECT order_id FROM orders ORDER BY order_id")
    assert all_rows.status == "ok"
    assert all_rows.row_count == config.SQL_MAX_ROWS == 50
    assert len(all_rows.rows) == 50
    assert all_rows.truncated is True
    assert all_rows.guard_layer is None

    # Exactly 50 rows -> truncated must be False
    exact_50 = await run_readonly_sql("SELECT order_id FROM orders ORDER BY order_id LIMIT 50")
    assert exact_50.status == "ok"
    assert exact_50.row_count == 50
    assert exact_50.truncated is False

    # 51 rows -> truncated must be True, returning 50
    limit_51 = await run_readonly_sql("SELECT order_id FROM orders ORDER BY order_id LIMIT 51")
    assert limit_51.status == "ok"
    assert limit_51.row_count == 50
    assert limit_51.truncated is True


# =========================================================================== 6. Missing database


async def test_missing_database_returns_clear_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    missing = tmp_path / "missing_ops.db"
    monkeypatch.setattr(config, "DB_PATH", missing)

    schema_res = await get_schema()
    assert schema_res.status == "error"
    assert schema_res.tables == {}
    assert schema_res.views == {}
    assert schema_res.error is not None
    assert str(missing) in schema_res.error
    assert "uv run python -m data.build_db" in schema_res.error

    sql_res = await run_readonly_sql("SELECT * FROM orders")
    assert sql_res.status == "error"
    assert sql_res.guard_layer is None
    assert sql_res.error is not None
    assert str(missing) in sql_res.error
    assert "uv run python -m data.build_db" in sql_res.error


# ===================================================================== 7. `data/build_db.py` tests


def test_build_db_csv_loading_invariants_and_cli(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    csv_dir = tmp_path / "csv"
    db_path = tmp_path / "ops.db"
    write_olist_csv_fixture(csv_dir, n_orders=10)
    monkeypatch.setattr(config, "DB_PATH", db_path)

    exit_code = build_db_main(["--csv-dir", str(csv_dir)])
    assert exit_code == 0
    assert db_path.is_file()
    assert not db_path.with_name("ops.db.tmp").exists()

    out = capsys.readouterr().out
    assert "SHA-256:" in out
    assert "orders: 10" in out

    with sqlite3.connect(db_path) as conn:
        # Zip code preserved leading zero as TEXT
        zip_val = conn.execute(
            "SELECT seller_zip_code_prefix FROM sellers WHERE seller_id = 'seller_1'"
        ).fetchone()[0]
        assert zip_val == "01310"
        assert isinstance(zip_val, str)

        # Empty string in CSV became SQL NULL
        null_check = conn.execute(
            "SELECT product_name_lenght FROM products WHERE product_id = 'prod_2'"
        ).fetchone()[0]
        assert null_check is None

        # BOM stripped cleanly from category_translation header and first value
        cat = conn.execute(
            "SELECT product_category_name_english FROM category_translation "
            "WHERE product_category_name = 'beleza_saude'"
        ).fetchone()[0]
        assert cat == "health_beauty"

        # Geolocation CSV was NOT loaded
        tables = {
            r[0]
            for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
        }
        assert "geolocation" not in tables
        assert "olist_geolocation_dataset" not in tables

        # 7 required indexes exist
        indexes = {
            r[0]
            for r in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='index' AND name LIKE 'idx_%'"
            ).fetchall()
        }
        assert len(indexes) == 7


def test_build_db_fails_loudly_on_as_of_date_mismatch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    csv_dir = tmp_path / "csv"
    db_path = tmp_path / "ops.db"
    write_olist_csv_fixture(csv_dir, n_orders=5, max_purchase_ts="2018-10-17 00:00:00")
    monkeypatch.setattr(config, "DB_PATH", db_path)

    exit_code = build_db_main(["--csv-dir", str(csv_dir)])
    assert exit_code != 0
    assert not db_path.exists()
    assert not db_path.with_name("ops.db.tmp").exists()


def test_build_db_fails_loudly_on_pk_violation(tmp_path: Path) -> None:
    csv_dir = tmp_path / "csv"
    db_path = tmp_path / "ops.db"
    write_olist_csv_fixture(csv_dir, n_orders=5)

    # Inject duplicate primary key into category_translation
    _write_csv(
        csv_dir / "product_category_name_translation.csv",
        ["product_category_name", "product_category_name_english"],
        [
            ["beleza_saude", "health_beauty"],
            ["beleza_saude", "duplicate_pk"],
        ],
    )
    with pytest.raises(sqlite3.IntegrityError):
        build_database(csv_dir=csv_dir, db_path=db_path, expected_as_of_date=config.AS_OF_DATE)
    assert not db_path.exists()
    assert not db_path.with_name("ops.db.tmp").exists()


def test_build_db_without_credentials_exits_nonzero_with_guidance(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    empty_cfg = tmp_path / "empty_kaggle"
    empty_cfg.mkdir()
    monkeypatch.setenv("KAGGLE_CONFIG_DIR", str(empty_cfg))
    monkeypatch.delenv("KAGGLE_USERNAME", raising=False)
    monkeypatch.delenv("KAGGLE_KEY", raising=False)
    monkeypatch.delenv("KAGGLE_API_TOKEN", raising=False)
    monkeypatch.setattr(config, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(config, "DB_PATH", tmp_path / "ops.db")

    exit_code = build_db_main([])
    assert exit_code != 0
    err = capsys.readouterr().err
    assert "kaggle.json" in err
    assert "--csv-dir" in err


# ====================================================== 8. Real `ops.db` (@pytest.mark.needs_db)


@pytest.mark.needs_db
async def test_real_olist_db_invariants() -> None:
    res = await run_readonly_sql("SELECT MAX(order_purchase_timestamp) AS max_ts FROM orders")
    assert res.status == "ok"
    assert res.rows == [[config.AS_OF_DATE]]

    schema = await get_schema()
    assert schema.status == "ok"
    assert len(schema.tables) == 8
    assert set(schema.views) == {"v_order_delivery", "v_order_value"}
