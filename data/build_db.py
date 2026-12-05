"""Build the Track B SQLite database (`ops.db`) from Olist Brazilian E-Commerce CSVs.

Usage:
    uv run python -m data.build_db [--csv-dir <dir>]

See SPEC.md §2.6 for table schemas, indexes, views, and invariants.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import os
import sqlite3
import sys
import types
from dataclasses import dataclass
from pathlib import Path

from src import config

KAGGLE_DATASET_SLUG = "olistbr/brazilian-ecommerce"


@dataclass(frozen=True)
class TableSpec:
    name: str
    csv_filename: str
    columns: tuple[tuple[str, str], ...]
    ddl: str


TABLE_SPECS: tuple[TableSpec, ...] = (
    TableSpec(
        name="orders",
        csv_filename="olist_orders_dataset.csv",
        columns=(
            ("order_id", "TEXT"),
            ("customer_id", "TEXT"),
            ("order_status", "TEXT"),
            ("order_purchase_timestamp", "TEXT"),
            ("order_approved_at", "TEXT"),
            ("order_delivered_carrier_date", "TEXT"),
            ("order_delivered_customer_date", "TEXT"),
            ("order_estimated_delivery_date", "TEXT"),
        ),
        ddl="""
        CREATE TABLE orders (
            order_id TEXT NOT NULL PRIMARY KEY,
            customer_id TEXT,
            order_status TEXT,
            order_purchase_timestamp TEXT,
            order_approved_at TEXT,
            order_delivered_carrier_date TEXT,
            order_delivered_customer_date TEXT,
            order_estimated_delivery_date TEXT
        )
        """,
    ),
    TableSpec(
        name="order_items",
        csv_filename="olist_order_items_dataset.csv",
        columns=(
            ("order_id", "TEXT"),
            ("order_item_id", "INTEGER"),
            ("product_id", "TEXT"),
            ("seller_id", "TEXT"),
            ("shipping_limit_date", "TEXT"),
            ("price", "REAL"),
            ("freight_value", "REAL"),
        ),
        ddl="""
        CREATE TABLE order_items (
            order_id TEXT NOT NULL,
            order_item_id INTEGER NOT NULL,
            product_id TEXT,
            seller_id TEXT,
            shipping_limit_date TEXT,
            price REAL,
            freight_value REAL,
            PRIMARY KEY (order_id, order_item_id)
        )
        """,
    ),
    TableSpec(
        name="order_payments",
        csv_filename="olist_order_payments_dataset.csv",
        columns=(
            ("order_id", "TEXT"),
            ("payment_sequential", "INTEGER"),
            ("payment_type", "TEXT"),
            ("payment_installments", "INTEGER"),
            ("payment_value", "REAL"),
        ),
        ddl="""
        CREATE TABLE order_payments (
            order_id TEXT NOT NULL,
            payment_sequential INTEGER NOT NULL,
            payment_type TEXT,
            payment_installments INTEGER,
            payment_value REAL,
            PRIMARY KEY (order_id, payment_sequential)
        )
        """,
    ),
    TableSpec(
        name="order_reviews",
        csv_filename="olist_order_reviews_dataset.csv",
        columns=(
            ("review_id", "TEXT"),
            ("order_id", "TEXT"),
            ("review_score", "INTEGER"),
            ("review_comment_title", "TEXT"),
            ("review_comment_message", "TEXT"),
            ("review_creation_date", "TEXT"),
            ("review_answer_timestamp", "TEXT"),
        ),
        # No primary key: review_id has duplicates in the raw Olist dataset (SPEC.md §2.6).
        ddl="""
        CREATE TABLE order_reviews (
            review_id TEXT,
            order_id TEXT,
            review_score INTEGER,
            review_comment_title TEXT,
            review_comment_message TEXT,
            review_creation_date TEXT,
            review_answer_timestamp TEXT
        )
        """,
    ),
    TableSpec(
        name="customers",
        csv_filename="olist_customers_dataset.csv",
        columns=(
            ("customer_id", "TEXT"),
            ("customer_unique_id", "TEXT"),
            ("customer_zip_code_prefix", "TEXT"),
            ("customer_city", "TEXT"),
            ("customer_state", "TEXT"),
        ),
        ddl="""
        CREATE TABLE customers (
            customer_id TEXT NOT NULL PRIMARY KEY,
            customer_unique_id TEXT,
            customer_zip_code_prefix TEXT,
            customer_city TEXT,
            customer_state TEXT
        )
        """,
    ),
    TableSpec(
        name="sellers",
        csv_filename="olist_sellers_dataset.csv",
        columns=(
            ("seller_id", "TEXT"),
            ("seller_zip_code_prefix", "TEXT"),
            ("seller_city", "TEXT"),
            ("seller_state", "TEXT"),
        ),
        ddl="""
        CREATE TABLE sellers (
            seller_id TEXT NOT NULL PRIMARY KEY,
            seller_zip_code_prefix TEXT,
            seller_city TEXT,
            seller_state TEXT
        )
        """,
    ),
    TableSpec(
        name="products",
        csv_filename="olist_products_dataset.csv",
        columns=(
            ("product_id", "TEXT"),
            ("product_category_name", "TEXT"),
            ("product_name_lenght", "INTEGER"),
            ("product_description_lenght", "INTEGER"),
            ("product_photos_qty", "INTEGER"),
            ("product_weight_g", "REAL"),
            ("product_length_cm", "REAL"),
            ("product_height_cm", "REAL"),
            ("product_width_cm", "REAL"),
        ),
        ddl="""
        CREATE TABLE products (
            product_id TEXT NOT NULL PRIMARY KEY,
            product_category_name TEXT,
            product_name_lenght INTEGER,
            product_description_lenght INTEGER,
            product_photos_qty INTEGER,
            product_weight_g REAL,
            product_length_cm REAL,
            product_height_cm REAL,
            product_width_cm REAL
        )
        """,
    ),
    TableSpec(
        name="category_translation",
        csv_filename="product_category_name_translation.csv",
        columns=(
            ("product_category_name", "TEXT"),
            ("product_category_name_english", "TEXT"),
        ),
        ddl="""
        CREATE TABLE category_translation (
            product_category_name TEXT NOT NULL PRIMARY KEY,
            product_category_name_english TEXT
        )
        """,
    ),
)

INDEX_DDL: tuple[str, ...] = (
    "CREATE INDEX idx_orders_customer_id ON orders(customer_id)",
    "CREATE INDEX idx_orders_order_purchase_timestamp ON orders(order_purchase_timestamp)",
    "CREATE INDEX idx_order_items_order_id ON order_items(order_id)",
    "CREATE INDEX idx_order_items_product_id ON order_items(product_id)",
    "CREATE INDEX idx_order_items_seller_id ON order_items(seller_id)",
    "CREATE INDEX idx_order_payments_order_id ON order_payments(order_id)",
    "CREATE INDEX idx_order_reviews_order_id ON order_reviews(order_id)",
)

VIEW_DDL: tuple[str, ...] = (
    """
    CREATE VIEW v_order_delivery AS
    SELECT
        order_id,
        customer_id,
        order_status,
        order_purchase_timestamp,
        order_delivered_customer_date,
        order_estimated_delivery_date,
        julianday(order_delivered_customer_date)
            - julianday(order_purchase_timestamp) AS delivery_days,
        julianday(order_delivered_customer_date)
            - julianday(order_estimated_delivery_date) AS delay_days,
        CASE
            WHEN order_delivered_customer_date IS NULL
                OR order_estimated_delivery_date IS NULL THEN NULL
            WHEN order_delivered_customer_date > order_estimated_delivery_date THEN 1
            ELSE 0
        END AS is_late
    FROM orders
    """,
    """
    CREATE VIEW v_order_value AS
    WITH item_totals AS (
        SELECT
            order_id,
            COUNT(*) AS n_items,
            SUM(price) AS items_total,
            SUM(freight_value) AS freight_total
        FROM order_items
        GROUP BY order_id
    ),
    payment_totals AS (
        SELECT
            order_id,
            SUM(payment_value) AS payment_total
        FROM order_payments
        GROUP BY order_id
    )
    SELECT
        o.order_id,
        COALESCE(i.n_items, 0) AS n_items,
        COALESCE(i.items_total, 0.0) AS items_total,
        COALESCE(i.freight_total, 0.0) AS freight_total,
        COALESCE(i.items_total, 0.0) + COALESCE(i.freight_total, 0.0) AS order_total,
        COALESCE(p.payment_total, 0.0) AS payment_total
    FROM orders AS o
    LEFT JOIN item_totals AS i ON i.order_id = o.order_id
    LEFT JOIN payment_totals AS p ON p.order_id = o.order_id
    """,
)


def _convert_value(raw: str | None, col_type: str) -> str | int | float | None:
    """Convert a CSV cell to the declared SQLite scalar; empty string becomes NULL."""
    if raw is None or raw == "":
        return None
    if col_type == "TEXT":
        return raw
    if col_type == "INTEGER":
        try:
            return int(raw)
        except ValueError:
            as_float = float(raw)
            if as_float.is_integer():
                return int(as_float)
            raise
    if col_type == "REAL":
        return float(raw)
    raise ValueError(f"Unsupported column type: {col_type!r}")


def create_tables(conn: sqlite3.Connection) -> None:
    """Create the 8 Olist base tables."""
    for spec in TABLE_SPECS:
        conn.execute(spec.ddl)


def create_indexes_and_views(conn: sqlite3.Connection) -> None:
    """Create the 7 indexes and 2 derived views (`v_order_delivery`, `v_order_value`)."""
    for ddl in INDEX_DDL:
        conn.execute(ddl)
    for ddl in VIEW_DDL:
        conn.execute(ddl)


def create_schema(conn: sqlite3.Connection) -> None:
    """Create all 8 tables, 7 indexes, and 2 views on an open SQLite connection."""
    create_tables(conn)
    create_indexes_and_views(conn)


def load_csv_into_table(conn: sqlite3.Connection, csv_path: Path, spec: TableSpec) -> int:
    """Load one Olist CSV into its table. Fails loudly on missing columns or PK violations."""
    if not csv_path.is_file():
        raise FileNotFoundError(f"Required CSV file not found: {csv_path}")

    col_names = [col for col, _ in spec.columns]
    placeholders = ", ".join("?" for _ in col_names)
    quoted_cols = ", ".join(col_names)
    # Plain INSERT INTO (never INSERT OR IGNORE): PK violations must fail loudly.
    insert_sql = f"INSERT INTO {spec.name} ({quoted_cols}) VALUES ({placeholders})"

    total = 0
    batch: list[tuple[str | int | float | None, ...]] = []
    # utf-8-sig transparently strips UTF-8 BOM (present in product_category_name_translation.csv).
    with csv_path.open("r", encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh)
        if reader.fieldnames is None:
            raise ValueError(f"CSV file is empty or missing header: {csv_path}")
        missing = [c for c in col_names if c not in reader.fieldnames]
        if missing:
            raise ValueError(
                f"CSV {csv_path.name} missing expected columns {missing}; got {reader.fieldnames}"
            )
        for row in reader:
            record = tuple(_convert_value(row[col], col_type) for col, col_type in spec.columns)
            batch.append(record)
            if len(batch) >= 5000:
                conn.executemany(insert_sql, batch)
                total += len(batch)
                batch.clear()
        if batch:
            conn.executemany(insert_sql, batch)
            total += len(batch)
    return total


def build_database(
    csv_dir: Path,
    db_path: Path = config.DB_PATH,
    expected_as_of_date: str | None = config.AS_OF_DATE,
) -> dict[str, int]:
    """Build `db_path` atomically via `<db_path>.tmp` from CSVs in `csv_dir`.

    Validates `MAX(orders.order_purchase_timestamp) == expected_as_of_date` before renaming.
    """
    if not csv_dir.is_dir():
        raise FileNotFoundError(f"CSV directory does not exist: {csv_dir}")

    db_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = db_path.with_name(f"{db_path.name}.tmp")
    if tmp_path.exists():
        tmp_path.unlink()

    conn: sqlite3.Connection | None = None
    row_counts: dict[str, int] = {}
    try:
        conn = sqlite3.connect(tmp_path)
        create_tables(conn)
        for spec in TABLE_SPECS:
            # Note: olist_geolocation_dataset.csv is intentionally excluded (SPEC.md §2.6).
            count = load_csv_into_table(conn, csv_dir / spec.csv_filename, spec)
            row_counts[spec.name] = count
        create_indexes_and_views(conn)
        conn.commit()

        if expected_as_of_date is not None:
            actual_max = conn.execute(
                "SELECT MAX(order_purchase_timestamp) FROM orders"
            ).fetchone()[0]
            if actual_max != expected_as_of_date:
                raise AssertionError(
                    f"AS_OF_DATE mismatch: max(orders.order_purchase_timestamp)={actual_max!r} "
                    f"!= expected {expected_as_of_date!r}"
                )

        conn.close()
        conn = None
        os.replace(tmp_path, db_path)
        return row_counts
    except BaseException:
        if conn is not None:
            conn.close()
        tmp_path.unlink(missing_ok=True)
        raise


def sha256_file(path: Path) -> str:
    """Compute hex SHA-256 digest of a file."""
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _has_kaggle_credentials() -> bool:
    """Return True if Kaggle credentials are configured via env vars or credential files."""
    if os.environ.get("KAGGLE_API_TOKEN"):
        return True
    if os.environ.get("KAGGLE_USERNAME") and os.environ.get("KAGGLE_KEY"):
        return True

    candidate_dirs: list[Path] = []
    if env_dir := os.environ.get("KAGGLE_CONFIG_DIR"):
        candidate_dirs.append(Path(env_dir))
    repo_kaggle = config.PROJECT_ROOT / "kaggle.json"
    if repo_kaggle.is_file():
        os.environ.setdefault("KAGGLE_CONFIG_DIR", str(config.PROJECT_ROOT))
        return True
    candidate_dirs.append(Path.home() / ".kaggle")

    for directory in candidate_dirs:
        try:
            if (directory / "kaggle.json").is_file() or (directory / "access_token").is_file():
                return True
        except OSError:
            continue
    return False


def download_olist_dataset(target_dir: Path) -> Path:
    """Download and unzip `olistbr/brazilian-ecommerce` into `target_dir` via Kaggle API."""
    if not _has_kaggle_credentials():
        raise RuntimeError(
            "Kaggle credentials not found. Place `kaggle.json` in `~/.kaggle/kaggle.json` "
            "(from https://www.kaggle.com/settings -> API -> Create New Token), set "
            "`KAGGLE_USERNAME`/`KAGGLE_KEY` or `KAGGLE_API_TOKEN`, or pass `--csv-dir <dir>` "
            "pointing to manually downloaded Olist CSV files."
        )

    # kaggle==2.2.5 imports `six` in legacy model classes without declaring `six` in metadata.
    try:
        import six as _six  # type: ignore[import-not-found] # noqa: F401
    except ModuleNotFoundError:
        shim = types.ModuleType("six")
        shim.iteritems = lambda d: d.items()  # type: ignore[attr-defined]
        shim.text_type = str  # type: ignore[attr-defined]
        shim.integer_types = (int,)  # type: ignore[attr-defined]
        sys.modules["six"] = shim

    target_dir.mkdir(parents=True, exist_ok=True)
    try:
        from kaggle.api.kaggle_api_extended import KaggleApi

        api = KaggleApi()
        api.authenticate()
        api.dataset_download_files(
            KAGGLE_DATASET_SLUG,
            path=str(target_dir),
            unzip=True,
            quiet=False,
        )
    except SystemExit as exc:
        raise RuntimeError(
            "Kaggle authentication failed. Verify `~/.kaggle/kaggle.json` "
            "or pass `--csv-dir <dir>`."
        ) from exc
    return target_dir


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Build Olist SQLite database (`ops.db`) for Track B."
    )
    parser.add_argument(
        "--csv-dir",
        type=Path,
        default=None,
        help="Directory containing extracted Olist CSV files (skips Kaggle download).",
    )
    args = parser.parse_args(argv)

    try:
        if args.csv_dir is not None:
            csv_dir = args.csv_dir.resolve()
        else:
            csv_dir = download_olist_dataset(config.RAW_DIR / "olist")

        counts = build_database(
            csv_dir=csv_dir,
            db_path=config.DB_PATH,
            expected_as_of_date=config.AS_OF_DATE,
        )
    except BaseException as exc:
        if isinstance(exc, KeyboardInterrupt):
            raise
        print(f"ERROR: failed to build database: {exc}", file=sys.stderr)
        return 1

    checksum = sha256_file(config.DB_PATH)
    print(f"Built {config.DB_PATH}")
    for table_name, count in counts.items():
        print(f"  {table_name}: {count}")
    print(f"SHA-256: {checksum}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
