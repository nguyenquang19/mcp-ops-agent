"""Fetch, parse, and validate Brazilian consumer-law texts into data/laws/*.jsonl.

Usage:
    uv run python -m data.fetch_laws
    uv run python -m data.fetch_laws --from-raw   # re-parse already-downloaded raw HTML
"""

from __future__ import annotations

import argparse
import hashlib
import re
import sys
from dataclasses import dataclass
from datetime import UTC, datetime

import httpx
from bs4 import BeautifulSoup

from src import config
from src.schemas import LawChunk, LawCode

_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
    ),
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "pt-BR,pt;q=0.9,en;q=0.8",
}

_CHARSET_HEADER_RE = re.compile(r"charset=([^\s;\"']+)", re.IGNORECASE)
_CHARSET_META_RE = re.compile(rb"charset=[\"']?([a-zA-Z0-9_-]+)", re.IGNORECASE)

_ART_RE = re.compile(r"^Art\.\s*(\d+(?:-[A-Z])?)\s*[º°o.]*(?:\s+(.*))?$")
_HEADING_RE = re.compile(
    r"^(?:T[ÍI]TULO|CAP[ÍI]TULO|SE[ÇC][ÃA]O|SUBSE[ÇC][ÃA]O)\s+[IVXLCDM]+(?:-[A-Z])?"
    r"(?:\s*[-–:.]?\s*(.*))?$",
    re.IGNORECASE,
)
_EDITORIAL_RE = re.compile(
    r"\s*\((?:Reda[çc][ãa]o|Inclu[íi]d[oa]|Alterad[oa]|Acrescid[oa]|Vide|Vig[êe]ncia|"
    r"Regulamento|Promulga[çc][ãa]o|Renumerad[oa]|Suprimid[oa])[^()]*\)",
    re.IGNORECASE,
)
_VETADO_ONLY_RE = re.compile(
    r"^Art\.\s*\d+(?:-[A-Z])?\s*[º°o.]*\s*\((?:Vetado|Revogado)[^()]*\)\s*[.;]?\s*$",
    re.IGNORECASE,
)
_FOOTER_RE = re.compile(r"^(?:Bras[íi]lia,\s+\d+|Este texto n[ãa]o substitui)", re.IGNORECASE)

MOJIBAKE_MARKERS: tuple[str, ...] = (
    "Ã§",
    "Ã£",
    "Ã¡",
    "Ã©",
    "Ãª",
    "Ã³",
    "Ãº",
    "Ã\xad",
    "Âº",
    "Â°",
)


@dataclass(frozen=True)
class LawStats:
    law: LawCode
    name: str
    url: str
    jsonl_file: str
    fetched_at_utc: str
    raw_sha256: str
    jsonl_sha256: str
    chunk_count: int
    skipped_count: int


def sha256_bytes(data: bytes) -> str:
    """Return hex SHA-256 digest of `data`."""
    return hashlib.sha256(data).hexdigest()


def decode_html(raw: bytes, content_type: str | None = None) -> str:
    """Decode raw HTML bytes honoring header/meta charset, falling back from UTF-8 to cp1252."""
    charset: str | None = None
    if content_type:
        m = _CHARSET_HEADER_RE.search(content_type)
        if m:
            charset = m.group(1)
    if not charset:
        m_meta = _CHARSET_META_RE.search(raw[:4096])
        if m_meta:
            charset = m_meta.group(1).decode("ascii", errors="ignore")

    if charset:
        normalized = charset.strip().lower()
        if normalized in ("iso-8859-1", "latin1", "latin-1"):
            normalized = "windows-1252"
        return raw.decode(normalized)

    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError:
        return raw.decode("windows-1252")


def _clean_text(text: str) -> str:
    cleaned = _EDITORIAL_RE.sub("", text)
    return " ".join(cleaned.split()).strip()


def has_mojibake(text: str) -> str | None:
    """Return the first mojibake marker found in `text`, or None."""
    for marker in MOJIBAKE_MARKERS:
        if marker in text:
            return marker
    return None


def parse_law_html(law: LawCode, html: str, source_url: str) -> tuple[list[LawChunk], int]:
    """Parse Planalto HTML into validated LawChunk objects (1 chunk = 1 complete Art.).

    Returns `(chunks, skipped_vetado_or_revogado_count)`.
    """
    soup = BeautifulSoup(html, "lxml")
    for tag in soup.find_all(["strike", "s", "del"]):
        tag.decompose()

    body = soup.body or soup
    chunks: list[LawChunk] = []
    skipped_count = 0
    current_title: str | None = None
    pending_heading = False
    cur_article: str | None = None
    cur_title: str | None = None
    cur_lines: list[str] = []

    def flush() -> None:
        nonlocal cur_article, cur_title, cur_lines, skipped_count
        if cur_article is None:
            return
        full_text = "\n".join(cur_lines).strip()
        if _VETADO_ONLY_RE.match(full_text):
            skipped_count += 1
        else:
            chunk = LawChunk(
                chunk_id=f"{law}-art{cur_article}",
                law=law,
                article=cur_article,
                title=cur_title,
                text=full_text,
                source_url=source_url,
            )
            bad = has_mojibake(chunk.text) or (has_mojibake(chunk.title) if chunk.title else None)
            if bad:
                raise ValueError(f"Mojibake {bad!r} detected in {chunk.chunk_id}")
            chunks.append(chunk)
        cur_article = None
        cur_title = None
        cur_lines = []

    for p in body.find_all("p"):
        if p.find_parent("table") is not None:
            continue
        in_blockquote = p.find_parent("blockquote") is not None
        raw_txt = " ".join(p.get_text().split())
        if not raw_txt:
            continue

        if not in_blockquote and _FOOTER_RE.match(raw_txt):
            flush()
            break

        if not in_blockquote:
            hm = _HEADING_RE.match(raw_txt)
            if hm:
                flush()
                rest = _clean_text(hm.group(1) or "")
                if rest:
                    current_title = rest
                    pending_heading = False
                else:
                    pending_heading = True
                continue

            if pending_heading and not _ART_RE.match(raw_txt):
                cleaned_heading = _clean_text(raw_txt)
                if cleaned_heading:
                    current_title = cleaned_heading
                pending_heading = False
                continue
            pending_heading = False

            am = _ART_RE.match(raw_txt)
            if am:
                flush()
                cleaned_line = _clean_text(raw_txt)
                cur_article = am.group(1)
                cur_title = current_title
                cur_lines = [cleaned_line]
                continue

        if cur_article is not None:
            cleaned_line = _clean_text(raw_txt)
            if cleaned_line:
                cur_lines.append(cleaned_line)

    flush()
    return chunks, skipped_count


def fetch_raw_html(url: str) -> tuple[bytes, str | None]:
    """Download HTML bytes from `url` and return `(content, content_type)`."""
    resp = httpx.get(url, headers=_HEADERS, timeout=30.0, follow_redirects=True)
    resp.raise_for_status()
    return resp.content, resp.headers.get("content-type")


def validate_corpus(chunks_by_law: dict[LawCode, list[LawChunk]]) -> None:
    """Verify uniqueness, required CDC articles, and minimum Decree coverage."""
    seen_ids: set[str] = set()
    for chunks in chunks_by_law.values():
        for chunk in chunks:
            if chunk.chunk_id in seen_ids:
                raise ValueError(f"Duplicate chunk_id: {chunk.chunk_id}")
            seen_ids.add(chunk.chunk_id)

    cdc_articles = {c.article for c in chunks_by_law.get("CDC", [])}
    missing = [art for art in config.REQUIRED_CDC_ARTICLES if art not in cdc_articles]
    if missing:
        raise ValueError(f"Missing required CDC articles: {missing}")

    for decree in ("D7962", "D6523"):
        if len(chunks_by_law.get(decree, [])) < 1:  # type: ignore[arg-type]
            raise ValueError(f"Expected >= 1 chunk for {decree}, got 0")


def render_sources_md(stats_list: list[LawStats]) -> str:
    """Render data/SOURCES.md with provenance, SHA-256 checksums, counts, and caveats."""
    lines = [
        "# Data Sources & Provenance",
        "",
        "## Track B — Brazilian Consumer Law Corpus (`data/laws/*.jsonl`)",
        "",
        "Each `.jsonl` file contains UTF-8 `LawChunk` records "
        "(1 article per chunk, valid at current text).",
        "",
        "### Copyright / License",
        "- Official Brazilian legislation is in the public domain / excluded from copyright "
        'protection under **Lei nº 9.610/1998, Art. 8º, IV** (*"Os textos de tratados ou '
        'convenções, leis, decretos, regulamentos, decisões judiciais e demais atos oficiais"*).',
        "",
        "### Documents",
        "",
    ]

    for st in stats_list:
        lines.extend(
            [
                f"#### `{st.law}` — {st.name}",
                f"- **URL:** {st.url}",
                f"- **Fetched (UTC ISO-8601):** `{st.fetched_at_utc}`",
                f"- **Output file:** `data/laws/{st.jsonl_file}`",
                f"- **Chunks kept:** {st.chunk_count} "
                f"(skipped `(Vetado)`/`(Revogado)` articles: {st.skipped_count})",
                f"- **Raw HTML SHA-256:** `{st.raw_sha256}`",
                f"- **JSONL SHA-256:** `{st.jsonl_sha256}`",
            ]
        )
        if st.law == "D6523":
            lines.append(
                "- **Validity note:** Decreto nº 6.523/2008 was revoked/replaced by "
                "**Decreto nº 11.034/2022**. It is retained because Track B Olist data covers "
                f"2016–2018 (`AS_OF_DATE = {config.AS_OF_DATE}`), "
                "when Decreto nº 6.523/2008 was in force."
            )
        elif st.law == "CDC":
            lines.append(
                "- **Limitation note:** The compiled Planalto page (`l8078compilado.htm`) "
                "includes amendments enacted after 2018 "
                "(e.g., Art. 54-A–54-G and Art. 104-A–104-C added by Lei nº 14.181/2021)."
            )
        lines.append("")

    lines.extend(
        [
            "## Track B — Olist Brazilian E-Commerce Dataset (`data/ops.db`)",
            "",
            "- **Kaggle slug:** `olistbr/brazilian-ecommerce`",
            "- **License:** CC BY-NC-SA 4.0",
            "- **Expected `AS_OF_DATE`:** `2018-10-17 17:30:18` "
            "(`max(orders.order_purchase_timestamp)`)",
            "- **`ops.db` SHA-256:** `pending — cần kaggle.json`",
            "",
        ]
    )
    return "\n".join(lines)


def run(from_raw: bool = False) -> list[LawStats]:
    """Fetch (or read raw) law HTMLs, parse, validate, and write JSONL + data/SOURCES.md."""
    raw_dir = config.RAW_DIR / "laws"
    raw_dir.mkdir(parents=True, exist_ok=True)
    config.LAWS_DIR.mkdir(parents=True, exist_ok=True)

    chunks_by_law: dict[LawCode, list[LawChunk]] = {}
    pending_writes: list[tuple[str, bytes, LawStats]] = []

    for law_str, meta in config.LAW_SOURCES.items():
        law: LawCode = law_str  # type: ignore[assignment]
        raw_path = raw_dir / f"{law.lower()}.html"
        content_type: str | None = None

        if from_raw:
            if not raw_path.is_file():
                raise FileNotFoundError(f"Raw HTML not found: {raw_path}")
            raw_bytes = raw_path.read_bytes()
            fetched_at = datetime.fromtimestamp(raw_path.stat().st_mtime, tz=UTC).isoformat()
        else:
            raw_bytes, content_type = fetch_raw_html(meta["url"])
            raw_path.write_bytes(raw_bytes)
            fetched_at = datetime.now(tz=UTC).isoformat()

        html = decode_html(raw_bytes, content_type)
        chunks, skipped_count = parse_law_html(law, html, meta["url"])
        chunks_by_law[law] = chunks

        jsonl_text = "\n".join(chunk.model_dump_json() for chunk in chunks) + "\n"
        jsonl_bytes = jsonl_text.encode("utf-8")
        stats = LawStats(
            law=law,
            name=meta["name"],
            url=meta["url"],
            jsonl_file=meta["file"],
            fetched_at_utc=fetched_at,
            raw_sha256=sha256_bytes(raw_bytes),
            jsonl_sha256=sha256_bytes(jsonl_bytes),
            chunk_count=len(chunks),
            skipped_count=skipped_count,
        )
        pending_writes.append((meta["file"], jsonl_bytes, stats))

    validate_corpus(chunks_by_law)

    stats_list: list[LawStats] = []
    for filename, jsonl_bytes, stats in pending_writes:
        (config.LAWS_DIR / filename).write_bytes(jsonl_bytes)
        stats_list.append(stats)

    sources_path = config.DATA_DIR / "SOURCES.md"
    sources_path.write_text(render_sources_md(stats_list), encoding="utf-8")

    for st in stats_list:
        print(
            f"{st.law}: {st.chunk_count} chunks kept, {st.skipped_count} skipped "
            f"-> {config.LAWS_DIR / st.jsonl_file} (sha256={st.jsonl_sha256[:12]}...)"
        )
    print(f"Wrote {sources_path}")
    return stats_list


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Fetch and parse Brazilian consumer law texts.")
    parser.add_argument(
        "--from-raw",
        action="store_true",
        help="Parse already-downloaded HTML in data/raw/laws instead of fetching from network.",
    )
    args = parser.parse_args(argv)
    try:
        run(from_raw=args.from_raw)
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
