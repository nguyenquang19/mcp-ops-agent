"""Tests for data/fetch_laws.py and src/mcp_servers/rag_server.py."""

from __future__ import annotations

import uuid

import pytest
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams

from data.fetch_laws import (
    MOJIBAKE_MARKERS,
    decode_html,
    fetch_raw_html,
    has_mojibake,
    parse_law_html,
)
from src import config
from src.mcp_servers import rag_server
from src.mcp_servers.rag_server import RagIndex, rrf_fuse, search_policy, tokenize_pt
from src.schemas import LawChunk

# ===================================================================== offline corpus tests


def test_law_jsonl_files_exist_and_validate() -> None:
    expected_files = [meta["file"] for meta in config.LAW_SOURCES.values()]
    seen_ids: set[str] = set()
    by_law: dict[str, list[LawChunk]] = {}

    for law, meta in config.LAW_SOURCES.items():
        path = config.LAWS_DIR / meta["file"]
        assert path.is_file(), f"Missing {path} (expected {expected_files}); run fetch_laws.py"
        chunks: list[LawChunk] = []
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            chunk = LawChunk.model_validate_json(line)
            assert chunk.law == law
            assert chunk.chunk_id not in seen_ids, f"Duplicate chunk_id: {chunk.chunk_id}"
            seen_ids.add(chunk.chunk_id)
            assert has_mojibake(chunk.text) is None, (
                f"Mojibake found in {chunk.chunk_id} ({MOJIBAKE_MARKERS})"
            )
            if chunk.title:
                assert has_mojibake(chunk.title) is None, f"Mojibake in title of {chunk.chunk_id}"
            assert chunk.text.startswith("Art. ")
            chunks.append(chunk)
        by_law[law] = chunks

    cdc_articles = {c.article for c in by_law["CDC"]}
    for required in config.REQUIRED_CDC_ARTICLES:
        assert required in cdc_articles, f"Missing required CDC article {required}"

    assert len(by_law["D7962"]) >= 1
    assert len(by_law["D6523"]) >= 1


# ===================================================================== offline parser tests


def test_parse_law_html_handles_cp1252_strikes_vetado_and_blockquotes() -> None:
    html_str = (
        "<html><body>"
        "<p>CAPÍTULO VI Da Proteção Contratual</p>"
        "<p>Art. 45. (Vetado).</p>"
        "<p>Art. 49. O consumidor pode desistir <strike>texto antigo</strike> "
        "(Redação dada pela Lei nº 1.234, de 2020).</p>"
        "<p>Parágrafo único. A devolução será imediata.</p>"
        "<p>Art. 50. Altera outra lei:</p>"
        '<blockquote><p>"Art. 15. Texto citado de outra lei."</p></blockquote>'
        "<p>Brasília, 11 de setembro de 1990.</p>"
        "</body></html>"
    )
    decoded = decode_html(html_str.encode("windows-1252"), "text/html")
    chunks, skipped = parse_law_html("CDC", decoded, "https://example.test/cdc")

    assert skipped == 1
    assert [c.chunk_id for c in chunks] == ["CDC-art49", "CDC-art50"]
    assert chunks[0].title == "Da Proteção Contratual"
    assert "texto antigo" not in chunks[0].text
    assert "Redação dada" not in chunks[0].text
    assert "\nParágrafo único. A devolução será imediata." in chunks[0].text
    assert '"Art. 15. Texto citado de outra lei."' in chunks[1].text
    assert "Brasília" not in chunks[1].text


# ===================================================================== offline tokenizer & RRF


def test_tokenize_pt_stems_and_strips_accents() -> None:
    tokens_a = tokenize_pt("Proteção contratual: desistência da compra eletrônica!")
    tokens_b = tokenize_pt("DESISTÊNCIAS; compras, eletrônicos")

    assert tokens_a == ["proteca", "contratual", "desistent", "da", "compr", "eletron"]
    # Stemming + diacritic stripping normalizes inflected/uppercase forms identically.
    assert tokens_a[2] == tokens_b[0]  # desistência / DESISTÊNCIAS -> desistent
    assert tokens_a[4] == tokens_b[1]  # compra / compras -> compr
    assert tokens_a[5] == tokens_b[2]  # eletrônica / eletrônicos -> eletron
    for tok in tokens_a:
        assert tok == tok.lower()
        assert tok.isascii()


def test_rrf_fuse_hand_computed_scores_and_deterministic_tie_breaking() -> None:
    # k = 60:
    # CDC-art49: rank 1 in bm25 + rank 2 in vector -> 1/61 + 1/62
    # D7962-art2: rank 2 in bm25 + rank 1 in vector -> 1/62 + 1/61 (ties with CDC-art49!)
    # CDC-art18: rank 3 in bm25 only -> 1/63
    # CDC-art26: rank 3 in vector only -> 1/63 (ties with CDC-art18!)
    bm25 = ["CDC-art49", "D7962-art2", "CDC-art18"]
    vec = ["D7962-art2", "CDC-art49", "CDC-art26"]

    fused = rrf_fuse(bm25, vec, k=60)
    assert [cid for cid, _ in fused] == [
        "CDC-art49",
        "D7962-art2",
        "CDC-art18",
        "CDC-art26",
    ]
    assert fused[0][1] == pytest.approx(1 / 61 + 1 / 62)
    assert fused[1][1] == pytest.approx(1 / 61 + 1 / 62)
    assert fused[2][1] == pytest.approx(1 / 63)
    assert fused[3][1] == pytest.approx(1 / 63)


# ===================================================================== offline input validation


@pytest.mark.parametrize(
    ("query", "top_k"),
    [
        ("", 5),
        ("   \t\n ", 5),
        (None, 5),
        ("direito de arrependimento", 0),
        ("direito de arrependimento", -3),
        ("direito de arrependimento", True),
        ("direito de arrependimento", None),
        ("direito de arrependimento", config.RAG_TOP_K_MAX + 1),
    ],
)
async def test_search_policy_rejects_invalid_inputs(query: object, top_k: object) -> None:
    res = await search_policy(query=query, top_k=top_k)  # type: ignore[arg-type]
    assert res.status == "error"
    assert res.hits == []
    assert res.error


# ===================================================================== needs_index tests


@pytest.fixture(scope="module")
def loaded_rag_index():
    """Load the real RagIndex once per module (local Qdrant locks QDRANT_PATH)."""
    prev = rag_server._state
    idx = RagIndex.load()
    rag_server._state = idx
    try:
        yield idx
    finally:
        rag_server._state = prev
        idx.close()


@pytest.mark.needs_index
@pytest.mark.parametrize(
    ("query", "expected_chunk_id"),
    [
        (
            "Comprei pela internet e me arrependi, em quantos dias posso desistir da compra?",
            "CDC-art49",
        ),
        (
            "Qual o prazo para reclamar de defeito aparente em produto durável?",
            "CDC-art26",
        ),
        (
            "Produto com vício de qualidade não sanado no prazo máximo de trinta dias, "
            "posso exigir substituição ou restituição?",
            "CDC-art18",
        ),
        (
            "A loja se recusou a cumprir a oferta anunciada",
            "CDC-art35",
        ),
        (
            "Quais informações os sítios eletrônicos devem disponibilizar sobre o "
            "fornecedor e o produto?",
            "D7962-art2",
        ),
    ],
)
async def test_search_policy_five_portuguese_queries(
    loaded_rag_index: RagIndex,
    query: str,
    expected_chunk_id: str,
) -> None:
    res = await search_policy(query=query, top_k=5)
    assert res.status == "ok"
    assert res.error is None
    assert len(res.hits) == 5
    hit_ids = [h.chunk_id for h in res.hits]
    assert expected_chunk_id in hit_ids, f"Expected {expected_chunk_id} in top-5, got {hit_ids}"
    # Verify deterministic ordering (score descending, chunk_id ascending on tie).
    keys = [(-h.score, h.chunk_id) for h in res.hits]
    assert keys == sorted(keys)


@pytest.mark.needs_index
def test_rag_server_fails_loudly_on_missing_or_stale_index(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 1. Missing Qdrant directory -> main() exits != 0, no silent fallback.
    missing_qdrant = tmp_path / "missing_qdrant"
    monkeypatch.setattr(config, "QDRANT_PATH", missing_qdrant)
    assert rag_server.main([]) == 1

    # 2. Stale / mismatched Qdrant collection -> main() exits != 0.
    stale_qdrant = tmp_path / "stale_qdrant"
    stale_qdrant.mkdir()
    client = QdrantClient(path=str(stale_qdrant))
    try:
        client.create_collection(
            collection_name=config.QDRANT_COLLECTION,
            vectors_config=VectorParams(size=4, distance=Distance.COSINE),
        )
        client.upsert(
            collection_name=config.QDRANT_COLLECTION,
            points=[
                PointStruct(
                    id=str(uuid.uuid5(uuid.NAMESPACE_URL, "CDC-art49")),
                    vector=[0.1, 0.2, 0.3, 0.4],
                    payload={"chunk_id": "CDC-art49"},
                )
            ],
            wait=True,
        )
    finally:
        client.close()

    monkeypatch.setattr(config, "QDRANT_PATH", stale_qdrant)
    with pytest.raises(RuntimeError, match="--build-index"):
        RagIndex.load()
    assert rag_server.main([]) == 1


# ===================================================================== network test


@pytest.mark.network
def test_fetch_laws_network_d7962() -> None:
    meta = config.LAW_SOURCES["D7962"]
    raw_bytes, content_type = fetch_raw_html(meta["url"])
    html = decode_html(raw_bytes, content_type)
    chunks, _ = parse_law_html("D7962", html, meta["url"])
    assert len(chunks) >= 1
    assert any(c.chunk_id == "D7962-art2" for c in chunks)
