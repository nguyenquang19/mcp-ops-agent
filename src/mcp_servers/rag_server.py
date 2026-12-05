"""MCP stdio server for hybrid BM25 + Qdrant search over Brazilian consumer law.

Usage:
    uv run python -m src.mcp_servers.rag_server --build-index
    uv run python -m src.mcp_servers.rag_server
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import re
import sys
import threading
import unicodedata
import uuid
from dataclasses import dataclass, field
from pathlib import Path

import snowballstemmer
from fastembed import TextEmbedding
from mcp.server.fastmcp import FastMCP
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams
from rank_bm25 import BM25Okapi

from src import config
from src.schemas import LawChunk, PolicyHit, SearchPolicyResult

logger = logging.getLogger(__name__)

mcp = FastMCP("ops-rag")

_WORD_RE = re.compile(r"\w+", re.UNICODE)
_STEMMER = snowballstemmer.stemmer(config.BM25_LANGUAGE)
_STEMMER_LOCK = threading.Lock()

_state: RagIndex | None = None


def _strip_accents(text: str) -> str:
    return "".join(
        ch for ch in unicodedata.normalize("NFKD", text) if unicodedata.category(ch) != "Mn"
    )


def tokenize_pt(text: str) -> list[str]:
    """Tokenize Portuguese text for BM25: lowercase -> \\w+ -> stem -> strip diacritics."""
    tokens = _WORD_RE.findall(text.lower())
    if not tokens:
        return []
    with _STEMMER_LOCK:
        stemmed = _STEMMER.stemWords(tokens)
    return [cleaned for tok in stemmed if (cleaned := _strip_accents(tok))]


def rrf_fuse(
    bm25_ranked: list[str],
    vector_ranked: list[str],
    k: int = config.RRF_K,
) -> list[tuple[str, float]]:
    """Fuse ranked chunk_id lists using Reciprocal Rank Fusion with deterministic tie-breaking."""
    scores: dict[str, float] = {}
    for ranked in (bm25_ranked, vector_ranked):
        for rank, chunk_id in enumerate(ranked, start=1):
            scores[chunk_id] = scores.get(chunk_id, 0.0) + 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda item: (-item[1], item[0]))


def load_corpus(laws_dir: Path | None = None) -> list[LawChunk]:
    """Load and validate all LawChunk records from `laws_dir/*.jsonl`."""
    directory = laws_dir or config.LAWS_DIR
    if not directory.is_dir():
        raise FileNotFoundError(
            f"laws directory not found: {directory}; run `uv run python -m data.fetch_laws`"
        )
    files = sorted(directory.glob("*.jsonl"))
    if not files:
        raise FileNotFoundError(
            f"no .jsonl files found in {directory}; run `uv run python -m data.fetch_laws`"
        )

    chunks: list[LawChunk] = []
    seen_ids: set[str] = set()
    for path in files:
        for line_no, raw_line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
            stripped = raw_line.strip()
            if not stripped:
                continue
            try:
                chunk = LawChunk.model_validate_json(stripped)
            except Exception as exc:
                raise ValueError(f"Invalid LawChunk in {path}:{line_no}: {exc}") from exc
            if chunk.chunk_id in seen_ids:
                raise ValueError(f"Duplicate chunk_id {chunk.chunk_id!r} in {path}:{line_no}")
            seen_ids.add(chunk.chunk_id)
            chunks.append(chunk)

    if not chunks:
        raise ValueError(f"corpus in {directory} is empty; run `uv run python -m data.fetch_laws`")
    return chunks


def _scroll_chunk_ids(client: QdrantClient, collection_name: str) -> set[str]:
    ids: set[str] = set()
    offset = None
    while True:
        points, offset = client.scroll(
            collection_name=collection_name,
            limit=256,
            offset=offset,
            with_payload=True,
            with_vectors=False,
        )
        for pt in points:
            if pt.payload and "chunk_id" in pt.payload:
                ids.add(str(pt.payload["chunk_id"]))
        if offset is None:
            break
    return ids


@dataclass
class RagIndex:
    """In-memory BM25 + local Qdrant hybrid retrieval state."""

    chunks_by_id: dict[str, LawChunk]
    chunk_ids: list[str]
    bm25: BM25Okapi
    embedder: TextEmbedding
    qdrant: QdrantClient
    _vector_lock: threading.Lock = field(default_factory=threading.Lock)

    @classmethod
    def load(cls) -> RagIndex:
        """Load corpus, verify Qdrant index & fastembed cache, and initialize BM25."""
        chunks = load_corpus()
        chunks_by_id = {c.chunk_id: c for c in chunks}
        chunk_ids = [c.chunk_id for c in chunks]

        if not config.QDRANT_PATH.is_dir() or not any(config.QDRANT_PATH.iterdir()):
            raise RuntimeError(
                f"Qdrant index not found at {config.QDRANT_PATH}; "
                "run `uv run python -m src.mcp_servers.rag_server --build-index`"
            )
        if not config.EMBED_CACHE_DIR.is_dir() or not any(config.EMBED_CACHE_DIR.iterdir()):
            raise RuntimeError(
                f"fastembed cache not found at {config.EMBED_CACHE_DIR}; "
                "run `uv run python -m src.mcp_servers.rag_server --build-index`"
            )

        qdrant = QdrantClient(path=str(config.QDRANT_PATH))
        try:
            if not qdrant.collection_exists(config.QDRANT_COLLECTION):
                raise RuntimeError(
                    f"Qdrant collection {config.QDRANT_COLLECTION!r} missing at "
                    f"{config.QDRANT_PATH}; "
                    "run `uv run python -m src.mcp_servers.rag_server --build-index`"
                )
            indexed_ids = _scroll_chunk_ids(qdrant, config.QDRANT_COLLECTION)
            corpus_ids = set(chunks_by_id)
            if indexed_ids != corpus_ids:
                raise RuntimeError(
                    f"Qdrant index out of sync with {config.LAWS_DIR} "
                    f"(indexed={len(indexed_ids)}, corpus={len(corpus_ids)}); "
                    "run `uv run python -m src.mcp_servers.rag_server --build-index`"
                )
        except Exception:
            qdrant.close()
            raise

        try:
            embedder = TextEmbedding(
                model_name=config.EMBED_MODEL,
                cache_dir=str(config.EMBED_CACHE_DIR),
                local_files_only=True,
            )
        except Exception as exc:
            qdrant.close()
            raise RuntimeError(
                f"Failed to load local fastembed model {config.EMBED_MODEL!r} from "
                f"{config.EMBED_CACHE_DIR}; run "
                "`uv run python -m src.mcp_servers.rag_server --build-index`"
            ) from exc

        tokenized_corpus = [tokenize_pt(c.text) for c in chunks]
        bm25 = BM25Okapi(tokenized_corpus)
        logger.info(
            "Loaded ops-rag index: %d chunks, collection=%r",
            len(chunks),
            config.QDRANT_COLLECTION,
        )
        return cls(
            chunks_by_id=chunks_by_id,
            chunk_ids=chunk_ids,
            bm25=bm25,
            embedder=embedder,
            qdrant=qdrant,
        )

    def bm25_search(self, query: str, limit: int = config.RAG_CANDIDATES) -> list[str]:
        """Return top-`limit` chunk_ids with BM25 score > 0, deterministically ordered."""
        q_tokens = tokenize_pt(query)
        if not q_tokens:
            return []
        scores = self.bm25.get_scores(q_tokens)
        candidates = [
            (float(score), cid)
            for cid, score in zip(self.chunk_ids, scores, strict=True)
            if score > 0.0
        ]
        candidates.sort(key=lambda item: (-item[0], item[1]))
        return [cid for _, cid in candidates[:limit]]

    def vector_search(self, query: str, limit: int = config.RAG_CANDIDATES) -> list[str]:
        """Return top-`limit` chunk_ids from Qdrant cosine similarity."""
        with self._vector_lock:
            query_vec = next(self.embedder.embed([query])).tolist()
            response = self.qdrant.query_points(
                collection_name=config.QDRANT_COLLECTION,
                query=query_vec,
                limit=limit,
                with_payload=True,
                with_vectors=False,
            )
        points = [
            (float(pt.score), str(pt.payload["chunk_id"]))
            for pt in response.points
            if pt.payload and "chunk_id" in pt.payload
        ]
        points.sort(key=lambda item: (-item[0], item[1]))
        return [cid for _, cid in points]

    async def search(self, query: str, top_k: int) -> SearchPolicyResult:
        """Run BM25 and vector retrieval concurrently and fuse with RRF."""
        candidate_limit = max(config.RAG_CANDIDATES, top_k)
        bm25_ids, vector_ids = await asyncio.gather(
            asyncio.to_thread(self.bm25_search, query, candidate_limit),
            asyncio.to_thread(self.vector_search, query, candidate_limit),
        )
        fused = rrf_fuse(bm25_ids, vector_ids, k=config.RRF_K)[:top_k]
        hits = [
            PolicyHit(
                chunk_id=chunk.chunk_id,
                law=chunk.law,
                article=chunk.article,
                text=chunk.text,
                score=score,
            )
            for cid, score in fused
            for chunk in [self.chunks_by_id[cid]]
        ]
        return SearchPolicyResult(status="ok", hits=hits, error=None)

    def close(self) -> None:
        """Close the local Qdrant client and release its directory lock."""
        self.qdrant.close()


def build_index() -> int:
    """Embed corpus and rebuild the Qdrant collection from scratch."""
    chunks = load_corpus()
    config.EMBED_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    config.QDRANT_PATH.mkdir(parents=True, exist_ok=True)

    logger.info("Loading embedding model %s (cache=%s)", config.EMBED_MODEL, config.EMBED_CACHE_DIR)
    embedder = TextEmbedding(
        model_name=config.EMBED_MODEL,
        cache_dir=str(config.EMBED_CACHE_DIR),
    )
    vectors = [vec.tolist() for vec in embedder.embed([c.text for c in chunks])]
    dim = len(vectors[0])

    client = QdrantClient(path=str(config.QDRANT_PATH))
    try:
        if client.collection_exists(config.QDRANT_COLLECTION):
            client.delete_collection(config.QDRANT_COLLECTION)
        client.create_collection(
            collection_name=config.QDRANT_COLLECTION,
            vectors_config=VectorParams(size=dim, distance=Distance.COSINE),
        )
        points = [
            PointStruct(
                id=str(uuid.uuid5(uuid.NAMESPACE_URL, chunk.chunk_id)),
                vector=vec,
                payload=chunk.model_dump(),
            )
            for chunk, vec in zip(chunks, vectors, strict=True)
        ]
        client.upsert(collection_name=config.QDRANT_COLLECTION, points=points, wait=True)
        logger.info(
            "Indexed %d points into collection %r at %s",
            len(points),
            config.QDRANT_COLLECTION,
            config.QDRANT_PATH,
        )
        return len(points)
    finally:
        client.close()


@mcp.tool()
async def search_policy(
    query: str,
    top_k: int = config.RAG_TOP_K_DEFAULT,
) -> SearchPolicyResult:
    """Search Brazilian consumer law (CDC, Decreto 7.962/2013, Decreto 6.523/2008).

    Uses hybrid BM25 (Portuguese stemmed) + Qdrant dense retrieval fused via RRF.
    """
    try:
        if not isinstance(query, str) or not query.strip():
            return SearchPolicyResult(
                status="error",
                hits=[],
                error="query must be a non-empty string",
            )
        if (
            isinstance(top_k, bool)
            or not isinstance(top_k, int)
            or top_k < 1
            or top_k > config.RAG_TOP_K_MAX
        ):
            return SearchPolicyResult(
                status="error",
                hits=[],
                error=f"top_k must be an int between 1 and {config.RAG_TOP_K_MAX}, got {top_k!r}",
            )
        if _state is None:
            return SearchPolicyResult(
                status="error",
                hits=[],
                error=(
                    "RAG index is not initialized; "
                    "run `uv run python -m src.mcp_servers.rag_server --build-index`"
                ),
            )
        return await _state.search(query, top_k)
    except Exception as exc:
        logger.exception("search_policy failed")
        return SearchPolicyResult(
            status="error",
            hits=[],
            error=f"{type(exc).__name__}: {exc}",
        )


def main(argv: list[str] | None = None) -> int:
    global _state
    logging.basicConfig(stream=sys.stderr, level=config.LOG_LEVEL, force=True)

    parser = argparse.ArgumentParser(description="ops-rag MCP server and index builder.")
    parser.add_argument(
        "--build-index",
        action="store_true",
        help="Build/rebuild the Qdrant vector index from data/laws/*.jsonl and exit.",
    )
    args = parser.parse_args(argv)

    if args.build_index:
        try:
            build_index()
        except Exception as exc:
            logger.error("Failed to build index: %s", exc)
            return 1
        return 0

    try:
        _state = RagIndex.load()
    except Exception as exc:
        logger.error("Failed to start ops-rag server: %s", exc)
        return 1

    try:
        mcp.run(transport="stdio")
    finally:
        if _state is not None:
            _state.close()
            _state = None
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
