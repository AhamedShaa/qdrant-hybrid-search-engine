"""
Hybrid search pipeline with ColBERT reranking.

Four search modes are exposed for ablation:
    1. dense_only          – cosine ANN on dense vectors
    2. sparse_only         – BM25 sparse retrieval
    3. hybrid_rrf          – dense + sparse fused with RRF (no reranking)
    4. hybrid_colbert      – RRF fusion → ColBERT MaxSim reranking  ← main pipeline

All functions return a list of result dicts:
    [{"score": float, "rank": int, "page_title": str, "section_title": str,
      "section_url": str, "chunk_text": str, ...}, ...]
"""

from __future__ import annotations

from qdrant_client import QdrantClient
from qdrant_client import models

from config import (
    COLLECTION_NAME,
    PREFETCH_LIMIT,
    RRF_LIMIT,
    DEFAULT_TOP_K,
)
from src.ingest import embed_query


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _payload_filter(tags: list[str] | None) -> models.Filter | None:
    if not tags:
        return None
    return models.Filter(
        must=[
            models.FieldCondition(
                key="tags",
                match=models.MatchAny(any=tags),
            )
        ]
    )


def _format_results(scored_points) -> list[dict]:
    results = []
    for rank, sp in enumerate(scored_points, 1):
        entry = {"score": round(sp.score, 6), "rank": rank}
        entry.update(sp.payload or {})
        results.append(entry)
    return results


# ---------------------------------------------------------------------------
# Search modes
# ---------------------------------------------------------------------------

def dense_only(
    client: QdrantClient,
    query: str,
    limit: int = DEFAULT_TOP_K,
    tags_filter: list[str] | None = None,
) -> list[dict]:
    """Pure dense cosine retrieval."""
    dense_vec, _, _ = embed_query(query)

    results = client.query_points(
        collection_name=COLLECTION_NAME,
        query=dense_vec.tolist(),
        using="dense",
        limit=limit,
        query_filter=_payload_filter(tags_filter),
        with_payload=True,
    )
    return _format_results(results.points)


def sparse_only(
    client: QdrantClient,
    query: str,
    limit: int = DEFAULT_TOP_K,
    tags_filter: list[str] | None = None,
) -> list[dict]:
    """Pure BM25 sparse retrieval."""
    _, sparse_vec, _ = embed_query(query)

    results = client.query_points(
        collection_name=COLLECTION_NAME,
        query=models.SparseVector(
            indices=sparse_vec.indices.tolist(),
            values=sparse_vec.values.tolist(),
        ),
        using="sparse",
        limit=limit,
        query_filter=_payload_filter(tags_filter),
        with_payload=True,
    )
    return _format_results(results.points)


def hybrid_rrf(
    client: QdrantClient,
    query: str,
    limit: int = DEFAULT_TOP_K,
    tags_filter: list[str] | None = None,
) -> list[dict]:
    """
    Dense + sparse retrieval fused server-side with Reciprocal Rank Fusion.
    No reranking.
    """
    dense_vec, sparse_vec, _ = embed_query(query)
    filt = _payload_filter(tags_filter)

    results = client.query_points(
        collection_name=COLLECTION_NAME,
        prefetch=[
            models.Prefetch(
                query=dense_vec.tolist(),
                using="dense",
                limit=PREFETCH_LIMIT,
                filter=filt,
            ),
            models.Prefetch(
                query=models.SparseVector(
                    indices=sparse_vec.indices.tolist(),
                    values=sparse_vec.values.tolist(),
                ),
                using="sparse",
                limit=PREFETCH_LIMIT,
                filter=filt,
            ),
        ],
        query=models.FusionQuery(fusion=models.Fusion.RRF),
        limit=limit,
        with_payload=True,
    )
    return _format_results(results.points)


def hybrid_colbert(
    client: QdrantClient,
    query: str,
    limit: int = DEFAULT_TOP_K,
    tags_filter: list[str] | None = None,
) -> list[dict]:
    """
    Full pipeline:
        1. Dense + sparse → RRF fusion (top PREFETCH_LIMIT each arm → top RRF_LIMIT)
        2. ColBERT MaxSim reranking of the RRF candidates → top `limit`

    This is the recommended production pipeline.
    """
    dense_vec, sparse_vec, colbert_vec = embed_query(query)
    filt = _payload_filter(tags_filter)

    results = client.query_points(
        collection_name=COLLECTION_NAME,
        prefetch=[
            # Inner prefetch: dense + sparse → RRF candidates
            models.Prefetch(
                prefetch=[
                    models.Prefetch(
                        query=dense_vec.tolist(),
                        using="dense",
                        limit=PREFETCH_LIMIT,
                        filter=filt,
                    ),
                    models.Prefetch(
                        query=models.SparseVector(
                            indices=sparse_vec.indices.tolist(),
                            values=sparse_vec.values.tolist(),
                        ),
                        using="sparse",
                        limit=PREFETCH_LIMIT,
                        filter=filt,
                    ),
                ],
                query=models.FusionQuery(fusion=models.Fusion.RRF),
                limit=RRF_LIMIT,  # narrowed candidate set for ColBERT
            )
        ],
        # Outer query: ColBERT MaxSim reranking of the RRF candidates
        query=colbert_vec.tolist(),
        using="colbert",
        limit=limit,
        with_payload=True,
    )
    return _format_results(results.points)


# ---------------------------------------------------------------------------
# Convenience: print results to stdout
# ---------------------------------------------------------------------------

def print_results(results: list[dict], *, show_text: bool = False) -> None:
    if not results:
        print("  (no results)")
        return
    for r in results:
        print(
            f"  [{r['rank']:2d}] score={r['score']:.4f}  "
            f"{r.get('section_title', '?')!r}  →  {r.get('section_url', '?')}"
        )
        if show_text:
            snippet = r.get("chunk_text", "")[:200].replace("\n", " ")
            print(f"       {snippet} …")
