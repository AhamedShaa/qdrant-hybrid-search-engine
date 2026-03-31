"""
Embed documentation chunks with three models and upsert them to Qdrant.

Pipeline per batch:
    chunk_text  ──► dense_model   ──► 384-dim float vector
                ──► sparse_model  ──► BM25 sparse vector (indices + values)
                ──► colbert_model ──► (n_tokens × 128) multivector
"""

from __future__ import annotations

import numpy as np
from tqdm import tqdm

from fastembed import TextEmbedding, SparseTextEmbedding, LateInteractionTextEmbedding
from qdrant_client import QdrantClient
from qdrant_client import models

from config import (
    COLLECTION_NAME,
    DENSE_MODEL,
    SPARSE_MODEL,
    COLBERT_MODEL,
    BATCH_SIZE,
)


# ---------------------------------------------------------------------------
# Model initialisation (lazy singletons)
# ---------------------------------------------------------------------------

_dense_model: TextEmbedding | None = None
_sparse_model: SparseTextEmbedding | None = None
_colbert_model: LateInteractionTextEmbedding | None = None


def _get_models() -> tuple[TextEmbedding, SparseTextEmbedding, LateInteractionTextEmbedding]:
    global _dense_model, _sparse_model, _colbert_model
    if _dense_model is None:
        print("Loading dense model …")
        _dense_model = TextEmbedding(DENSE_MODEL)
    if _sparse_model is None:
        print("Loading sparse (BM25) model …")
        _sparse_model = SparseTextEmbedding(SPARSE_MODEL)
    if _colbert_model is None:
        print("Loading ColBERT model …")
        _colbert_model = LateInteractionTextEmbedding(COLBERT_MODEL)
    return _dense_model, _sparse_model, _colbert_model


# ---------------------------------------------------------------------------
# Embedding helpers
# ---------------------------------------------------------------------------

def embed_batch(
    texts: list[str],
    dense_model: TextEmbedding,
    sparse_model: SparseTextEmbedding,
    colbert_model: LateInteractionTextEmbedding,
) -> tuple[list, list, list]:
    """
    Return (dense_vecs, sparse_vecs, colbert_vecs) for a list of texts.

    - dense_vecs   : list of 1-D numpy arrays, shape (384,)
    - sparse_vecs  : list of SparseEmbedding objects  (.indices, .values)
    - colbert_vecs : list of 2-D numpy arrays, shape (n_tokens, 128)
    """
    dense_vecs = list(dense_model.embed(texts))
    sparse_vecs = list(sparse_model.embed(texts))
    colbert_vecs = list(colbert_model.embed(texts))
    return dense_vecs, sparse_vecs, colbert_vecs


# ---------------------------------------------------------------------------
# Upsert
# ---------------------------------------------------------------------------

def _build_point(
    chunk: dict,
    dense_vec: np.ndarray,
    sparse_vec,
    colbert_vec: np.ndarray,
) -> models.PointStruct:
    """Build a single PointStruct from a chunk + its three embeddings."""
    point_id = chunk["_chunk_idx"]

    # Payload: everything except the internal index field
    payload = {k: v for k, v in chunk.items() if k != "_chunk_idx"}

    return models.PointStruct(
        id=point_id,
        vector={
            "dense": dense_vec.tolist(),
            "sparse": models.SparseVector(
                indices=sparse_vec.indices.tolist(),
                values=sparse_vec.values.tolist(),
            ),
            # ColBERT: list of per-token 128-dim vectors
            "colbert": colbert_vec.tolist(),
        },
        payload=payload,
    )


def ingest_chunks(client: QdrantClient, chunks: list[dict]) -> None:
    """
    Embed and upsert all chunks in batches.

    Args:
        client: Initialised QdrantClient.
        chunks: Chunk dicts from chunker.chunk_pages(), each with _chunk_idx.
    """
    dense_model, sparse_model, colbert_model = _get_models()

    total = len(chunks)
    print(f"Ingesting {total} chunks in batches of {BATCH_SIZE} …")

    with tqdm(total=total, unit="chunk") as pbar:
        for batch_start in range(0, total, BATCH_SIZE):
            batch = chunks[batch_start: batch_start + BATCH_SIZE]
            texts = [c["chunk_text"] for c in batch]

            dense_vecs, sparse_vecs, colbert_vecs = embed_batch(
                texts, dense_model, sparse_model, colbert_model
            )

            points = [
                _build_point(chunk, d, s, c)
                for chunk, d, s, c in zip(batch, dense_vecs, sparse_vecs, colbert_vecs)
            ]

            client.upsert(
                collection_name=COLLECTION_NAME,
                points=points,
                wait=True,
            )
            pbar.update(len(batch))

    print(f"Ingestion complete. {total} points upserted.")


# ---------------------------------------------------------------------------
# Query-time embedding (exported for use by search.py)
# ---------------------------------------------------------------------------

def embed_query(
    query: str,
) -> tuple[np.ndarray, object, np.ndarray]:
    """
    Embed a single query string with all three models.

    Returns:
        (dense_vec, sparse_vec, colbert_vec)
        - dense_vec   : shape (384,)
        - sparse_vec  : SparseEmbedding with .indices and .values
        - colbert_vec : shape (n_tokens, 128)
    """
    dense_model, sparse_model, colbert_model = _get_models()

    # Use query_embed() at query time — different tokenisation/normalisation
    dense_vec = next(dense_model.query_embed([query]))
    sparse_vec = next(sparse_model.query_embed([query]))
    colbert_vec = next(colbert_model.query_embed([query]))

    return dense_vec, sparse_vec, colbert_vec
