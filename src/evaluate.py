"""
Evaluation suite for the hybrid search engine.

Metrics computed per pipeline:
  - Recall@K  : fraction of queries where the relevant section appears in top-K
  - MRR       : Mean Reciprocal Rank (first relevant hit; 0 if not in top-K)
  - P50 / P95 latency (ms)

The test set is a curated list of (query, relevant_section_url) pairs derived
from the Qdrant documentation.  The `relevant_section_url` is compared with the
``section_url`` field in the retrieved payload.
"""

from __future__ import annotations

import time
import statistics
from typing import Callable

from qdrant_client import QdrantClient

from src.search import dense_only, sparse_only, hybrid_rrf, hybrid_colbert
from config import DEFAULT_TOP_K

# ---------------------------------------------------------------------------
# Ground-truth test queries
# ---------------------------------------------------------------------------

TEST_QUERIES: list[dict] = [
    # --- Core concepts ---
    {
        "query": "how to configure HNSW parameters",
        "relevant_url": ["/documentation/overview/",
        "/documentation/operations/configuration/",
        "/articles/filterable-hnsw/"],
        "query_type": "how-to"
    },
    {
        "query": "scalar quantization compression",
        "relevant_url": ["/documentation/manage-data/quantization/",
        "/articles/scalar-quantization/",
        "/articles/vector-search-resource-optimization/"],
        "query_type": "conceptual"
    },
    {
        "query": "create a Qdrant collection",
        "relevant_url": ["/documentation/manage-data/collections/"],
        "query_type": "how-to"
    },
    {
        "query": "payload filtering conditions",
        "relevant_url": ["/documentation/search/filtering/",
        "/documentation/manage-data/payload/"],
        "query_type": "filtering"
    },
    {
        "query": "sparse vectors BM25",
        "relevant_url": ["/documentation/inference/",
        "/documentation/manage-data/vectors/",
        "/articles/sparse-vectors/",
        "/articles/bm42/"],
        "query_type": "conceptual"
    },
    {
        "query": "multivector ColBERT late interaction",
        "relevant_url": ["/documentation/tutorials-search-engineering/using-multivector-representations/",
        "/documentation/manage-data/vectors/"],
        "query_type": "conceptual"
    },
    {
        "query": "hybrid search RRF fusion",
        "relevant_url": ["/documentation/search/hybrid-queries/",
        "/documentation/tutorials-search-engineering/hybrid-search-fastembed/"],
        "query_type": "conceptual"
    },
    {
        "query": "batch upsert points",
        "relevant_url": ["/documentation/manage-data/points/",
        "/course/essentials/day-4/large-scale-ingestion/"],
        "query_type": "how-to"
    },
    {
        "query": "qdrant cloud authentication API key",
        "relevant_url": ["/documentation/cloud/authentication/",
        "/documentation/cloud-api/"],
        "query_type": "configuration"
    },
    {
        "query": "on-disk vector storage",
        "relevant_url": ["/documentation/manage-data/storage/"],
        "query_type": "performance"
    },
    {
        "query": "named vectors multiple embeddings",
        "relevant_url": ["/documentation/tutorials-search-engineering/retrieval-quality/"],
        "query_type": "how-to"
    },
    {
        "query": "distance metric cosine dot product euclid",
        "relevant_url": ["/documentation/manage-data/vectors/"],
        "query_type": "conceptual"
    },
    {
        "query": "scroll API pagination",
        "relevant_url": ["/documentation/search/explore/"],
        "query_type": "api_reference"
    },
    {
        "query": "payload index keyword",
        "relevant_url": ["/documentation/manage-data/indexing/",
        "/documentation/manage-data/payload/"],
        "query_type": "filtering"
    },
    {
        "query": "fastembed text embedding python",
        "relevant_url": ["/documentation/fastembed/",
        "/documentation/fastembed/fastembed-quickstart/"],
        "query_type": "how-to"
    },
    {
        "query": "collection snapshot backup restore",
        "relevant_url": ["/documentation/operations/snapshots/"],
        "query_type": "storage"
    },
    {
        "query": "distributed deployment sharding",
        "relevant_url": ["/documentation/operations/distributed_deployment/",
        "/documentation/overview/"],
        "query_type": "deployment"
    },
    {
        "query": "recommendation positive negative examples",
        "relevant_url": ["/documentation/search/explore/"],
        "query_type": "how-to"
    },
    {
        "query": "reranking search results",
        "relevant_url": ["/documentation/search-precision/reranking-semantic-search/",
        "/documentation/tutorials-search-engineering/reranking-hybrid-search/"],
        "query_type": "conceptual"
    },
    {
        "query": "vector lookup by ID",
        "relevant_url": ["/documentation/manage-data/points/",
        "/documentation/search/search/"],
        "query_type": "how-to"
    },
    {
        "query": "WAL write ahead log durability",
        "relevant_url": ["/documentation/manage-data/storage/",
        "/documentation/operations/configuration/"],
        "query_type": "storage"
    },
    {
        "query": "memmap storage segments",
        "relevant_url": ["/documentation/manage-data/storage/",
        "/articles/indexing-optimization/"],
        "query_type": "storage"
    },
    {
        "query": "exact search full scan",
        "relevant_url": ["/documentation/search/search/",
        "/documentation/tutorials-search-engineering/retrieval-quality/"],
        "query_type": "conceptual"
    },
    {
        "query": "gRPC API performance",
        "relevant_url": ["/documentation/interfaces/",
        "/documentation/cloud-api/"],
        "query_type": "api_reference"
    },
    {
        "query": "collection aliases renaming",
        "relevant_url": ["/documentation/manage-data/collections/"],
        "query_type": "how-to"
    },

]

TOP_K = DEFAULT_TOP_K  # evaluate Recall@TOP_K and MRR@TOP_K


# ---------------------------------------------------------------------------
# Matching logic
# ---------------------------------------------------------------------------

def _is_relevant(result: dict, relevant_url_fragments: str | list) -> bool:
    """
    A result is considered relevant if its ``section_url`` contains any of the
    ``relevant_url_fragments`` substrings (case-insensitive).
    """
    if isinstance(relevant_url_fragments, list):
        return any(_is_relevant(result, frag) for frag in relevant_url_fragments)
    section_url = result.get("section_url", "").lower()
    page_url = result.get("page_url", "").lower()
    fragment = relevant_url_fragments.lower()
    return fragment in section_url or fragment in page_url


# ---------------------------------------------------------------------------
# Metric computation
# ---------------------------------------------------------------------------

def _run_pipeline(
    client: QdrantClient,
    search_fn: Callable,
    queries: list[dict],
    top_k: int,
) -> dict:
    """
    Run `search_fn` for every query and compute evaluation metrics.

    Returns a dict with keys:
        recall, mrr, latencies_ms, p50_ms, p95_ms
    """
    hits = 0
    rr_sum = 0.0
    latencies: list[float] = []

    for item in queries:
        t0 = time.perf_counter()
        results = search_fn(client, item["query"], limit=top_k)
        elapsed_ms = (time.perf_counter() - t0) * 1000
        latencies.append(elapsed_ms)

        # Find first relevant rank
        first_rank: int | None = None
        for r in results:
            if _is_relevant(r, item["relevant_url"]):
                first_rank = r["rank"]
                break

        if first_rank is not None:
            hits += 1
            rr_sum += 1.0 / first_rank

    n = len(queries)
    latencies_sorted = sorted(latencies)
    p50 = statistics.median(latencies_sorted)
    p95_idx = int(0.95 * n) - 1
    p95 = latencies_sorted[max(p95_idx, 0)]

    return {
        "recall": hits / n,
        "mrr": rr_sum / n,
        "p50_ms": p50,
        "p95_ms": p95,
        "latencies_ms": latencies,
    }


# ---------------------------------------------------------------------------
# Main evaluation entry point
# ---------------------------------------------------------------------------

def run_evaluation(client: QdrantClient, top_k: int = TOP_K) -> None:
    """
    Evaluate all four search pipelines and print an ablation table.
    """
    pipelines = [
        ("Dense only",          dense_only),
        ("Sparse only",         sparse_only),
        ("Hybrid RRF",          hybrid_rrf),
        ("Hybrid + ColBERT",    hybrid_colbert),
    ]

    print(f"\nEvaluating {len(TEST_QUERIES)} queries  |  Recall@{top_k}, MRR@{top_k}\n")
    print(f"{'Pipeline':<22}  {'Recall@'+str(top_k):<12}  {'MRR':<8}  {'P50 (ms)':<10}  {'P95 (ms)'}")
    print("-" * 72)

    for name, fn in pipelines:
        metrics = _run_pipeline(client, fn, TEST_QUERIES, top_k)
        print(
            f"{name:<22}  "
            f"{metrics['recall']:.3f}{'':>8}  "
            f"{metrics['mrr']:.3f}{'':>4}  "
            f"{metrics['p50_ms']:>8.1f}    "
            f"{metrics['p95_ms']:>8.1f}"
        )

    print()
