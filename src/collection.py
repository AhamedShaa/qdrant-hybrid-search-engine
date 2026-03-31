"""
Create (or recreate) the Qdrant collection that stores:
  - "dense"   : 384-dim cosine vectors  (BAAI/bge-small-en-v1.5)
  - "sparse"  : BM25 sparse vectors     (Qdrant/bm25 with IDF modifier)
  - "colbert" : 128-dim multivectors    (colbert-ir/colbertv2.0, MaxSim)
"""

from qdrant_client import QdrantClient
from qdrant_client import models

from config import (
    COLLECTION_NAME,
    DENSE_DIM,
    COLBERT_DIM,
    QDRANT_URL,
    QDRANT_API_KEY,
)


def get_client() -> QdrantClient:
    return QdrantClient(url=QDRANT_URL, api_key=QDRANT_API_KEY, timeout=60)


def collection_exists(client: QdrantClient) -> bool:
    existing = [c.name for c in client.get_collections().collections]
    return COLLECTION_NAME in existing


def create_collection(client: QdrantClient, *, recreate: bool = False) -> None:
    """
    Create the collection.  If `recreate=True` drops any existing collection
    with the same name first.
    """
    if collection_exists(client):
        if not recreate:
            print(f"Collection '{COLLECTION_NAME}' already exists — skipping creation.")
            return
        print(f"Dropping existing collection '{COLLECTION_NAME}' …")
        client.delete_collection(COLLECTION_NAME)

    print(f"Creating collection '{COLLECTION_NAME}' …")
    client.create_collection(
        collection_name=COLLECTION_NAME,
        vectors_config={
            # Dense semantic vectors
            "dense": models.VectorParams(
                size=DENSE_DIM,
                distance=models.Distance.COSINE
            ),
            # ColBERT late-interaction multivectors
            # m=0 disables HNSW so Qdrant falls back to exact search,
            # which is correct for variable-length multivectors.
            "colbert": models.VectorParams(
                size=COLBERT_DIM,
                distance=models.Distance.COSINE,
                multivector_config=models.MultiVectorConfig(
                    comparator=models.MultiVectorComparator.MAX_SIM,
                ),
                hnsw_config=models.HnswConfigDiff(m=0),
            ),
        },
        sparse_vectors_config={
            # BM25-style sparse vectors with IDF-weighted scoring
            "sparse": models.SparseVectorParams(),
        },
        # Optimiser settings tuned for a moderate-size docs corpus
        optimizers_config=models.OptimizersConfigDiff(
            indexing_threshold=20_000,
        ),
    )

    # Payload indexes for faceted filtering
    client.create_payload_index(
        collection_name=COLLECTION_NAME,
        field_name="tags",
        field_schema=models.PayloadSchemaType.KEYWORD,
    )
    client.create_payload_index(
        collection_name=COLLECTION_NAME,
        field_name="breadcrumbs",
        field_schema=models.PayloadSchemaType.KEYWORD,
    )

    print("Collection created successfully.")


def print_collection_info(client: QdrantClient) -> None:
    info = client.get_collection(COLLECTION_NAME)
    print(f"\nCollection '{COLLECTION_NAME}':")
    print(f"  points count  : {info.points_count}")
    print(f"  status        : {info.status}")
