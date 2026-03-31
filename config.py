"""
Central configuration for the Qdrant Documentation Hybrid Search Engine.

All tuneable parameters are defined here so that experiments can be reproduced
by changing a single file.  See README.md — "Configuration Reference" for the
rationale behind every default value.
"""

import os
from dotenv import load_dotenv

load_dotenv()

# --- Qdrant connection ---
QDRANT_URL: str = os.environ["QDRANT_URL"]
QDRANT_API_KEY: str = os.environ["QDRANT_API_KEY"]

# --- Collection ---
COLLECTION_NAME = "docs_search"

# --- Vector dimensions ---
DENSE_DIM = 384    # BAAI/bge-small-en-v1.5
COLBERT_DIM = 128  # colbert-ir/colbertv2.0 token dimension

# --- Model names (FastEmbed) ---
DENSE_MODEL = "BAAI/bge-small-en-v1.5"
SPARSE_MODEL = "Qdrant/bm25"
COLBERT_MODEL = "colbert-ir/colbertv2.0"

# --- Ingestion ---
MAX_CHUNK_CHARS = 1500   # max chars per chunk_text
MIN_CHUNK_CHARS = 50     # skip sections shorter than this
BATCH_SIZE = 32          # points per upsert batch (ColBERT is memory-heavy)
PREV_NEXT_CHARS = 200    # chars to keep from adjacent sections

# --- Crawling ---
SITEMAP_URL = "https://qdrant.tech/sitemap.xml"
DOCS_PREFIX = "https://qdrant.tech/documentation"
RAW_HTML_DIR = "data/raw_html"
REQUEST_DELAY = 0.3      # seconds between HTTP requests

# --- Search ---
PREFETCH_LIMIT = 100     # candidates per dense/sparse arm
RRF_LIMIT = 20           # candidates passed from RRF into ColBERT reranker
DEFAULT_TOP_K = 10
