# Qdrant Documentation Hybrid Search Engine

A hybrid semantic search engine over the [Qdrant documentation](https://qdrant.tech/documentation) that demonstrates four retrieval pipelines: dense-only, sparse-only, RRF fusion, and RRF + ColBERT reranking.

---

## Table of Contents

- [Quick Start](#quick-start)
- [Architecture](#architecture)
- [Design Decisions](#design-decisions)
- [Configuration Reference](#configuration-reference)
- [Evaluation](#evaluation)
- [Reproducibility](#reproducibility)

---

## Quick Start

### 1. Prerequisites

- Python 3.10+
- A [Qdrant Cloud](https://cloud.qdrant.io) cluster (or local Qdrant via Docker)

### 2. Environment

Copy the template and fill in your credentials:

```bash
cp .env.example .env
# Edit .env — set QDRANT_URL and QDRANT_API_KEY
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

For a fully pinned environment (exact reproducibility):

```bash
pip install -r requirements.txt
pip freeze > requirements.lock
# Next time: pip install -r requirements.lock
```

### 4. Run

```bash
# Crawl, chunk, embed, and upsert all docs
python main.py ingest

# Search (runs all four pipelines for comparison)
python main.py search "how to configure HNSW parameters"

# Run the evaluation suite (Recall@10, MRR, latency)
python main.py evaluate
```

---

## Architecture

```
Qdrant docs sitemap
        │
        ▼
  fetch_docs.py        ← crawl & cache raw HTML to data/raw_html/
        │
        ▼
   chunker.py          ← parse HTML, split on h1/h2/h3 headings
        │
        ▼
   ingest.py           ← embed with three models, upsert to Qdrant
        │
   ┌────┼──────────────┐
   │    │              │
dense sparse        colbert
(384d) (BM25)    (n_tok×128d)
        │
        ▼
  Qdrant collection
        │
        ▼
   search.py           ← four retrieval modes
        │
   ┌────┼────────────────────────┐
   │    │            │           │
dense sparse    hybrid_rrf  hybrid_colbert
                  (RRF)     (RRF → ColBERT)
```

### Data flow — ingestion

| Step | Module | What happens |
|------|--------|--------------|
| Crawl | `fetch_docs.py` | Parses sitemap XML, downloads every `/documentation/*` page, caches HTML by URL-hash |
| Chunk | `chunker.py` | Strips nav/footer/scripts; splits on h1/h2/h3; trims to `MAX_CHUNK_CHARS`; attaches `prev_section_text` / `next_section_text` context |
| Embed | `ingest.py` | Runs each chunk through three FastEmbed models; builds `PointStruct` with named vectors |
| Upsert | `ingest.py` | Batched upsert to Qdrant (`BATCH_SIZE` points per call) |

### Data flow — search

| Mode | Description |
|------|-------------|
| `dense_only` | ANN on the `dense` vector (cosine) |
| `sparse_only` | BM25 on the `sparse` vector |
| `hybrid_rrf` | Dense + sparse prefetch → server-side RRF fusion |
| `hybrid_colbert` | Dense + sparse → RRF (top `RRF_LIMIT`) → ColBERT MaxSim reranking |

---

## Design Decisions

### Embedding models

| Role | Model | Rationale |
|------|-------|-----------|
| Dense | `BAAI/bge-small-en-v1.5` (384 dim) | Compact English model with strong MTEB scores; 384 dims keeps index small and queries fast. Larger models give marginal gains on technical docs. |
| Sparse | `Qdrant/bm25` | BM25 excels at exact keyword recall for rare technical terms (e.g. `HNSW`, `memmap`, gRPC endpoint names) that dense models may not distinguish. IDF weighting is applied server-side. |
| Late-interaction | `colbert-ir/colbertv2.0` (128 dim/token) | Token-level MaxSim reranking catches fine-grained matches that single-vector models miss; used only in the reranking stage (not for ANN) to avoid the cost of full ColBERT retrieval. |

### Two-stage retrieval (RRF → ColBERT)

A full ColBERT index over thousands of chunks would require exact search (no HNSW for variable-length multivectors), making it too slow for first-stage retrieval at scale.
**Decision:** use dense + sparse ANN for fast candidate generation, fuse with RRF, then apply ColBERT only to the shortlist (`RRF_LIMIT = 20`). This gives near-ColBERT quality at ANN speed.

The ColBERT vector field is configured with `hnsw_config=HnswConfigDiff(m=0)` — this disables HNSW so Qdrant falls back to exact search, which is correct for multivectors.

### RRF over score-based fusion

Dense cosine scores and sparse BM25 scores live on incompatible scales. Rank-based fusion (RRF) is scale-invariant: it uses rank position only (`1 / (k + rank)`), making it robust without any calibration step.

### Heading-based chunking

Documentation pages are naturally structured by headings. Splitting at h1/h2/h3 produces semantically coherent units that align with what users search for (a concept, a procedure, an API).
Alternatives considered:
- **Fixed-size sliding window** — breaks semantic units arbitrarily; discarded.
- **Sentence-level chunks** — too granular for technical docs; loses context; discarded.

### `prev_section_text` / `next_section_text` context

Neighbouring sections are included (truncated to `PREV_NEXT_CHARS = 200`) as separate payload fields. This lets the LLM downstream reconstruct context without inflating the embedded chunk text, which would dilute the embedding signal.

### Payload indexes (`tags`, `breadcrumbs`)

Keyword indexes on `tags` and `breadcrumbs` enable fast faceted filtering (e.g., restrict to `/documentation/guides/*` pages) without full collection scans.

### HTTP caching (`data/raw_html/`)

Pages are cached on disk by URL MD5 hash. This means:
- Subsequent `ingest` calls skip network I/O (use `--force-fetch` to refresh).
- The corpus is reproducible: the same HTML generates the same chunks and embeddings.

---

## Configuration Reference

All tuneable parameters live in [config.py](config.py). The table below documents each value and the rationale for its default.

| Parameter | Default | Rationale |
|-----------|---------|-----------|
| `COLLECTION_NAME` | `"docs_search"` | Logical name; change if you run multiple experiments in parallel. |
| `DENSE_DIM` | `384` | Must match `BAAI/bge-small-en-v1.5` output dimension. |
| `COLBERT_DIM` | `128` | Must match `colbert-ir/colbertv2.0` per-token dimension. |
| `DENSE_MODEL` | `BAAI/bge-small-en-v1.5` | See model selection rationale above. |
| `SPARSE_MODEL` | `Qdrant/bm25` | BM25 with IDF modifier via FastEmbed. |
| `COLBERT_MODEL` | `colbert-ir/colbertv2.0` | Standard ColBERT checkpoint. |
| `MAX_CHUNK_CHARS` | `1500` | Keeps chunks within embedding model context limits while preserving full sections. Increase for pages with very long prose; decrease if latency is a concern. |
| `MIN_CHUNK_CHARS` | `50` | Skips stub sections (e.g., heading-only anchors with no body). |
| `BATCH_SIZE` | `32` | ColBERT multivectors are memory-heavy. 32 prevents OOM on a typical dev machine (16 GB RAM). Increase on high-RAM servers to speed up ingestion. |
| `PREV_NEXT_CHARS` | `200` | Short neighbour excerpt for LLM context; long enough to be useful, short enough not to dominate the payload. |
| `SITEMAP_URL` | `https://qdrant.tech/sitemap.xml` | Entry point for recursive sitemap parsing. |
| `DOCS_PREFIX` | `https://qdrant.tech/documentation` | URL prefix filter; only pages under this path are indexed. |
| `RAW_HTML_DIR` | `data/raw_html` | Local cache directory. Safe to delete and re-fetch. |
| `REQUEST_DELAY` | `0.3 s` | Polite crawl rate; prevents rate-limiting by the docs server. |
| `PREFETCH_LIMIT` | `100` | Candidates fetched per retrieval arm (dense, sparse) before fusion. Higher values improve recall at the cost of fusion overhead. |
| `RRF_LIMIT` | `20` | Candidates passed from RRF to ColBERT reranker. ColBERT exact search is O(n × query_tokens × chunk_tokens); keeping this small bounds latency. |
| `DEFAULT_TOP_K` | `10` | Final results returned to the caller. |

---

## Evaluation

The evaluation suite ([src/evaluate.py](src/evaluate.py)) runs 25 curated queries with known-relevant URLs and computes:

| Metric | Definition |
|--------|-----------|
| `Recall@K` | Fraction of queries where a relevant section appears in the top-K results |
| `MRR@K` | Mean Reciprocal Rank — `mean(1 / rank_of_first_relevant)` |
| `P50 / P95 latency` | Median and 95th-percentile end-to-end query latency (ms) |

```bash
python main.py evaluate
python main.py evaluate --top-k 5
```

The test queries cover seven categories: `how-to`, `conceptual`, `filtering`, `configuration`, `api_reference`, `storage`, and `deployment` — ensuring the pipeline is not over-fitted to any single query type.

---

## Reproducibility

### Checklist

- [ ] Use the same Python version: **3.10**
- [ ] Install from `requirements.txt` (minimum bounds) or a generated `requirements.lock` (exact pins)
- [ ] Set `QDRANT_URL` and `QDRANT_API_KEY` in `.env`
- [ ] Run `python main.py ingest` — cached HTML in `data/raw_html/` ensures identical chunks
- [ ] Run `python main.py evaluate` — compare against the table below

### Generating a lock file

```bash
pip install -r requirements.txt
pip freeze > requirements.lock
# Commit requirements.lock for exact environment reproduction
```

### Reference evaluation results

Run on the default configuration (`TOP_K=10`, Qdrant Cloud `sa-east-1`):

| Pipeline | Recall@10 | MRR | P50 (ms) | P95 (ms) |
|----------|-----------|-----|----------|----------|
| Dense only | 0.800 | 0.447 | 418.6 | 438.3|
| Sparse only |0.840 | 0.551 | 396.7 | 409.0
| Hybrid RRF |0.800 | 0.568 | 422.4 | 450.4
| Hybrid + ColBERT |0.840 | 0.615 | 625.1 | 702.4

> Fill in these numbers after running `python main.py evaluate` on your cluster. Commit the results so future runs can be compared against a baseline.

### What can change results

| Factor | Impact |
|--------|--------|
| Qdrant docs content | Pages change over time; `--force-fetch` re-crawls |
| Model versions (FastEmbed) | Pin `fastembed` to lock model weights |
| `PREFETCH_LIMIT` / `RRF_LIMIT` | Directly affects recall/latency trade-off |
| `MAX_CHUNK_CHARS` | Changes chunk boundaries → different point IDs |
| Qdrant server version | May affect ANN index behaviour |
