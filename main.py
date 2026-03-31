#!/usr/bin/env python3
"""
Qdrant Documentation Hybrid Search Engine
==========================================

Commands
--------
  ingest              Crawl docs, chunk, embed (dense+sparse+ColBERT), upsert
  search <query>      Run all four search modes and display results
  evaluate            Compute Recall@10, MRR, P50/P95 for all pipelines

Examples
--------
  python main.py ingest
  python main.py search "how to configure HNSW parameters"
  python main.py evaluate
  python main.py ingest --recreate          # drop + recreate collection first
  python main.py search "BM25 sparse" --mode hybrid_colbert --top-k 5
"""

import argparse
import sys

from src.collection import get_client, create_collection, print_collection_info
from src.fetch_docs import get_doc_urls, iter_pages
from src.chunker import chunk_pages
from src.ingest import ingest_chunks
from src.search import (
    dense_only,
    sparse_only,
    hybrid_rrf,
    hybrid_colbert,
    print_results,
)
from src.evaluate import run_evaluation
from config import DEFAULT_TOP_K


# ---------------------------------------------------------------------------
# Sub-commands
# ---------------------------------------------------------------------------

def cmd_ingest(args: argparse.Namespace) -> None:
    client = get_client()
    create_collection(client, recreate=args.recreate)

    print("\nStep 1/3 — Fetching documentation pages …")
    urls = get_doc_urls()
    print(f"  Found {len(urls)} documentation URLs.")
    pages = list(iter_pages(urls, force=args.force_fetch))
    print(f"  {len(pages)} pages loaded.")

    print("\nStep 2/3 — Chunking pages …")
    chunks = chunk_pages(pages)
    print(f"  {len(chunks)} chunks produced.")

    print("\nStep 3/3 — Embedding and upserting …")
    ingest_chunks(client, chunks)

    print_collection_info(client)


def cmd_search(args: argparse.Namespace) -> None:
    client = get_client()
    query = args.query
    top_k = args.top_k
    mode = args.mode

    search_fns = {
        "dense":          ("Dense only",        dense_only),
        "sparse":         ("Sparse only",        sparse_only),
        "hybrid_rrf":     ("Hybrid RRF",         hybrid_rrf),
        "hybrid_colbert": ("Hybrid + ColBERT",   hybrid_colbert),
        "all":            None,
    }

    print(f'\nQuery: "{query}"')

    if mode == "all":
        for key, (label, fn) in [
            ("dense",          ("Dense only",       dense_only)),
            ("sparse",         ("Sparse only",      sparse_only)),
            ("hybrid_rrf",     ("Hybrid RRF",       hybrid_rrf)),
            ("hybrid_colbert", ("Hybrid + ColBERT", hybrid_colbert)),
        ]:
            print(f"\n── {label} ──")
            results = fn(client, query, limit=top_k)
            print_results(results, show_text=args.show_text)
    else:
        label, fn = search_fns[mode]
        print(f"\n── {label} ──")
        results = fn(client, query, limit=top_k)
        print_results(results, show_text=args.show_text)


def cmd_evaluate(args: argparse.Namespace) -> None:
    client = get_client()
    run_evaluation(client, top_k=args.top_k)


# ---------------------------------------------------------------------------
# Argument parser
# ---------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="main.py",
        description="Qdrant Documentation Hybrid Search Engine",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # -- ingest --
    p_ingest = sub.add_parser("ingest", help="Crawl, chunk, embed, and upsert docs")
    p_ingest.add_argument(
        "--recreate",
        action="store_true",
        help="Drop and recreate the Qdrant collection before ingesting",
    )
    p_ingest.add_argument(
        "--force-fetch",
        action="store_true",
        dest="force_fetch",
        help="Re-download all pages even if cached on disk",
    )

    # -- search --
    p_search = sub.add_parser("search", help="Search the documentation")
    p_search.add_argument("query", help="Search query string")
    p_search.add_argument(
        "--mode",
        choices=["dense", "sparse", "hybrid_rrf", "hybrid_colbert", "all"],
        default="all",
        help="Search pipeline to use (default: all — runs all four for comparison)",
    )
    p_search.add_argument(
        "--top-k",
        type=int,
        default=DEFAULT_TOP_K,
        dest="top_k",
        help=f"Number of results to return (default: {DEFAULT_TOP_K})",
    )
    p_search.add_argument(
        "--show-text",
        action="store_true",
        dest="show_text",
        help="Print a snippet of the chunk_text for each result",
    )

    # -- evaluate --
    p_eval = sub.add_parser("evaluate", help="Run evaluation suite on all pipelines")
    p_eval.add_argument(
        "--top-k",
        type=int,
        default=DEFAULT_TOP_K,
        dest="top_k",
        help=f"Evaluate Recall@K and MRR@K (default: {DEFAULT_TOP_K})",
    )

    return parser


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = build_parser()
    args = parser.parse_args()

    dispatch = {
        "ingest":   cmd_ingest,
        "search":   cmd_search,
        "evaluate": cmd_evaluate,
    }
    dispatch[args.command](args)
