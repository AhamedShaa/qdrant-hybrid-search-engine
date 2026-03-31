"""
Crawl the Qdrant documentation site and cache raw HTML to disk.

Usage (standalone):
    python -m src.fetch_docs
"""

import os
import time
import hashlib
import re
from pathlib import Path
from typing import Iterator

import requests
from bs4 import BeautifulSoup

from config import SITEMAP_URL, DOCS_PREFIX, RAW_HTML_DIR, REQUEST_DELAY

_SESSION = requests.Session()
_SESSION.headers.update({"User-Agent": "qdrant-docs-indexer/1.0"})


# ---------------------------------------------------------------------------
# Sitemap parsing
# ---------------------------------------------------------------------------

def _fetch_sitemap_urls(sitemap_url: str) -> list[str]:
    """Return all <loc> URLs from the sitemap (including nested sitemaps)."""
    resp = _SESSION.get(sitemap_url, timeout=15)
    resp.raise_for_status()
    soup = BeautifulSoup(resp.text, "xml")

    # Handle sitemap index (list of sitemaps)
    sitemap_tags = soup.find_all("sitemap")
    if sitemap_tags:
        urls: list[str] = []
        for tag in sitemap_tags:
            loc = tag.find("loc")
            if loc:
                urls.extend(_fetch_sitemap_urls(loc.text.strip()))
        return urls

    # Regular sitemap
    return [loc.text.strip() for loc in soup.find_all("loc")]


def get_doc_urls() -> list[str]:
    """Return all documentation page URLs from the sitemap."""
    all_urls = _fetch_sitemap_urls(SITEMAP_URL)
    doc_urls = [u for u in all_urls if u.startswith(DOCS_PREFIX)]
    # Deduplicate while preserving order
    seen: set[str] = set()
    result: list[str] = []
    for u in doc_urls:
        if u not in seen:
            seen.add(u)
            result.append(u)
    return result


# ---------------------------------------------------------------------------
# Caching / fetching
# ---------------------------------------------------------------------------

def _url_to_cache_path(url: str) -> Path:
    """Map a URL to a stable cache file path under RAW_HTML_DIR."""
    key = hashlib.md5(url.encode()).hexdigest()
    return Path(RAW_HTML_DIR) / f"{key}.html"


def fetch_page(url: str, *, force: bool = False) -> str:
    """
    Fetch a page, returning its HTML.  Results are cached on disk.

    Args:
        url:   The URL to fetch.
        force: Re-download even if cached.
    """
    cache_path = _url_to_cache_path(url)
    if not force and cache_path.exists():
        return cache_path.read_text(encoding="utf-8")

    time.sleep(REQUEST_DELAY)
    resp = _SESSION.get(url, timeout=15)
    resp.raise_for_status()
    html = resp.text

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(html, encoding="utf-8")
    return html


def iter_pages(urls: list[str], *, force: bool = False) -> Iterator[dict]:
    """
    Yield ``{"url": str, "html": str}`` for every URL.

    Skips URLs that return HTTP errors and prints a warning.
    """
    for i, url in enumerate(urls, 1):
        try:
            html = fetch_page(url, force=force)
            yield {"url": url, "html": html}
            if i % 20 == 0:
                print(f"  fetched {i}/{len(urls)} pages …")
        except requests.HTTPError as exc:
            print(f"  [WARN] skipping {url}: {exc}")


# ---------------------------------------------------------------------------
# CLI helper
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    print("Fetching documentation URLs from sitemap …")
    urls = get_doc_urls()
    print(f"Found {len(urls)} documentation pages.")
    print("Downloading pages (cached) …")
    pages = list(iter_pages(urls))
    print(f"Done. {len(pages)} pages ready in '{RAW_HTML_DIR}/'.")
