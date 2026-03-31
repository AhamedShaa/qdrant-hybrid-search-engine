"""
Parse raw HTML pages into structured documentation chunks.

Each chunk corresponds to one heading-delimited section and carries the
full payload schema required by the Qdrant collection.
"""

import re
from typing import Any
from urllib.parse import urlparse

from bs4 import BeautifulSoup, NavigableString, Tag

from config import MAX_CHUNK_CHARS, MIN_CHUNK_CHARS, PREV_NEXT_CHARS

# Heading levels we split on (h1 starts a page, h2/h3 split sections)
_SPLIT_HEADINGS = {"h1", "h2", "h3"}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _slugify(text: str) -> str:
    """Convert heading text to a URL-fragment slug (GitHub-style)."""
    text = text.lower().strip()
    text = re.sub(r"[^\w\s-]", "", text)
    text = re.sub(r"[\s_]+", "-", text)
    text = re.sub(r"-+", "-", text).strip("-")
    return text


def _breadcrumbs_from_url(url: str) -> list[str]:
    """
    Derive breadcrumbs from URL segments, e.g.
    /documentation/guides/configuration/ → ["Documentation", "Guides", "Configuration"]
    """
    path = urlparse(url).path.strip("/")
    parts = [p for p in path.split("/") if p]
    return [p.replace("-", " ").title() for p in parts]


def _infer_tags(breadcrumbs: list[str], section_title: str) -> list[str]:
    """Build a tag list from breadcrumbs + significant words in the heading."""
    tags: list[str] = []
    # Skip very generic first crumb ("Documentation")
    for crumb in breadcrumbs[1:]:
        tag = crumb.lower().replace(" ", "-")
        if tag and tag not in tags:
            tags.append(tag)
    # Add significant words from the section title (>3 chars)
    for word in re.findall(r"[a-z][a-z0-9-]{2,}", section_title.lower()):
        if word not in tags:
            tags.append(word)
    return tags[:10]  # cap at 10 tags


def _clean_text(element: Tag) -> str:
    """Extract and normalise plain text from a BeautifulSoup element."""
    text = element.get_text(separator=" ", strip=True)
    # Collapse whitespace
    text = re.sub(r"\s+", " ", text).strip()
    return text


def _collect_section_text(start_tag: Tag, heading_tags: set[str]) -> str:
    """
    Collect all text between `start_tag` and the next same-or-higher heading,
    staying within the parent container.
    """
    parts: list[str] = []
    node = start_tag.next_sibling
    while node is not None:
        if isinstance(node, Tag):
            if node.name in heading_tags:
                break
            parts.append(node.get_text(separator=" ", strip=True))
        elif isinstance(node, NavigableString):
            stripped = str(node).strip()
            if stripped:
                parts.append(stripped)
        node = node.next_sibling
    text = re.sub(r"\s+", " ", " ".join(parts)).strip()
    return text[:MAX_CHUNK_CHARS]


# ---------------------------------------------------------------------------
# Main chunker
# ---------------------------------------------------------------------------

def _find_page_title(soup: BeautifulSoup, url: str) -> str:
    """Extract the page <title> (strip site suffix)."""
    title_tag = soup.find("title")
    if title_tag:
        title = title_tag.get_text(strip=True)
        # Strip common " | Qdrant" suffix
        title = re.sub(r"\s*[\|–—]\s*Qdrant.*$", "", title).strip()
        if title:
            return title
    # Fallback: last URL segment
    parts = urlparse(url).path.strip("/").split("/")
    return parts[-1].replace("-", " ").title() if parts else "Qdrant Docs"


def chunk_page(url: str, html: str) -> list[dict[str, Any]]:
    """
    Parse a single documentation page and return a list of chunk payloads.

    Each chunk represents one section (heading + body text) with context
    from the previous and next section.
    """
    soup = BeautifulSoup(html, "html.parser")

    # Remove navigation, header, footer, script, style clutter
    for tag in soup(["nav", "header", "footer", "script", "style", "aside"]):
        tag.decompose()

    page_title = _find_page_title(soup, url)
    breadcrumbs = _breadcrumbs_from_url(url)
    page_url = urlparse(url).path  # relative path only

    # Find the main content area (article, main, or body fallback)
    content = (
        soup.find("article")
        or soup.find("main")
        or soup.find(class_=re.compile(r"content|docs-content|markdown"))
        or soup.body
    )
    if content is None:
        return []

    # Collect all headings in document order
    headings = content.find_all(_SPLIT_HEADINGS)
    if not headings:
        # Treat the whole page as one chunk (no headings found)
        body_text = _clean_text(content)
        if len(body_text) < MIN_CHUNK_CHARS:
            return []
        return [{
            "page_title": page_title,
            "section_title": page_title,
            "page_url": page_url,
            "section_url": page_url,
            "breadcrumbs": breadcrumbs,
            "chunk_text": body_text[:MAX_CHUNK_CHARS],
            "prev_section_text": "",
            "next_section_text": "",
            "tags": _infer_tags(breadcrumbs, page_title),
        }]

    # Extract raw section texts first (needed for prev/next context)
    raw_sections: list[dict] = []
    for heading in headings:
        section_title = heading.get_text(strip=True)
        slug = heading.get("id") or _slugify(section_title)
        section_url = f"{page_url}#{slug}"
        chunk_text = _collect_section_text(heading, _SPLIT_HEADINGS)
        raw_sections.append({
            "section_title": section_title,
            "section_url": section_url,
            "chunk_text": chunk_text,
        })

    # Build final chunk payloads with prev/next context
    chunks: list[dict[str, Any]] = []
    for i, sec in enumerate(raw_sections):
        if len(sec["chunk_text"]) < MIN_CHUNK_CHARS:
            continue

        prev_text = raw_sections[i - 1]["chunk_text"][:PREV_NEXT_CHARS] if i > 0 else ""
        next_text = raw_sections[i + 1]["chunk_text"][:PREV_NEXT_CHARS] if i < len(raw_sections) - 1 else ""
        tags = _infer_tags(breadcrumbs, sec["section_title"])

        chunks.append({
            "page_title": page_title,
            "section_title": sec["section_title"],
            "page_url": page_url,
            "section_url": sec["section_url"],
            "breadcrumbs": breadcrumbs,
            "chunk_text": sec["chunk_text"],
            "prev_section_text": prev_text,
            "next_section_text": next_text,
            "tags": tags,
        })

    return chunks


def chunk_pages(pages: list[dict]) -> list[dict[str, Any]]:
    """
    Chunk a list of ``{"url": str, "html": str}`` page dicts.

    Returns all chunks in order with a globally unique ``_chunk_idx`` field
    (used as the Qdrant point ID during ingestion).
    """
    all_chunks: list[dict] = []
    for page in pages:
        page_chunks = chunk_page(page["url"], page["html"])
        all_chunks.extend(page_chunks)

    # Assign stable integer IDs
    for idx, chunk in enumerate(all_chunks):
        chunk["_chunk_idx"] = idx

    return all_chunks
