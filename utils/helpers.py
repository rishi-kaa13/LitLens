"""General formatting and validation helpers for LitLens."""

from __future__ import annotations

import hashlib
import re
from typing import Iterable, List, Optional

from database.models import Paper


def normalize_doi(doi: Optional[str]) -> Optional[str]:
    """Normalize a DOI string by stripping URL prefixes and whitespace."""
    if not doi:
        return None
    cleaned = doi.strip()
    cleaned = re.sub(r"^https?://(dx\.)?doi\.org/", "", cleaned, flags=re.IGNORECASE)
    cleaned = cleaned.strip().lower()
    return cleaned or None


def normalize_arxiv_id(arxiv_id: Optional[str]) -> Optional[str]:
    """Normalize an arXiv identifier, stripping URL prefixes and version suffixes."""
    if not arxiv_id:
        return None
    cleaned = arxiv_id.strip()
    cleaned = re.sub(r"^https?://arxiv\.org/(abs|pdf)/", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\.pdf$", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"v\d+$", "", cleaned, flags=re.IGNORECASE)
    cleaned = cleaned.strip().lower()
    return cleaned or None


def normalize_title(title: Optional[str]) -> str:
    """Normalize a paper title for fuzzy and exact deduplication."""
    if not title:
        return ""
    lowered = title.lower()
    alnum = re.sub(r"[^a-z0-9\s]", " ", lowered)
    return re.sub(r"\s+", " ", alnum).strip()


def build_canonical_paper_id(
    doi: Optional[str] = None,
    arxiv_id: Optional[str] = None,
    semantic_scholar_id: Optional[str] = None,
    title: str = "",
) -> str:
    """Create a deterministic canonical ID for a paper record."""
    norm_doi = normalize_doi(doi)
    if norm_doi:
        return f"doi:{norm_doi}"
    norm_arxiv = normalize_arxiv_id(arxiv_id)
    if norm_arxiv:
        return f"arxiv:{norm_arxiv}"
    if semantic_scholar_id:
        return f"s2:{semantic_scholar_id.strip()}"
    norm_t = normalize_title(title) or "untitled"
    digest = hashlib.sha1(norm_t.encode("utf-8")).hexdigest()[:16]
    return f"title:{digest}"


def build_academic_url(
    doi: Optional[str] = None,
    arxiv_id: Optional[str] = None,
    fallback_url: Optional[str] = None,
) -> str:
    """Return the best genuine academic source URL for a paper."""
    norm_doi = normalize_doi(doi)
    if norm_doi:
        return f"https://doi.org/{norm_doi}"
    norm_arxiv = normalize_arxiv_id(arxiv_id)
    if norm_arxiv:
        return f"https://arxiv.org/abs/{norm_arxiv}"
    return (fallback_url or "").strip()


def format_authors(authors: Iterable[str], max_authors: int = 4) -> str:
    """Format an author list concisely while preserving full accuracy."""
    author_list = [a.strip() for a in authors if a and a.strip()]
    if not author_list:
        return "Authors unavailable"
    if len(author_list) <= max_authors:
        return ", ".join(author_list)
    return f"{', '.join(author_list[:max_authors])} et al."


def format_citation_apa(paper: Paper, index: Optional[int] = None) -> str:
    """Format a verified academic reference strictly from retrieved paper metadata."""
    authors_str = format_authors(paper.authors, max_authors=5)
    year_str = str(paper.year) if paper.year else "n.d."
    venue_str = f" {paper.venue}." if paper.venue else ""
    doi_or_url = f" https://doi.org/{paper.doi}" if paper.doi else (f" {paper.url}" if paper.url else "")
    prefix = f"[{index}] " if index is not None else ""
    return f"{prefix}{authors_str} ({year_str}). {paper.title}.{venue_str}{doi_or_url}".strip()


def truncate_text(text: str, max_chars: int = 420) -> str:
    """Truncate text cleanly at a word boundary."""
    cleaned = (text or "").strip()
    if len(cleaned) <= max_chars:
        return cleaned
    clipped = cleaned[:max_chars].rsplit(" ", 1)[0]
    return f"{clipped}..."
