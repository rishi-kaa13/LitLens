"""Utility helpers package for LitLens."""

from utils.helpers import (
    build_academic_url,
    build_canonical_paper_id,
    format_authors,
    format_citation_apa,
    normalize_arxiv_id,
    normalize_doi,
    normalize_title,
    truncate_text,
)
from utils.ranking import SemanticRanker, deduplicate_papers
from utils.text_processing import (
    clean_abstract,
    extract_author_reported_segments,
    extract_keywords_tfidf,
    split_sentences,
    suggest_related_topics,
)

__all__ = [
    "SemanticRanker",
    "build_academic_url",
    "build_canonical_paper_id",
    "clean_abstract",
    "deduplicate_papers",
    "extract_author_reported_segments",
    "extract_keywords_tfidf",
    "format_authors",
    "format_citation_apa",
    "normalize_arxiv_id",
    "normalize_doi",
    "normalize_title",
    "split_sentences",
    "suggest_related_topics",
    "truncate_text",
]
