"""Deduplication and semantic/lexical ranking utilities for LitLens."""

from __future__ import annotations

import math
import os
import re
from difflib import SequenceMatcher
from typing import List, Optional, Sequence

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from database.models import Paper
from utils.helpers import (
    build_academic_url,
    build_canonical_paper_id,
    normalize_arxiv_id,
    normalize_doi,
    normalize_title,
)


class SemanticRanker:
    """Ranks academic papers and computes pairwise text similarity.

    Uses TF-IDF cosine similarity as a fast, deterministic baseline and optionally
    blends SentenceTransformer dense embeddings when enabled and available locally.
    """

    def __init__(self) -> None:
        self._embedder = None
        self._embedder_attempted = False

    def _get_embedder(self):
        """Lazily load SentenceTransformer if enabled and available."""
        if self._embedder_attempted:
            return self._embedder
        self._embedder_attempted = True
        enabled = os.getenv("ENABLE_EMBEDDINGS", "true").strip().lower() in {"1", "true", "yes"}
        if not enabled:
            return None
        try:
            from sentence_transformers import SentenceTransformer

            # Use local cache first to avoid stalling when offline or in restricted sandboxes.
            self._embedder = SentenceTransformer("all-MiniLM-L6-v2", local_files_only=True)
        except Exception:
            self._embedder = None
        return self._embedder

    def compute_query_similarities(self, query: str, documents: Sequence[str]) -> List[float]:
        """Compute normalized similarity scores between a query and each document."""
        if not documents:
            return []
        cleaned_docs = [doc.strip() if doc and doc.strip() else "untitled" for doc in documents]
        embedder = self._get_embedder()
        if embedder is not None:
            try:
                q_vec = embedder.encode([query], normalize_embeddings=True)
                d_vecs = embedder.encode(cleaned_docs, normalize_embeddings=True)
                sims = np.dot(d_vecs, q_vec[0])
                return [float(max(0.0, min(1.0, s))) for s in sims]
            except Exception:
                pass

        try:
            vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
            matrix = vectorizer.fit_transform([query] + cleaned_docs)
            sims = cosine_similarity(matrix[0:1], matrix[1:]).flatten()
            return [float(max(0.0, min(1.0, s))) for s in sims]
        except ValueError:
            return [0.0 for _ in cleaned_docs]

    def compute_pairwise_matrix(self, documents: Sequence[str]) -> np.ndarray:
        """Compute an NxN cosine similarity matrix across documents."""
        n = len(documents)
        if n == 0:
            return np.zeros((0, 0))
        if n == 1:
            return np.ones((1, 1))

        cleaned_docs = [doc.strip() if doc and doc.strip() else "untitled" for doc in documents]
        embedder = self._get_embedder()
        if embedder is not None:
            try:
                vecs = embedder.encode(cleaned_docs, normalize_embeddings=True)
                return np.clip(np.dot(vecs, vecs.T), 0.0, 1.0)
            except Exception:
                pass

        try:
            vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
            matrix = vectorizer.fit_transform(cleaned_docs)
            return np.clip(cosine_similarity(matrix), 0.0, 1.0)
        except ValueError:
            return np.eye(n)

    def rank_papers(self, query: str, papers: List[Paper]) -> List[Paper]:
        """Score and sort papers, prioritising genuine abstracts without excluding abstract-less records."""
        if not papers:
            return []

        title_docs = [p.title or "untitled" for p in papers]
        full_docs = [f"{p.title}. {p.abstract}" for p in papers]
        title_sims = self.compute_query_similarities(query, title_docs)
        body_sims = self.compute_query_similarities(query, full_docs)

        max_title_sim = max(title_sims) if title_sims else 1.0
        max_body_sim = max(body_sims) if body_sims else 1.0
        stopwords = {"a", "an", "and", "by", "for", "from", "in", "into", "of", "on", "or", "the", "to", "with"}
        query_terms = {t for t in re.findall(r"[a-z0-9]+", (query or "").lower()) if t not in stopwords}

        for idx, paper in enumerate(papers):
            norm_title_sim = (title_sims[idx] / max_title_sim) if max_title_sim > 0 else 0.0
            norm_body_sim = (body_sims[idx] / max_body_sim) if max_body_sim > 0 else 0.0

            doc_terms = set(re.findall(r"[a-z0-9]+", full_docs[idx].lower()))
            term_coverage = (len(query_terms & doc_terms) / len(query_terms)) if query_terms else 0.0

            base_relevance = 0.45 * norm_body_sim + 0.25 * norm_title_sim + 0.30 * term_coverage
            citation_bonus = 0.0
            if paper.citation_count is not None and paper.citation_count > 0:
                citation_bonus = min(0.08, 0.02 * math.log10(paper.citation_count + 1))

            has_abstract = len((paper.abstract or "").strip()) >= 40
            if has_abstract:
                # Genuine-abstract papers score in [0.30, 1.00] so relevant abstracts outrank abstract-less titles.
                score = min(1.0, 0.30 + 0.62 * base_relevance + citation_bonus)
            else:
                # Papers without abstracts remain included, ranked after relevant papers that have abstracts.
                score = min(0.29, 0.24 * base_relevance + 0.5 * citation_bonus)

            paper.relevance_score = round(score, 4)

        papers.sort(
            key=lambda p: (
                1 if len((p.abstract or "").strip()) >= 40 else 0,
                p.relevance_score,
                p.citation_count or 0,
                p.year or 0,
            ),
            reverse=True,
        )
        return papers


def _merge_paper_pair(primary: Paper, incoming: Paper) -> Paper:
    """Merge metadata from two duplicate paper records into the richest representation."""
    merged_authors = (
        incoming.authors if len(incoming.authors) > len(primary.authors) else primary.authors
    )
    merged_abstract = (
        incoming.abstract
        if len(incoming.abstract or "") > len(primary.abstract or "")
        else primary.abstract
    )

    sources = {s.strip() for s in (primary.source or "").split(",") if s.strip()}
    sources |= {s.strip() for s in (incoming.source or "").split(",") if s.strip()}

    citation_count: Optional[int]
    if primary.citation_count is not None and incoming.citation_count is not None:
        citation_count = max(primary.citation_count, incoming.citation_count)
    else:
        citation_count = (
            primary.citation_count
            if primary.citation_count is not None
            else incoming.citation_count
        )

    reference_count: Optional[int]
    if primary.reference_count is not None and incoming.reference_count is not None:
        reference_count = max(primary.reference_count, incoming.reference_count)
    else:
        reference_count = (
            primary.reference_count
            if primary.reference_count is not None
            else incoming.reference_count
        )

    doi = primary.doi or incoming.doi
    arxiv_id = primary.arxiv_id or incoming.arxiv_id
    s2_id = primary.semantic_scholar_id or incoming.semantic_scholar_id
    title = primary.title if len(primary.title) >= len(incoming.title) else incoming.title
    url = build_academic_url(doi=doi, arxiv_id=arxiv_id, fallback_url=primary.url or incoming.url)

    return Paper(
        id=build_canonical_paper_id(
            doi=doi,
            arxiv_id=arxiv_id,
            semantic_scholar_id=s2_id,
            title=title,
        ),
        title=title,
        normalized_title=normalize_title(title),
        authors=merged_authors,
        year=primary.year or incoming.year,
        abstract=merged_abstract,
        venue=primary.venue or incoming.venue,
        doi=doi,
        arxiv_id=arxiv_id,
        semantic_scholar_id=s2_id,
        citation_count=citation_count,
        reference_count=reference_count,
        source=", ".join(sorted(sources)) or "Unknown",
        url=url,
        relevance_score=max(primary.relevance_score, incoming.relevance_score),
        fields=sorted(set(primary.fields or []) | set(incoming.fields or [])),
    )


def deduplicate_papers(papers: Sequence[Paper]) -> List[Paper]:
    """Deduplicate papers using DOI, arXiv ID, Semantic Scholar ID, and normalized title."""
    deduped: List[Paper] = []

    for candidate in papers:
        c_doi = normalize_doi(candidate.doi)
        c_arxiv = normalize_arxiv_id(candidate.arxiv_id)
        c_s2 = (candidate.semantic_scholar_id or "").strip() or None
        c_title = normalize_title(candidate.title)

        candidate.doi = c_doi
        candidate.arxiv_id = c_arxiv
        candidate.normalized_title = c_title
        candidate.url = build_academic_url(c_doi, c_arxiv, candidate.url)
        candidate.id = build_canonical_paper_id(c_doi, c_arxiv, c_s2, candidate.title)

        match_index: Optional[int] = None
        for idx, existing in enumerate(deduped):
            if c_doi and existing.doi and c_doi == existing.doi:
                match_index = idx
                break
            if c_arxiv and existing.arxiv_id and c_arxiv == existing.arxiv_id:
                match_index = idx
                break
            if c_s2 and existing.semantic_scholar_id and c_s2 == existing.semantic_scholar_id:
                match_index = idx
                break
            if c_title and existing.normalized_title:
                if c_title == existing.normalized_title:
                    match_index = idx
                    break
                if len(c_title) >= 20 and len(existing.normalized_title) >= 20:
                    ratio = SequenceMatcher(None, c_title, existing.normalized_title).ratio()
                    if ratio >= 0.92:
                        match_index = idx
                        break

        if match_index is not None:
            deduped[match_index] = _merge_paper_pair(deduped[match_index], candidate)
        else:
            deduped.append(candidate)

    return deduped
