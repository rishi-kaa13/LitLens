"""NLP text processing, keyword extraction, and abstract cue mining for LitLens."""

from __future__ import annotations

import html
import re
from typing import Dict, List, Optional, Sequence, Tuple

from sklearn.feature_extraction.text import TfidfVectorizer

from database.models import Paper


_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9])")

_CUE_PATTERNS: Dict[str, Tuple[str, ...]] = {
    "research_problem": (
        "problem",
        "challenge",
        "limitation",
        "bottleneck",
        "difficulty",
        "suffer from",
        "remains open",
        "lack of",
        "struggle",
        "hard to",
        "address the",
        "issue",
    ),
    "research_objectives": (
        "we propose",
        "this paper presents",
        "this study aims",
        "we aim",
        "objective",
        "we introduce",
        "we investigate",
        "we develop",
        "in this work",
        "to address this",
        "we design",
        "goal",
    ),
    "methodology": (
        "method",
        "framework",
        "architecture",
        "algorithm",
        "model",
        "approach",
        "pipeline",
        "transformer",
        "neural",
        "training",
        "optimization",
        "using",
        "based on",
        "we employ",
        "we formulate",
    ),
    "dataset": (
        "dataset",
        "benchmark",
        "corpus",
        "evaluated on",
        "experiments on",
        "tested on",
        "imagenet",
        "coco",
        "glue",
        "squad",
        "mnist",
        "cifar",
        "mimic",
        "pubmed",
        "wmt",
        "samples",
        "patients",
        "records",
    ),
    "key_findings": (
        "results show",
        "we demonstrate",
        "outperform",
        "achieve",
        "accuracy",
        "f1",
        "bleu",
        "improvement",
        "experiments show",
        "findings",
        "we observe",
        "significant",
        "state-of-the-art",
        "better than",
    ),
    "limitations": (
        "limitation",
        "however",
        "although",
        "constrained",
        "drawback",
        "overhead",
        "costly",
        "fail",
        "sensitive to",
        "assume",
        "assumption",
        "restricted to",
        "only evaluated",
    ),
    "future_scope": (
        "future work",
        "future research",
        "extend",
        "promising direction",
        "plan to",
        "will explore",
        "further investigation",
        "open direction",
        "remain to be",
    ),
}


def clean_abstract(raw_text: Optional[str]) -> str:
    """Clean HTML/JATS markup and normalize whitespace in retrieved abstracts."""
    if not raw_text:
        return ""
    unescaped = html.unescape(raw_text)
    no_tags = re.sub(r"<[^>]+>", " ", unescaped)
    no_abstract_prefix = re.sub(r"^\s*abstract\s*[:\-]?\s*", "", no_tags, flags=re.IGNORECASE)
    return re.sub(r"\s+", " ", no_abstract_prefix).strip()


def split_sentences(text: str) -> List[str]:
    """Split academic prose into clean sentences."""
    cleaned = re.sub(r"\s+", " ", (text or "").strip())
    if not cleaned:
        return []
    parts = _SENTENCE_SPLIT_RE.split(cleaned)
    return [p.strip() for p in parts if len(p.strip()) > 15]


def extract_keywords_tfidf(texts: Sequence[str], top_k: int = 12) -> List[str]:
    """Extract representative domain keywords and bigrams using TF-IDF."""
    valid_texts = [t.strip() for t in texts if t and t.strip()]
    if not valid_texts:
        return []

    try:
        vectorizer = TfidfVectorizer(
            stop_words="english",
            ngram_range=(1, 2),
            max_features=200,
            min_df=1,
            token_pattern=r"(?u)\b[a-zA-Z][a-zA-Z0-9\-]{2,}\b",
        )
        matrix = vectorizer.fit_transform(valid_texts)
        scores = matrix.sum(axis=0).A1
        terms = vectorizer.get_feature_names_out()
        ranked_indices = scores.argsort()[::-1]

        keywords: List[str] = []
        seen_roots = set()
        generic_stop = {
            "paper",
            "study",
            "propose",
            "proposed",
            "results",
            "method",
            "approach",
            "using",
            "based",
            "show",
            "model",
            "models",
            "data",
            "work",
            "research",
            "analysis",
            "performance",
        }
        for idx in ranked_indices:
            term = str(terms[idx]).strip()
            if term in generic_stop:
                continue
            # Avoid adding both unigram and nearly identical substring if redundant
            if any(term == existing or (len(term.split()) == 1 and term in existing.split()) for existing in seen_roots):
                continue
            keywords.append(term)
            seen_roots.add(term)
            if len(keywords) >= top_k:
                break
        return keywords
    except ValueError:
        return []


def extract_author_reported_segments(abstract: str) -> Dict[str, Optional[str]]:
    """Extract sentences directly grounded in the paper abstract for each analysis slot.

    Returns None for any slot where the abstract contains no explicit cue evidence.
    """
    sentences = split_sentences(clean_abstract(abstract))
    extracted: Dict[str, Optional[str]] = {field: None for field in _CUE_PATTERNS}
    if not sentences:
        return extracted

    for field, cues in _CUE_PATTERNS.items():
        matched: List[str] = []
        for sent in sentences:
            lowered = sent.lower()
            if any(cue in lowered for cue in cues):
                matched.append(sent)
        if matched:
            extracted[field] = " ".join(matched[:2])

    # Fallback: if objectives wasn't matched by cues, first sentence often states topic/objective
    if extracted["research_objectives"] is None and sentences:
        first = sentences[0]
        if any(w in first.lower() for w in ("this", "we", "study", "paper", "present", "propose")):
            extracted["research_objectives"] = first

    return extracted


def suggest_related_topics(
    query: str,
    papers: Sequence[Paper],
    keywords: Sequence[str],
    limit: int = 8,
) -> List[str]:
    """Derive related research topics from retrieved paper fields and TF-IDF keyphrases."""
    query_lower = (query or "").strip().lower()
    query_tokens = set(re.findall(r"[a-z0-9]+", query_lower))
    candidates: List[str] = []
    seen = set()

    for paper in papers:
        for field in paper.fields or []:
            f_clean = field.strip()
            f_lower = f_clean.lower()
            if f_clean and f_lower != query_lower and f_lower not in seen:
                candidates.append(f_clean)
                seen.add(f_lower)

    for kw in keywords:
        kw_clean = kw.strip()
        kw_lower = kw_clean.lower()
        kw_tokens = set(re.findall(r"[a-z0-9]+", kw_lower))
        if kw_clean and kw_lower not in seen and not kw_tokens.issubset(query_tokens):
            candidates.append(kw_clean.title() if " " in kw_clean else kw_clean)
            seen.add(kw_lower)

    return candidates[:limit]
