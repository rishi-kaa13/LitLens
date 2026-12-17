"""Tests for deduplication, semantic/lexical ranking, and NLP extraction."""

from __future__ import annotations

from database.models import Paper
from utils.ranking import SemanticRanker, deduplicate_papers
from utils.text_processing import (
    clean_abstract,
    extract_author_reported_segments,
    extract_keywords_tfidf,
)


def test_deduplicate_papers_merges_doi_and_title_duplicates() -> None:
    p_s2 = Paper(
        id="s2:1",
        title="Retrieval-Augmented Generation for Clinical Decision Support",
        authors=["A. Smith"],
        year=2024,
        abstract="Short abstract.",
        doi="https://doi.org/10.1234/RAG.2024",
        citation_count=22,
        source="Semantic Scholar",
        url="https://semanticscholar.org/paper/1",
    )
    p_cr = Paper(
        id="cr:1",
        title="Retrieval-Augmented Generation for Clinical Decision Support",
        authors=["A. Smith", "B. Jones"],
        year=2024,
        abstract="Much longer abstract detailing clinical retrieval augmented generation evaluated on MIMIC-IV.",
        venue="Journal of Biomedical Informatics",
        doi="10.1234/rag.2024",
        citation_count=18,
        source="Crossref",
        url="https://doi.org/10.1234/rag.2024",
    )
    p_arxiv = Paper(
        id="arxiv:2401.00001",
        title="Retrieval Augmented Generation for Clinical Decision Support",
        authors=["A. Smith", "B. Jones"],
        year=2024,
        abstract="",
        arxiv_id="2401.00001v2",
        source="arXiv",
        url="https://arxiv.org/abs/2401.00001",
    )

    deduped = deduplicate_papers([p_s2, p_cr, p_arxiv])
    assert len(deduped) == 1
    merged = deduped[0]
    assert merged.citation_count == 22
    assert merged.venue == "Journal of Biomedical Informatics"
    assert "Semantic Scholar" in merged.source
    assert "Crossref" in merged.source
    assert "arXiv" in merged.source
    assert merged.url == "https://doi.org/10.1234/rag.2024"


def test_ranker_orders_relevant_papers_higher() -> None:
    ranker = SemanticRanker()
    p_relevant = Paper(
        id="rel",
        title="Graph Neural Networks for Molecular Property Prediction",
        abstract="We evaluate message-passing graph neural networks on molecular benchmarks across diverse chemical datasets.",
        citation_count=30,
        source="Semantic Scholar",
    )
    p_offtopic = Paper(
        id="off",
        title="Economic Impacts of Urban Rail Transit Expansion",
        abstract="A regression study of municipal commuter ridership and real estate pricing across metropolitan districts.",
        citation_count=5,
        source="Crossref",
    )
    ranked = ranker.rank_papers("graph neural networks molecular", [p_offtopic, p_relevant])
    assert ranked[0].id == "rel"
    assert ranked[0].relevance_score > ranked[1].relevance_score


def test_ranker_prioritizes_papers_with_abstracts_without_excluding_empty_abstracts() -> None:
    ranker = SemanticRanker()
    p_no_abstract = Paper(
        id="cr-no-abs",
        title="Machine Learning in Healthcare",
        abstract="",
        citation_count=20,
        source="Crossref",
    )
    p_with_abstract = Paper(
        id="arxiv-with-abs",
        title="Privacy-Preserving Machine Learning for Healthcare Systems",
        abstract=(
            "We investigate privacy-preserving machine learning pipelines in clinical healthcare settings, "
            "evaluating federated models on electronic health record benchmarks."
        ),
        citation_count=None,
        source="arXiv",
    )
    ranked = ranker.rank_papers("Machine Learning in Healthcare", [p_no_abstract, p_with_abstract])
    assert len(ranked) == 2
    assert ranked[0].id == "arxiv-with-abs"
    assert ranked[1].id == "cr-no-abs"
    assert ranked[0].relevance_score > ranked[1].relevance_score


def test_clean_abstract_and_cue_extraction() -> None:
    raw = "<jats:p>Abstract: Hallucinations remain a major problem in medical LLMs. We propose a retrieval pipeline evaluated on PubMedQA. Results show 14% higher factual precision, however latency overhead is a limitation.</jats:p>"
    cleaned = clean_abstract(raw)
    assert "<jats:p>" not in cleaned
    segments = extract_author_reported_segments(cleaned)
    assert segments["research_problem"] is not None
    assert segments["dataset"] is not None
    assert segments["key_findings"] is not None
    assert segments["limitations"] is not None

    kws = extract_keywords_tfidf([cleaned], top_k=5)
    assert len(kws) > 0
