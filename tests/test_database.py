"""Database persistence and dashboard metric accuracy tests."""

from __future__ import annotations

from pathlib import Path

from database.db import DatabaseManager
from database.models import (
    ComparisonResult,
    DRAFT_SECTION_ORDER,
    Paper,
    PaperAnalysis,
    ResearchDraft,
)


def _sample_paper(idx: int = 1, doi: str | None = None) -> Paper:
    return Paper(
        id=f"p-{idx}",
        title=f"Sample Research Paper {idx}",
        normalized_title=f"sample research paper {idx}",
        authors=["Alice Researcher", "Bob Scientist"],
        year=2024,
        abstract=(
            "This paper addresses retrieval latency limitations in clinical QA. "
            "We propose a hybrid sparse-dense retrieval framework evaluated on PubMedQA. "
            "Results show a 12% F1 improvement, however domain shift remains a limitation. "
            "Future work will explore multilingual adaptation."
        ),
        venue="Journal of Medical AI",
        doi=doi or f"10.1000/litlens.{idx}",
        citation_count=15,
        source="Semantic Scholar",
        url=f"https://doi.org/{doi or f'10.1000/litlens.{idx}'}",
    )


def test_fresh_database_has_zero_metrics(tmp_path: Path) -> None:
    db = DatabaseManager(str(tmp_path / "fresh.db"))
    metrics = db.get_dashboard_metrics()
    assert metrics.papers_discovered == 0
    assert metrics.papers_saved == 0
    assert metrics.papers_analyzed == 0
    assert metrics.comparisons_completed == 0
    assert metrics.drafts_generated == 0
    assert db.get_recent_activity() == []


def test_failed_operations_do_not_increment_metrics(tmp_path: Path) -> None:
    db = DatabaseManager(str(tmp_path / "fail_check.db"))
    paper = _sample_paper(1)
    db.upsert_papers([paper])

    failed_analysis = PaperAnalysis(
        paper_id=paper.id,
        paper_title=paper.title,
        research_problem="Unavailable",
        research_objectives="Unavailable",
        methodology="Unavailable",
        dataset="Unavailable",
        key_findings="Unavailable",
        limitations="Unavailable",
        future_scope="Unavailable",
        author_reported={},
        ai_interpretation={},
        generation_mode="unavailable",
        disclaimer="Abstract missing",
        status="failed",
        error_message="No abstract",
    )
    db.save_paper_analysis(failed_analysis)

    failed_cmp = ComparisonResult(
        paper_ids=[paper.id],
        paper_titles=[paper.title],
        comparison_rows=[],
        similarities=[],
        differences=[],
        common_limitations=[],
        contrasting_methodologies=[],
        unexplored_areas=[],
        generation_mode="unavailable",
        disclaimer="Need 2-5 papers",
        status="failed",
        error_message="Too few papers",
    )
    db.save_comparison(failed_cmp)
    db.log_activity("analysis", "failed", "Failed analysis")

    metrics = db.get_dashboard_metrics()
    assert metrics.papers_discovered == 1
    assert metrics.papers_analyzed == 0
    assert metrics.comparisons_completed == 0
    assert db.get_recent_activity() == []


def test_deduplicated_upsert_and_reading_list_crud(tmp_path: Path) -> None:
    db = DatabaseManager(str(tmp_path / "library.db"))
    p1 = _sample_paper(1, doi="10.1000/shared")
    p1_dup = _sample_paper(2, doi="10.1000/shared")
    p1_dup.id = "other-id"
    p1_dup.source = "Crossref"

    db.upsert_papers([p1])
    db.upsert_papers([p1_dup])
    assert db.get_dashboard_metrics().papers_discovered == 1

    saved_first = db.save_paper_to_library(p1, topic_tag="Clinical RAG")
    saved_second = db.save_paper_to_library(p1, topic_tag="Clinical RAG")
    assert saved_first is True
    assert saved_second is False
    assert db.get_dashboard_metrics().papers_saved == 1

    assert db.update_saved_paper(p1.id, reading_status="Completed", topic_tag="Healthcare NLP", notes="Key baseline")
    entries = db.get_saved_papers(status_filter="Completed", topic_filter="Healthcare NLP")
    assert len(entries) == 1
    assert entries[0].notes == "Key baseline"

    assert db.remove_saved_paper(p1.id) is True
    assert db.get_dashboard_metrics().papers_saved == 0


def test_draft_versioning_counts_unique_draft_keys(tmp_path: Path) -> None:
    db = DatabaseManager(str(tmp_path / "drafts.db"))
    sections = {sec: f"Content for {sec}" for sec in DRAFT_SECTION_ORDER}
    draft = ResearchDraft(
        draft_key="draft-abc123",
        version=1,
        title="Clinical QA Proposal",
        topic="Clinical QA",
        source_paper_ids=[],
        sections=sections,
        generation_mode="nlp_fallback",
        disclaimer="Planned research.",
    )
    v1 = db.save_draft(draft, create_new_version=True)
    v2 = db.save_draft(v1, create_new_version=True)
    assert v1.version == 1
    assert v2.version == 2
    assert db.get_dashboard_metrics().drafts_generated == 1
    assert len(db.get_all_drafts()) == 2
