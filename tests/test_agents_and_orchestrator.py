"""End-to-end tests for all five agents, orchestrator, and DraftGenerator."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

from agents.orchestrator import AgentOrchestrator
from database.db import DatabaseManager
from database.models import DRAFT_SECTION_ORDER, Paper


def _make_papers() -> list[Paper]:
    return [
        Paper(
            id="doi:10.1000/p1",
            title="Sparse-Dense Retrieval for Biomedical Question Answering",
            authors=["A. Patel", "R. Nair"],
            year=2023,
            abstract=(
                "Biomedical QA models suffer from out-of-domain terminology mismatch. "
                "We propose a hybrid BM25 and dense bi-encoder pipeline evaluated on PubMedQA. "
                "Experiments show 8.4% accuracy improvement, however cross-lingual generalization remains limited. "
                "Future work will test multilingual biomedical corpora."
            ),
            venue="BioNLP Workshop",
            doi="10.1000/p1",
            citation_count=19,
            source="Semantic Scholar",
            url="https://doi.org/10.1000/p1",
            fields=["Computer Science", "Biomedical NLP"],
        ),
        Paper(
            id="doi:10.1000/p2",
            title="Citation-Aware Language Models for Clinical Literature Synthesis",
            authors=["L. Chen", "M. Garcia"],
            year=2024,
            abstract=(
                "Large language models often fabricate references in clinical summaries. "
                "This study presents a verification-guided decoding framework using grounded citation indices. "
                "Results show reduced hallucination rates, although high computational overhead constrains deployment."
            ),
            venue="JAMIA",
            doi="10.1000/p2",
            citation_count=11,
            source="Crossref",
            url="https://doi.org/10.1000/p2",
            fields=["Medical Informatics", "NLP"],
        ),
        Paper(
            id="arxiv:2405.99999",
            title="Unselected Background Paper on Quantum Error Correction",
            authors=["Q. Theorist"],
            year=2024,
            abstract="This paper investigates surface codes for fault-tolerant quantum computing.",
            arxiv_id="2405.99999",
            source="arXiv",
            url="https://arxiv.org/abs/2405.99999",
        ),
    ]


def test_discovery_orchestration_with_mocked_apis(tmp_path: Path) -> None:
    db = DatabaseManager(str(tmp_path / "orch.db"))
    orch = AgentOrchestrator(db=db)
    papers = _make_papers()[:2]

    with (
        patch.object(orch.discovery_agent.s2_service, "search_papers", return_value=([papers[0]], "OK (1)")),
        patch.object(orch.discovery_agent.arxiv_service, "search_papers", return_value=([], "OK (0)")),
        patch.object(orch.discovery_agent.crossref_service, "search_papers", return_value=([papers[1]], "OK (1)")),
    ):
        res = orch.run_discovery("clinical retrieval", use_cache=False)

    assert len(res.papers) == 2
    assert res.topic_overview.background
    assert len(res.keywords) > 0
    assert db.get_dashboard_metrics().papers_discovered == 2


def test_discovery_bypasses_cache_when_previous_source_failed(tmp_path: Path) -> None:
    db = DatabaseManager(str(tmp_path / "cache_bypass.db"))
    orch = AgentOrchestrator(db=db)
    papers = _make_papers()[:2]

    with (
        patch.object(
            orch.discovery_agent.s2_service,
            "search_papers",
            return_value=([], "Rate-limited (HTTP 429)"),
        ),
        patch.object(orch.discovery_agent.arxiv_service, "search_papers", return_value=([], "OK (0)")),
        patch.object(orch.discovery_agent.crossref_service, "search_papers", return_value=([papers[1]], "OK (1)")),
    ):
        first = orch.run_discovery("Machine Learning in Healthcare", use_cache=True)
    assert not first.from_cache

    with (
        patch.object(orch.discovery_agent.s2_service, "search_papers", return_value=([papers[0]], "OK (1)")),
        patch.object(orch.discovery_agent.arxiv_service, "search_papers", return_value=([], "OK (0)")),
        patch.object(orch.discovery_agent.crossref_service, "search_papers", return_value=([papers[1]], "OK (1)")),
    ):
        second = orch.run_discovery("Machine Learning in Healthcare", use_cache=True)
    assert not second.from_cache
    assert len(second.papers) == 2


def test_analysis_comparison_gap_recommendation_and_draft_flow(tmp_path: Path) -> None:
    db = DatabaseManager(str(tmp_path / "workflow.db"))
    orch = AgentOrchestrator(db=db)
    papers = _make_papers()
    db.upsert_papers(papers)

    # 1. Analysis (missing abstract fails cleanly without counting toward metrics)
    no_abs = Paper(id="no-abs", title="Empty Record", abstract="", source="Crossref")
    failed_analysis = orch.run_paper_analysis(no_abs)
    assert failed_analysis.status == "failed"
    assert db.get_dashboard_metrics().papers_analyzed == 0

    good_analysis = orch.run_paper_analysis(papers[0])
    assert good_analysis.status == "success"
    assert "PubMedQA" in good_analysis.dataset
    assert db.get_dashboard_metrics().papers_analyzed == 1

    # 2. Comparison enforces 2..5 papers
    invalid_cmp = orch.run_comparison([papers[0]])
    assert invalid_cmp.status == "failed"
    assert db.get_dashboard_metrics().comparisons_completed == 0

    valid_cmp = orch.run_comparison(papers[:2])
    assert valid_cmp.status == "success"
    assert len(valid_cmp.comparison_rows) == 7
    assert db.get_dashboard_metrics().comparisons_completed == 1

    # 3. Gap analysis operates ONLY on selected papers[:2], NOT unselected papers[2]
    gap_res = orch.run_gap_analysis(papers[:2])
    assert gap_res.status == "success"
    assert gap_res.paper_ids == [papers[0].id, papers[1].id]
    serialized_gaps = str(gap_res.__dict__)
    assert "Quantum Error Correction" not in serialized_gaps

    # 4. Recommendations linked to gaps
    rec_res = orch.run_recommendations(gap_res, papers[:2])
    assert rec_res.status == "success"
    assert len(rec_res.items) >= 1
    first_rec = rec_res.items[0]
    assert first_rec.research_question
    assert first_rec.supporting_gap

    # 5. Draft Studio complete generation + single section regeneration
    draft = orch.generate_complete_draft(
        title="Proposed Study on Grounded Clinical Retrieval",
        topic=first_rec.suggested_direction,
        papers=papers[:2],
        gap_context={"summary": first_rec.supporting_gap},
        recommendation_context=first_rec.__dict__,
    )
    for sec in DRAFT_SECTION_ORDER:
        assert sec in draft.sections
        assert draft.sections[sec].strip() != ""
    assert "10.1000/p1" in draft.sections["References"]
    assert "Quantum" not in draft.sections["References"]

    regen_text, _ = orch.generate_draft_section(
        section_name="Proposed Methodology",
        topic=first_rec.suggested_direction,
        papers=papers[:2],
        recommendation_context=first_rec.__dict__,
    )
    assert "Planned" in regen_text or "Phase" in regen_text

    saved_draft = orch.save_draft(draft)
    assert saved_draft.draft_id is not None
    assert db.get_dashboard_metrics().drafts_generated == 1
