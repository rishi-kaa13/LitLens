"""Research Recommendation Agent grounded in identified research gaps."""

from __future__ import annotations

from typing import List, Optional

from database.models import (
    GapAnalysisResult,
    GapItem,
    Paper,
    RecommendationItem,
    RecommendationResult,
)
from services.llm_service import LLMService
from utils.text_processing import extract_keywords_tfidf


class RecommendationAgent:
    """Generates actionable research proposals directly linked to identified gaps."""

    def __init__(self, llm_service: Optional[LLMService] = None) -> None:
        self.llm_service = llm_service or LLMService()

    def generate_recommendations(
        self,
        gap_result: GapAnalysisResult,
        selected_papers: List[Paper],
    ) -> RecommendationResult:
        """Transform identified gaps from selected papers into concrete recommendations."""
        all_gaps: List[GapItem] = (
            gap_result.methodological_gaps
            + gap_result.dataset_gaps
            + gap_result.common_limitations
            + gap_result.underexplored_areas
            + gap_result.future_opportunities
        )
        if not all_gaps or not selected_papers:
            return RecommendationResult(
                paper_ids=[p.id for p in selected_papers],
                gap_analysis_id=gap_result.gap_analysis_id,
                items=[],
                generation_mode="unavailable",
                disclaimer="Recommendations require a completed Research Gap Analysis on selected papers.",
                status="failed",
            )

        if self.llm_service.is_configured():
            gap_summary = "\n".join(
                f"- [{g.category}] {g.title}: {g.description} (Papers: {', '.join(g.supporting_papers[:3])})"
                for g in all_gaps[:8]
            )
            payload = self.llm_service.generate_json(
                system_prompt=(
                    "You are an academic research advisor. Generate 3 to 4 concrete, actionable research "
                    "recommendations strictly derived from the provided research gaps and selected papers. "
                    "Do not invent unrelated topics or fabricate citations."
                ),
                user_prompt=(
                    f"Identified Gaps:\n{gap_summary}\n\n"
                    "Return JSON with key 'recommendations': a list of objects each with keys: "
                    "title, suggested_direction, research_question, relevance_explanation, "
                    "possible_methodology, expected_contribution, supporting_gap, supporting_papers (list of strings)."
                ),
            )
            raw_recs = (payload or {}).get("recommendations") if payload else None
            if isinstance(raw_recs, list) and raw_recs:
                items = [
                    RecommendationItem(
                        title=str(r.get("title") or "Research Direction").strip(),
                        suggested_direction=str(r.get("suggested_direction") or "").strip(),
                        research_question=str(r.get("research_question") or "").strip(),
                        relevance_explanation=str(r.get("relevance_explanation") or "").strip(),
                        possible_methodology=str(r.get("possible_methodology") or "").strip(),
                        expected_contribution=str(r.get("expected_contribution") or "").strip(),
                        supporting_gap=str(r.get("supporting_gap") or "").strip(),
                        supporting_papers=[str(p) for p in (r.get("supporting_papers") or [])],
                    )
                    for r in raw_recs
                    if isinstance(r, dict)
                ]
                if items:
                    return RecommendationResult(
                        paper_ids=[p.id for p in selected_papers],
                        gap_analysis_id=gap_result.gap_analysis_id,
                        items=items,
                        generation_mode="llm",
                        disclaimer=(
                            f"Recommendations synthesized via {self.llm_service.provider_label()} "
                            "strictly from identified gaps in the selected papers."
                        ),
                        status="success",
                    )

        # Deterministic NLP recommendation synthesis directly mapped to identified gaps
        keywords = extract_keywords_tfidf([f"{p.title}. {p.abstract}" for p in selected_papers], top_k=6)
        focus_term = keywords[0] if keywords else "the target domain"
        secondary_term = keywords[1] if len(keywords) > 1 else "baseline evaluation"

        items: List[RecommendationItem] = []
        selected_gaps = all_gaps[:4]
        for idx, gap in enumerate(selected_gaps, start=1):
            papers_ref = gap.supporting_papers or [p.title for p in selected_papers[:3]]

            if "Dataset" in gap.category:
                direction = f"Cross-Benchmark Generalization & Dataset Auditing for {focus_term}"
                rq = (
                    f"How consistently do leading {focus_term} techniques perform when evaluated across "
                    f"diverse, standardized benchmark splits addressing {secondary_term}?"
                )
                methodology = (
                    "Assemble a unified evaluation suite combining publicly documented datasets from the "
                    "selected studies, apply consistent train/validation/test splits, and measure performance "
                    "variance alongside error stratification."
                )
                contribution = (
                    "Provides empirical cross-dataset comparability and exposes domain-shift sensitivities "
                    "not verifiable from isolated abstract evaluations."
                )
            elif "Methodological" in gap.category:
                direction = f"Controlled Ablation & Reproducible Baseline Framework for {focus_term}"
                rq = (
                    f"Which architectural or algorithmic components drive measurable gains in {focus_term} "
                    f"when evaluated under identical experimental protocols?"
                )
                methodology = (
                    "Implement representative baselines from the selected papers within a shared experimental "
                    "harness, conducting controlled ablations over preprocessing, hyperparameters, and compute budgets."
                )
                contribution = (
                    "Establishes a transparent, reproducible baseline comparison resolving methodological "
                    "ambiguities identified across the selected abstracts."
                )
            elif "Common Limitation" in gap.category:
                direction = f"Mitigating Reported Constraints in {focus_term} Systems"
                rq = (
                    f"To what extent can lightweight adaptation or robustness regularization mitigate the "
                    f"limitations noted across the selected {focus_term} studies?"
                )
                methodology = (
                    "Formulate an experimental extension targeting the stated constraints (such as overhead, "
                    "domain sensitivity, or data scarcity), comparing against the unmodified baseline."
                )
                contribution = (
                    "Directly addresses author-acknowledged limitations with measurable robustness or "
                    "efficiency trade-off analysis."
                )
            else:
                direction = f"Integrative Investigation of {focus_term} and {secondary_term}"
                rq = (
                    f"How can insights from the selected {focus_term} studies be combined to address "
                    f"{gap.title.lower()}?"
                )
                methodology = (
                    "Conduct an iterative empirical study combining complementary strengths from the "
                    "selected literature and validating outcomes against clearly defined metrics."
                )
                contribution = (
                    "Bridges the underexplored intersection observed within the selected paper set."
                )

            items.append(
                RecommendationItem(
                    title=f"Direction {idx}: {direction}",
                    suggested_direction=direction,
                    research_question=rq,
                    relevance_explanation=(
                        f"Directly addresses '{gap.title}' ({gap.category}): {gap.description}"
                    ),
                    possible_methodology=methodology,
                    expected_contribution=contribution,
                    supporting_gap=f"[{gap.category}] {gap.title}",
                    supporting_papers=papers_ref,
                )
            )

        return RecommendationResult(
            paper_ids=[p.id for p in selected_papers],
            gap_analysis_id=gap_result.gap_analysis_id,
            items=items,
            generation_mode="nlp_fallback",
            disclaimer=(
                "Recommendations derived deterministically from the identified gaps and selected papers "
                "using local NLP synthesis (no LLM API key configured)."
            ),
            status="success",
        )
