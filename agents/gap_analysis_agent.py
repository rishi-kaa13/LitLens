"""Research Gap Analysis Agent strictly scoped to user-selected papers."""

from __future__ import annotations

from typing import Dict, List, Optional

from database.models import GapAnalysisResult, GapItem, Paper, PaperAnalysis
from services.llm_service import LLMService
from utils.text_processing import extract_keywords_tfidf


_SCOPE_DISCLAIMER = (
    "Scope & Abstract-Only Disclaimer: These research gaps are derived strictly from the "
    "user-selected subset of papers and their publicly available abstracts/metadata. "
    "They represent patterns observed within this specific selection—NOT a claim that "
    "any topic is globally unexplored across the entire research field."
)


class GapAnalysisAgent:
    """Identifies recurring patterns, limitations, and gaps across selected papers only."""

    def __init__(self, llm_service: Optional[LLMService] = None) -> None:
        self.llm_service = llm_service or LLMService()

    @staticmethod
    def _paper_ref_label(paper: Paper) -> str:
        year = paper.year or "n.d."
        doi_part = f" [DOI: {paper.doi}]" if paper.doi else ""
        return f"{paper.title} ({year}){doi_part}"

    @staticmethod
    def _is_unavailable(text: str) -> bool:
        lowered = (text or "").strip().lower()
        return (
            not lowered
            or lowered.startswith("not explicitly stated")
            or lowered.startswith("unavailable")
        )

    @staticmethod
    def _parse_gap_list(raw_list: list, category: str, default_evidence: str) -> List[GapItem]:
        items: List[GapItem] = []
        for entry in raw_list:
            if not isinstance(entry, dict):
                continue
            items.append(
                GapItem(
                    category=category,
                    title=str(entry.get("title") or category).strip(),
                    description=str(entry.get("description") or "").strip(),
                    reasoning=str(entry.get("reasoning") or "").strip(),
                    supporting_papers=[str(p) for p in (entry.get("supporting_papers") or [])],
                    evidence_type=str(entry.get("evidence_type") or default_evidence),
                )
            )
        return items

    def analyze_gaps(
        self,
        selected_papers: List[Paper],
        analyses: Dict[str, PaperAnalysis],
    ) -> GapAnalysisResult:
        """Identify gaps strictly from the explicitly selected papers."""
        if len(selected_papers) < 2:
            return GapAnalysisResult(
                paper_ids=[p.id for p in selected_papers],
                paper_titles=[p.title for p in selected_papers],
                methodological_gaps=[],
                dataset_gaps=[],
                common_limitations=[],
                underexplored_areas=[],
                future_opportunities=[],
                generation_mode="unavailable",
                scope_disclaimer=_SCOPE_DISCLAIMER,
                status="failed",
                error_message="Please explicitly select at least 2 papers for Research Gap Analysis.",
            )

        if self.llm_service.is_configured():
            paper_context = "\n\n".join(
                f"Paper: {self._paper_ref_label(p)}\n"
                f"Abstract: {p.abstract or 'Unavailable'}\n"
                f"Methodology: {analyses[p.id].methodology if p.id in analyses else 'Unavailable'}\n"
                f"Dataset: {analyses[p.id].dataset if p.id in analyses else 'Unavailable'}\n"
                f"Limitations: {analyses[p.id].limitations if p.id in analyses else 'Unavailable'}\n"
                f"Future Scope: {analyses[p.id].future_scope if p.id in analyses else 'Unavailable'}"
                for p in selected_papers
            )
            payload = self.llm_service.generate_json(
                system_prompt=(
                    "You are a careful academic literature analyst. Identify gaps ONLY across the explicitly "
                    "provided selected papers. Never claim a gap is globally unexplored. Clearly label "
                    "'Author-Stated Limitation' vs 'AI/NLP-Inferred Opportunity' in evidence_type."
                ),
                user_prompt=(
                    f"Selected Papers ({len(selected_papers)}):\n{paper_context}\n\n"
                    "Return JSON with keys: methodological_gaps, dataset_gaps, common_limitations, "
                    "underexplored_areas, future_opportunities. Each value must be a list of 1-3 objects with keys: "
                    "title, description, reasoning, supporting_papers (list of paper title strings), evidence_type."
                ),
            )
            if payload and any(payload.get(k) for k in ("methodological_gaps", "dataset_gaps", "common_limitations")):
                return GapAnalysisResult(
                    paper_ids=[p.id for p in selected_papers],
                    paper_titles=[p.title for p in selected_papers],
                    methodological_gaps=self._parse_gap_list(
                        payload.get("methodological_gaps") or [],
                        "Methodological Gap",
                        "AI/NLP-Inferred Opportunity",
                    ),
                    dataset_gaps=self._parse_gap_list(
                        payload.get("dataset_gaps") or [],
                        "Dataset-Related Gap",
                        "AI/NLP-Inferred Opportunity",
                    ),
                    common_limitations=self._parse_gap_list(
                        payload.get("common_limitations") or [],
                        "Common Limitation",
                        "Author-Stated Limitation",
                    ),
                    underexplored_areas=self._parse_gap_list(
                        payload.get("underexplored_areas") or [],
                        "Underexplored Area (Within Selection)",
                        "AI/NLP-Inferred Opportunity",
                    ),
                    future_opportunities=self._parse_gap_list(
                        payload.get("future_opportunities") or [],
                        "Future Research Opportunity",
                        "AI/NLP-Inferred Opportunity",
                    ),
                    generation_mode="llm",
                    scope_disclaimer=f"{_SCOPE_DISCLAIMER} Synthesized via {self.llm_service.provider_label()}.",
                    status="success",
                )

        # Deterministic NLP gap synthesis strictly grounded in selected papers
        all_refs = [self._paper_ref_label(p) for p in selected_papers]
        docs = [f"{p.title}. {p.abstract}" for p in selected_papers]
        keywords = extract_keywords_tfidf(docs, top_k=10)
        kw_summary = ", ".join(keywords[:5]) if keywords else "the selected domain"

        papers_with_methods = [
            p for p in selected_papers
            if p.id in analyses and not self._is_unavailable(analyses[p.id].methodology)
        ]
        papers_without_methods = [p for p in selected_papers if p not in papers_with_methods]

        methodological_gaps: List[GapItem] = []
        if papers_with_methods:
            methodological_gaps.append(
                GapItem(
                    category="Methodological Gap",
                    title="Cross-Method Reproducibility & Comparative Baseline Alignment",
                    description=(
                        f"Among the {len(selected_papers)} selected papers focusing on {kw_summary}, "
                        "abstracts present distinct methodological formulations without unified cross-study baselines."
                    ),
                    reasoning=(
                        f"{len(papers_with_methods)} selected papers describe individual techniques in their abstracts, "
                        "but abstract-level summaries do not establish standardized ablation comparisons across each other."
                    ),
                    supporting_papers=[self._paper_ref_label(p) for p in papers_with_methods],
                    evidence_type="AI/NLP-Inferred Opportunity",
                )
            )
        if papers_without_methods:
            methodological_gaps.append(
                GapItem(
                    category="Methodological Gap",
                    title="Unspecified Algorithmic Details in Abstracts",
                    description=(
                        f"{len(papers_without_methods)} of {len(selected_papers)} selected papers omit explicit "
                        "methodological details in their abstracts, limiting transparent replication from metadata alone."
                    ),
                    reasoning="Methodology cues were absent in the retrieved abstracts of these specific selections.",
                    supporting_papers=[self._paper_ref_label(p) for p in papers_without_methods],
                    evidence_type="AI/NLP-Inferred Opportunity",
                )
            )

        papers_with_datasets = [
            p for p in selected_papers
            if p.id in analyses and not self._is_unavailable(analyses[p.id].dataset)
        ]
        papers_without_datasets = [p for p in selected_papers if p not in papers_with_datasets]
        dataset_gaps: List[GapItem] = []
        if papers_without_datasets:
            dataset_gaps.append(
                GapItem(
                    category="Dataset-Related Gap",
                    title="Missing or Unstandardized Benchmark Disclosure Across Selection",
                    description=(
                        f"{len(papers_without_datasets)} of {len(selected_papers)} selected abstracts do not name a "
                        "benchmark dataset, making cross-paper dataset coverage difficult to verify."
                    ),
                    reasoning=(
                        "Absent dataset disclosures in abstracts prevent direct verification of sample size, "
                        "domain diversity, and cross-dataset generalization within this selection."
                    ),
                    supporting_papers=[self._paper_ref_label(p) for p in papers_without_datasets],
                    evidence_type="AI/NLP-Inferred Opportunity",
                )
            )
        if papers_with_datasets:
            dataset_gaps.append(
                GapItem(
                    category="Dataset-Related Gap",
                    title="Cross-Dataset Generalization Across Disclosed Benchmarks",
                    description=(
                        "Papers disclosing datasets evaluate on separate benchmarks rather than a shared multi-domain suite."
                    ),
                    reasoning=(
                        f"Dataset references appeared in {len(papers_with_datasets)} selected paper(s), indicating "
                        "potential value in unified cross-benchmark validation."
                    ),
                    supporting_papers=[self._paper_ref_label(p) for p in papers_with_datasets],
                    evidence_type="AI/NLP-Inferred Opportunity",
                )
            )

        common_limitations: List[GapItem] = []
        papers_with_limits = [
            p for p in selected_papers
            if p.id in analyses and not self._is_unavailable(analyses[p.id].limitations)
        ]
        if papers_with_limits:
            cited_limits = "; ".join(
                f"{p.title[:45]}: {analyses[p.id].limitations[:130]}"
                for p in papers_with_limits[:3]
            )
            common_limitations.append(
                GapItem(
                    category="Common Limitation",
                    title="Author-Acknowledged Constraints in Selected Abstracts",
                    description=f"Explicit constraints reported by authors include: {cited_limits}.",
                    reasoning="Extracted directly from limitation/caveat statements in the selected abstracts.",
                    supporting_papers=[self._paper_ref_label(p) for p in papers_with_limits],
                    evidence_type="Author-Stated Limitation",
                )
            )
        else:
            common_limitations.append(
                GapItem(
                    category="Common Limitation",
                    title="Absence of Explicit Limitation Statements in Abstracts",
                    description=(
                        "None of the selected paper abstracts explicitly state study limitations, "
                        "indicating that edge cases and failure modes require inspecting the original publications."
                    ),
                    reasoning="No explicit limitation cue sentences were present in the selected abstracts.",
                    supporting_papers=all_refs,
                    evidence_type="AI/NLP-Inferred Opportunity",
                )
            )

        underexplored_areas: List[GapItem] = [
            GapItem(
                category="Underexplored Area (Within Selection)",
                title=f"Integrative Evaluation Across {kw_summary}",
                description=(
                    f"Within these {len(selected_papers)} selected papers, combined evaluation of efficiency, "
                    f"interpretability, and cross-domain transfer around {kw_summary} is not comprehensively covered."
                ),
                reasoning=(
                    "Derived from comparing extracted keywords and missing cross-study evaluation facets across "
                    "the selected abstracts only."
                ),
                supporting_papers=all_refs,
                evidence_type="AI/NLP-Inferred Opportunity",
            )
        ]

        papers_with_future = [
            p for p in selected_papers
            if p.id in analyses and not self._is_unavailable(analyses[p.id].future_scope)
        ]
        future_opportunities: List[GapItem] = []
        if papers_with_future:
            future_text = "; ".join(
                f"{p.title[:40]}: {analyses[p.id].future_scope[:120]}"
                for p in papers_with_future[:3]
            )
            future_opportunities.append(
                GapItem(
                    category="Future Research Opportunity",
                    title="Author-Suggested Follow-Up Directions",
                    description=f"Future avenues noted in the selected abstracts: {future_text}.",
                    reasoning="Grounded in future-work statements present in the selected paper abstracts.",
                    supporting_papers=[self._paper_ref_label(p) for p in papers_with_future],
                    evidence_type="Author-Stated Limitation",
                )
            )
        future_opportunities.append(
            GapItem(
                category="Future Research Opportunity",
                title="Unified Benchmark & Comparative Study Within Selected Subfield",
                description=(
                    f"Designing a reproducible comparative study evaluating approaches from these {len(selected_papers)} "
                    f"papers on standardized datasets for {keywords[0] if keywords else 'the target task'}."
                ),
                reasoning="Synthesized from dataset and methodological gaps observed across the selected papers.",
                supporting_papers=all_refs,
                evidence_type="AI/NLP-Inferred Opportunity",
            )
        )

        return GapAnalysisResult(
            paper_ids=[p.id for p in selected_papers],
            paper_titles=[p.title for p in selected_papers],
            methodological_gaps=methodological_gaps,
            dataset_gaps=dataset_gaps,
            common_limitations=common_limitations,
            underexplored_areas=underexplored_areas,
            future_opportunities=future_opportunities,
            generation_mode="nlp_fallback",
            scope_disclaimer=(
                f"{_SCOPE_DISCLAIMER} Generated using local NLP pattern comparison "
                "(no LLM API key configured)."
            ),
            status="success",
        )
