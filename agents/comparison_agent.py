"""Comparative Analysis Agent for side-by-side multi-paper synthesis."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from database.models import ComparisonResult, Paper, PaperAnalysis
from services.llm_service import LLMService
from utils.ranking import SemanticRanker
from utils.text_processing import extract_keywords_tfidf


_COMPARISON_DIMENSIONS = [
    ("Research Problem", "research_problem"),
    ("Research Objectives", "research_objectives"),
    ("Methodology", "methodology"),
    ("Dataset", "dataset"),
    ("Key Findings", "key_findings"),
    ("Limitations", "limitations"),
    ("Future Scope", "future_scope"),
]


class ComparisonAgent:
    """Compares 2 to 5 user-selected papers across structured research dimensions."""

    def __init__(
        self,
        ranker: Optional[SemanticRanker] = None,
        llm_service: Optional[LLMService] = None,
    ) -> None:
        self.ranker = ranker or SemanticRanker()
        self.llm_service = llm_service or LLMService()

    @staticmethod
    def _is_unavailable(text: str) -> bool:
        lowered = (text or "").strip().lower()
        return (
            not lowered
            or lowered.startswith("not explicitly stated")
            or lowered.startswith("unavailable")
        )

    def compare(
        self,
        papers: List[Paper],
        analyses: Dict[str, PaperAnalysis],
    ) -> ComparisonResult:
        """Compare 2 to 5 papers using their genuine metadata and structured analyses."""
        if len(papers) < 2 or len(papers) > 5:
            return ComparisonResult(
                paper_ids=[p.id for p in papers],
                paper_titles=[p.title for p in papers],
                comparison_rows=[],
                similarities=[],
                differences=[],
                common_limitations=[],
                contrasting_methodologies=[],
                unexplored_areas=[],
                generation_mode="unavailable",
                disclaimer="Comparison requires between 2 and 5 selected papers.",
                status="failed",
                error_message="Please select between 2 and 5 papers to run comparative analysis.",
            )

        comparison_rows: List[Dict[str, Any]] = []
        for label, attr in _COMPARISON_DIMENSIONS:
            row: Dict[str, Any] = {"Dimension": label}
            for paper in papers:
                analysis = analyses.get(paper.id)
                value = getattr(analysis, attr, "") if analysis else ""
                if self._is_unavailable(value):
                    row[paper.title] = "Unavailable in abstract/metadata"
                else:
                    row[paper.title] = value
            comparison_rows.append(row)

        # Compute quantitative similarity matrix across abstracts
        docs = [f"{p.title}. {p.abstract}" for p in papers]
        sim_matrix = self.ranker.compute_pairwise_matrix(docs)
        shared_keywords = extract_keywords_tfidf(docs, top_k=8)

        if self.llm_service.is_configured():
            summaries = "\n\n".join(
                f"Paper {i + 1}: {p.title} ({p.year or 'n.d.'})\n"
                f"Problem: {analyses[p.id].research_problem if p.id in analyses else 'Unavailable'}\n"
                f"Methodology: {analyses[p.id].methodology if p.id in analyses else 'Unavailable'}\n"
                f"Dataset: {analyses[p.id].dataset if p.id in analyses else 'Unavailable'}\n"
                f"Findings: {analyses[p.id].key_findings if p.id in analyses else 'Unavailable'}\n"
                f"Limitations: {analyses[p.id].limitations if p.id in analyses else 'Unavailable'}"
                for i, p in enumerate(papers)
            )
            payload = self.llm_service.generate_json(
                system_prompt=(
                    "You are an academic comparative reviewer. Compare ONLY the supplied papers and their "
                    "abstract-derived fields. Mark missing evidence honestly; never fabricate details."
                ),
                user_prompt=(
                    f"{summaries}\n\nReturn JSON with keys: similarities, differences, common_limitations, "
                    "contrasting_methodologies, unexplored_areas (each a list of 2-4 concise strings)."
                ),
            )
            if payload and payload.get("similarities"):
                return ComparisonResult(
                    paper_ids=[p.id for p in papers],
                    paper_titles=[p.title for p in papers],
                    comparison_rows=comparison_rows,
                    similarities=[str(x) for x in (payload.get("similarities") or [])],
                    differences=[str(x) for x in (payload.get("differences") or [])],
                    common_limitations=[str(x) for x in (payload.get("common_limitations") or [])],
                    contrasting_methodologies=[str(x) for x in (payload.get("contrasting_methodologies") or [])],
                    unexplored_areas=[str(x) for x in (payload.get("unexplored_areas") or [])],
                    generation_mode="llm",
                    disclaimer=(
                        f"Comparative synthesis generated via {self.llm_service.provider_label()} "
                        "strictly from selected paper abstracts and metadata."
                    ),
                    status="success",
                )

        # Deterministic NLP comparison synthesis
        similarities: List[str] = []
        if shared_keywords:
            similarities.append(
                f"Shared topical vocabulary across selected abstracts: {', '.join(shared_keywords[:6])}."
            )
        pair_scores: List[str] = []
        for i in range(len(papers)):
            for j in range(i + 1, len(papers)):
                score = float(sim_matrix[i, j]) if sim_matrix.size else 0.0
                pair_scores.append(
                    f"'{papers[i].title[:42]}...' vs '{papers[j].title[:42]}...': cosine similarity {score:.2f}"
                )
        if pair_scores:
            similarities.append("Pairwise abstract similarity: " + "; ".join(pair_scores[:3]) + ".")

        shared_fields = set.intersection(*(set(p.fields or []) for p in papers)) if all(p.fields for p in papers) else set()
        if shared_fields:
            similarities.append(f"Common academic subject tags: {', '.join(sorted(shared_fields))}.")

        years = [p.year for p in papers if p.year]
        differences: List[str] = []
        if len(set(years)) > 1:
            differences.append(
                f"Publication timeline spans from {min(years)} to {max(years)}, reflecting evolving terminology and baselines."
            )
        venues = [p.venue for p in papers if p.venue]
        if len(set(venues)) > 1:
            differences.append(f"Published across distinct venues/repositories: {', '.join(sorted(set(venues))[:4])}.")

        datasets_present = [
            f"{p.title[:35]}...: {analyses[p.id].dataset}"
            for p in papers
            if p.id in analyses and not self._is_unavailable(analyses[p.id].dataset)
        ]
        if datasets_present:
            differences.append("Dataset focus varies across studies where disclosed in abstracts.")
        else:
            differences.append("Most selected abstracts omit explicit named datasets, limiting direct benchmark comparison.")

        common_limitations: List[str] = []
        limitation_papers = [
            p.title for p in papers
            if p.id in analyses and not self._is_unavailable(analyses[p.id].limitations)
        ]
        if limitation_papers:
            common_limitations.append(
                f"Explicit abstract-level limitations were reported in {len(limitation_papers)} of {len(papers)} papers."
            )
        missing_dataset_count = sum(
            1 for p in papers
            if p.id not in analyses or self._is_unavailable(analyses[p.id].dataset)
        )
        if missing_dataset_count > 0:
            common_limitations.append(
                f"{missing_dataset_count} of {len(papers)} papers do not specify dataset details in their abstracts."
            )

        contrasting_methodologies: List[str] = []
        for p in papers:
            meth = analyses[p.id].methodology if p.id in analyses else ""
            if not self._is_unavailable(meth):
                contrasting_methodologies.append(f"{p.title[:50]}: {meth[:180]}")
        if not contrasting_methodologies:
            contrasting_methodologies.append(
                "Methodology specifics could not be extracted from the available abstracts."
            )

        unexplored_areas: List[str] = []
        missing_future = sum(
            1 for p in papers
            if p.id not in analyses or self._is_unavailable(analyses[p.id].future_scope)
        )
        if missing_future > 0:
            unexplored_areas.append(
                f"{missing_future} selected papers do not state future research directions in their abstracts, "
                "leaving cross-paper validation and generalizability open to investigation."
            )
        if len(datasets_present) < len(papers):
            unexplored_areas.append(
                "Standardized cross-benchmark evaluation across the compared approaches is not evident from these abstracts."
            )

        return ComparisonResult(
            paper_ids=[p.id for p in papers],
            paper_titles=[p.title for p in papers],
            comparison_rows=comparison_rows,
            similarities=similarities,
            differences=differences,
            common_limitations=common_limitations,
            contrasting_methodologies=contrasting_methodologies,
            unexplored_areas=unexplored_areas,
            generation_mode="nlp_fallback",
            disclaimer=(
                "Comparison generated using local TF-IDF cosine similarity and structured abstract "
                "extraction (no LLM API key configured). Unavailable fields indicate omission in the source abstract."
            ),
            status="success",
        )
