"""Citation Explorer service unifying Semantic Scholar, Crossref, and local similarity."""

from __future__ import annotations

from typing import Any, Dict, List

from database.models import Paper
from services.crossref_service import CrossrefService
from services.semantic_scholar import SemanticScholarService
from utils.ranking import SemanticRanker


class CitationService:
    """Retrieves real citation metadata, citing works, references, and related papers."""

    def __init__(
        self,
        s2_service: SemanticScholarService | None = None,
        crossref_service: CrossrefService | None = None,
        ranker: SemanticRanker | None = None,
    ) -> None:
        self.s2_service = s2_service or SemanticScholarService()
        self.crossref_service = crossref_service or CrossrefService()
        self.ranker = ranker or SemanticRanker()

    def explore_paper_citations(
        self,
        paper: Paper,
        local_corpus: List[Paper] | None = None,
        limit: int = 10,
    ) -> Dict[str, Any]:
        """Gather available citation and reference information honestly across APIs."""
        s2_info = self.s2_service.get_citation_details(paper, limit=limit)
        crossref_info: Dict[str, Any] = {"available": False, "status": "Skipped"}

        if paper.doi:
            crossref_info = self.crossref_service.lookup_doi(paper.doi)

        citation_count = s2_info.get("citation_count")
        if citation_count is None:
            citation_count = crossref_info.get("citation_count")
        if citation_count is None:
            citation_count = paper.citation_count

        reference_count = s2_info.get("reference_count")
        if reference_count is None:
            reference_count = crossref_info.get("reference_count")
        if reference_count is None:
            reference_count = paper.reference_count

        citing_papers: List[Paper] = s2_info.get("citing_papers") or []
        references_papers: List[Paper] = s2_info.get("references") or []
        crossref_refs: List[Dict[str, Any]] = crossref_info.get("references") or []
        related_papers: List[Paper] = s2_info.get("related_papers") or []

        # Local semantic similarity fallback for related-paper discovery if S2 recommendations unavailable
        related_source = "Semantic Scholar Recommendations API"
        if not related_papers and local_corpus:
            candidates = [p for p in local_corpus if p.id != paper.id]
            if candidates:
                docs = [f"{p.title}. {p.abstract}" for p in candidates]
                sims = self.ranker.compute_query_similarities(
                    f"{paper.title}. {paper.abstract}", docs
                )
                scored = sorted(zip(sims, candidates), key=lambda x: x[0], reverse=True)
                related_papers = [p for sim, p in scored[:6] if sim > 0.05]
                related_source = "Local Corpus Similarity (Discovered/Library Papers)"

        notices: List[str] = []
        if citation_count is None:
            notices.append("Citation count is unavailable from the queried academic APIs for this record.")
        if not citing_papers:
            notices.append(
                "Individual citing papers were unavailable (either zero citations, rate-limited, or preprint-only record)."
            )
        if not references_papers and not crossref_refs:
            notices.append("Reference list entries were not exposed by the upstream APIs for this paper.")

        return {
            "paper": paper,
            "citation_count": citation_count,
            "reference_count": reference_count,
            "influential_citation_count": s2_info.get("influential_citation_count"),
            "citing_papers": citing_papers,
            "references_papers": references_papers,
            "crossref_references": crossref_refs,
            "related_papers": related_papers,
            "related_source": related_source,
            "s2_status": s2_info.get("status"),
            "crossref_status": crossref_info.get("status"),
            "notices": notices,
        }
