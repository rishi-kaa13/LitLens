"""Central Agent Orchestrator coordinating all five LitLens agents and persistence."""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional

from agents.analysis_agent import AnalysisAgent
from agents.comparison_agent import ComparisonAgent
from agents.discovery_agent import DiscoveryAgent
from agents.draft_generator import DraftGenerator
from agents.gap_analysis_agent import GapAnalysisAgent
from agents.recommendation_agent import RecommendationAgent
from database.db import DatabaseManager
from database.models import (
    ComparisonResult,
    DashboardMetrics,
    DiscoveryResult,
    GapAnalysisResult,
    Paper,
    PaperAnalysis,
    RecommendationResult,
    ResearchDraft,
    SavedPaperRecord,
    TopicOverview,
)
from services.citation_service import CitationService
from services.export_service import ExportService
from services.llm_service import LLMService
from utils.ranking import SemanticRanker


class AgentOrchestrator:
    """Unified coordinator managing workflow execution, caching, and SQLite state."""

    def __init__(self, db: Optional[DatabaseManager] = None) -> None:
        self.db = db or DatabaseManager()
        self.llm_service = LLMService()
        self.ranker = SemanticRanker()
        self.discovery_agent = DiscoveryAgent(ranker=self.ranker, llm_service=self.llm_service)
        self.analysis_agent = AnalysisAgent(llm_service=self.llm_service)
        self.comparison_agent = ComparisonAgent(ranker=self.ranker, llm_service=self.llm_service)
        self.gap_agent = GapAnalysisAgent(llm_service=self.llm_service)
        self.recommendation_agent = RecommendationAgent(llm_service=self.llm_service)
        self.draft_generator = DraftGenerator(llm_service=self.llm_service)
        self.citation_service = CitationService(
            s2_service=self.discovery_agent.s2_service,
            crossref_service=self.discovery_agent.crossref_service,
            ranker=self.ranker,
        )
        self.export_service = ExportService()

    # ------------------------------------------------------------------
    # Dashboard & System Status
    # ------------------------------------------------------------------

    def get_dashboard_metrics(self) -> DashboardMetrics:
        """Return genuine SQLite-computed metrics."""
        return self.db.get_dashboard_metrics()

    def get_recent_activity(self, limit: int = 12) -> List[Dict[str, Any]]:
        """Return recent successful operations from SQLite."""
        return self.db.get_recent_activity(limit=limit)

    def get_ai_mode_label(self) -> str:
        """Return whether an optional LLM or local NLP fallback is active."""
        return self.llm_service.provider_label()

    # ------------------------------------------------------------------
    # 1. Discovery Workflow
    # ------------------------------------------------------------------

    def run_discovery(
        self,
        query: str,
        limit_per_source: int = 10,
        sources: Optional[List[str]] = None,
        use_cache: bool = True,
        progress_cb: Optional[Callable[[str, float], None]] = None,
    ) -> DiscoveryResult:
        """Execute Research Discovery Agent with optional query caching."""
        cleaned = (query or "").strip()
        norm_query = " ".join(cleaned.lower().split())

        active_sources = sources or ["Semantic Scholar", "arXiv", "Crossref"]
        if use_cache and norm_query:
            cached = self.db.get_cached_discovery_query(norm_query)
            if cached:
                cached_statuses = cached.get("api_statuses") or {}
                same_sources = set(cached_statuses.keys()) == set(active_sources)
                all_ok = bool(cached_statuses) and all(
                    str(st_msg).startswith("OK") for st_msg in cached_statuses.values()
                )
                cached_papers = self.db.get_papers_by_ids(cached["paper_ids"]) if (same_sources and all_ok) else []
                if cached_papers:
                    ranked_cached = self.ranker.rank_papers(cleaned, cached_papers)
                    if progress_cb:
                        progress_cb("Loaded recent cached discovery results.", 1.0)
                    overview_data = cached["topic_overview"]
                    return DiscoveryResult(
                        query=cached["query"],
                        papers=ranked_cached,
                        topic_overview=TopicOverview(**overview_data),
                        keywords=cached["keywords"],
                        related_topics=cached["related_topics"],
                        api_statuses=cached_statuses,
                        deduplicated_count=cached["deduplicated_count"],
                        raw_count=cached["raw_count"],
                        from_cache=True,
                    )

        try:
            result = self.discovery_agent.discover(
                query=cleaned,
                limit_per_source=limit_per_source,
                sources=sources,
                progress_cb=progress_cb,
            )
            if result.papers:
                persisted = self.db.upsert_papers(result.papers, query=cleaned)
                result.papers = persisted
                self.db.save_discovery_query(
                    query=cleaned,
                    normalized_query=norm_query,
                    paper_ids=[p.id for p in persisted],
                    topic_overview=result.topic_overview.__dict__,
                    keywords=result.keywords,
                    related_topics=result.related_topics,
                    api_statuses=result.api_statuses,
                    raw_count=result.raw_count,
                    deduplicated_count=result.deduplicated_count,
                    generation_mode=result.topic_overview.generation_mode,
                )
                self.db.log_activity(
                    action_type="discovery",
                    status="success",
                    description=f"Discovered {len(persisted)} unique papers for '{cleaned}'.",
                    metadata={"query": cleaned, "count": len(persisted)},
                )
            else:
                self.db.log_activity(
                    action_type="discovery",
                    status="failed",
                    description=f"Discovery returned 0 papers for '{cleaned}'.",
                    metadata={"query": cleaned},
                )
            return result
        except Exception as exc:
            self.db.log_activity(
                action_type="discovery",
                status="failed",
                description=f"Discovery failed for '{cleaned}': {exc}",
            )
            raise

    # ------------------------------------------------------------------
    # 2. Paper Analysis Workflow
    # ------------------------------------------------------------------

    def run_paper_analysis(
        self,
        paper: Paper,
        save_result: bool = True,
        force_refresh: bool = False,
    ) -> PaperAnalysis:
        """Analyze a single paper, reusing saved analysis unless force_refresh is True."""
        self.db.upsert_papers([paper])
        if not force_refresh:
            existing = self.db.get_paper_analysis(paper.id)
            if existing:
                return existing

        analysis = self.analysis_agent.analyze_paper(paper)
        if save_result:
            analysis.analysis_id = self.db.save_paper_analysis(analysis)

        if analysis.status == "success":
            self.db.log_activity(
                action_type="analysis",
                status="success",
                description=f"Analyzed paper: {paper.title[:70]}",
                metadata={"paper_id": paper.id},
            )
        else:
            self.db.log_activity(
                action_type="analysis",
                status="failed",
                description=f"Analysis unavailable for: {paper.title[:70]}",
                metadata={"paper_id": paper.id, "error": analysis.error_message},
            )
        return analysis

    # ------------------------------------------------------------------
    # 3. Comparative Analysis Workflow
    # ------------------------------------------------------------------

    def run_comparison(
        self,
        papers: List[Paper],
        progress_cb: Optional[Callable[[str, float], None]] = None,
    ) -> ComparisonResult:
        """Ensure analyses exist for 2-5 selected papers and run ComparisonAgent."""
        if len(papers) < 2 or len(papers) > 5:
            res = self.comparison_agent.compare(papers, {})
            self.db.log_activity(
                action_type="comparison",
                status="failed",
                description="Comparison rejected: requires 2 to 5 selected papers.",
            )
            return res

        self.db.upsert_papers(papers)
        analyses: Dict[str, PaperAnalysis] = {}
        total = len(papers)
        for idx, paper in enumerate(papers, start=1):
            if progress_cb:
                progress_cb(f"Preparing structured analysis ({idx}/{total}): {paper.title[:45]}...", idx / (total + 1))
            existing = self.db.get_paper_analysis(paper.id)
            if existing:
                analyses[paper.id] = existing
            else:
                generated = self.analysis_agent.analyze_paper(paper)
                if generated.status == "success":
                    generated.analysis_id = self.db.save_paper_analysis(generated)
                analyses[paper.id] = generated

        if progress_cb:
            progress_cb("Synthesizing comparative table and insights...", 0.9)

        comparison = self.comparison_agent.compare(papers, analyses)
        comparison.comparison_id = self.db.save_comparison(comparison)

        if comparison.status == "success":
            self.db.log_activity(
                action_type="comparison",
                status="success",
                description=f"Compared {len(papers)} papers.",
                metadata={"paper_ids": [p.id for p in papers]},
            )
        else:
            self.db.log_activity(
                action_type="comparison",
                status="failed",
                description=f"Comparison failed: {comparison.error_message}",
            )

        if progress_cb:
            progress_cb("Comparison complete.", 1.0)
        return comparison

    # ------------------------------------------------------------------
    # 4 & 5. Gap Analysis + Recommendation Workflow
    # ------------------------------------------------------------------

    def run_gap_analysis(
        self,
        selected_papers: List[Paper],
        progress_cb: Optional[Callable[[str, float], None]] = None,
    ) -> GapAnalysisResult:
        """Run gap analysis strictly on user-selected papers."""
        if len(selected_papers) < 2:
            res = self.gap_agent.analyze_gaps(selected_papers, {})
            self.db.log_activity(
                action_type="gap_analysis",
                status="failed",
                description="Gap analysis skipped: fewer than 2 papers selected.",
            )
            return res

        self.db.upsert_papers(selected_papers)
        analyses: Dict[str, PaperAnalysis] = {}
        for idx, paper in enumerate(selected_papers, start=1):
            if progress_cb:
                progress_cb(
                    f"Extracting paper evidence ({idx}/{len(selected_papers)})...",
                    idx / (len(selected_papers) + 1),
                )
            existing = self.db.get_paper_analysis(paper.id)
            if existing:
                analyses[paper.id] = existing
            else:
                generated = self.analysis_agent.analyze_paper(paper)
                if generated.status == "success":
                    generated.analysis_id = self.db.save_paper_analysis(generated)
                analyses[paper.id] = generated

        if progress_cb:
            progress_cb("Identifying gaps across selected papers...", 0.85)

        gap_result = self.gap_agent.analyze_gaps(selected_papers, analyses)
        gap_result.gap_analysis_id = self.db.save_gap_analysis(gap_result)

        if gap_result.status == "success":
            self.db.log_activity(
                action_type="gap_analysis",
                status="success",
                description=f"Identified research gaps across {len(selected_papers)} selected papers.",
                metadata={"paper_ids": [p.id for p in selected_papers]},
            )
        if progress_cb:
            progress_cb("Gap analysis complete.", 1.0)
        return gap_result

    def run_recommendations(
        self,
        gap_result: GapAnalysisResult,
        selected_papers: List[Paper],
    ) -> RecommendationResult:
        """Generate actionable recommendations linked directly to identified gaps."""
        rec_result = self.recommendation_agent.generate_recommendations(gap_result, selected_papers)
        if rec_result.status == "success":
            rec_result.recommendation_id = self.db.save_recommendations(rec_result)
            self.db.log_activity(
                action_type="recommendation",
                status="success",
                description=f"Generated {len(rec_result.items)} research recommendations.",
                metadata={"gap_analysis_id": gap_result.gap_analysis_id},
            )
        else:
            self.db.log_activity(
                action_type="recommendation",
                status="failed",
                description="Recommendation generation failed due to missing gap context.",
            )
        return rec_result

    # ------------------------------------------------------------------
    # Reading List / Library
    # ------------------------------------------------------------------

    def save_paper_to_library(
        self,
        paper: Paper,
        topic_tag: str = "General",
        reading_status: str = "Unread",
        notes: str = "",
    ) -> bool:
        """Save a paper to My Library without duplicates."""
        inserted = self.db.save_paper_to_library(
            paper=paper,
            topic_tag=topic_tag,
            reading_status=reading_status,
            notes=notes,
        )
        if inserted:
            self.db.log_activity(
                action_type="save_paper",
                status="success",
                description=f"Saved to library: {paper.title[:70]}",
                metadata={"paper_id": paper.id, "topic_tag": topic_tag},
            )
        return inserted

    def get_library_papers(
        self, status_filter: Optional[str] = None, topic_filter: Optional[str] = None
    ) -> List[SavedPaperRecord]:
        """Retrieve reading list entries from SQLite."""
        return self.db.get_saved_papers(status_filter=status_filter, topic_filter=topic_filter)

    # ------------------------------------------------------------------
    # Citation Explorer
    # ------------------------------------------------------------------

    def explore_citations(self, paper: Paper, limit: int = 10) -> Dict[str, Any]:
        """Retrieve live citation/reference/related data for Citation Explorer."""
        local_corpus = self.db.get_all_papers(limit=100)
        info = self.citation_service.explore_paper_citations(
            paper=paper, local_corpus=local_corpus, limit=limit
        )
        self.db.log_activity(
            action_type="citation_lookup",
            status="success",
            description=f"Explored citations for: {paper.title[:70]}",
            metadata={"paper_id": paper.id},
        )
        return info

    # ------------------------------------------------------------------
    # Draft Studio
    # ------------------------------------------------------------------

    def generate_complete_draft(
        self,
        title: str,
        topic: str,
        papers: List[Paper],
        gap_context: Optional[Dict[str, Any]] = None,
        recommendation_context: Optional[Dict[str, Any]] = None,
        draft_key: Optional[str] = None,
    ) -> ResearchDraft:
        """Generate a complete 8-section editable research draft."""
        analyses = {
            p.id: self.db.get_paper_analysis(p.id) or self.analysis_agent.analyze_paper(p)
            for p in papers
        }
        return self.draft_generator.generate_complete_draft(
            title=title,
            topic=topic,
            papers=papers,
            analyses=analyses,
            gap_context=gap_context,
            recommendation_context=recommendation_context,
            draft_key=draft_key,
        )

    def generate_draft_section(
        self,
        section_name: str,
        topic: str,
        papers: List[Paper],
        gap_context: Optional[Dict[str, Any]] = None,
        recommendation_context: Optional[Dict[str, Any]] = None,
        existing_sections: Optional[Dict[str, str]] = None,
    ) -> tuple[str, str]:
        """Generate or regenerate a single draft section independently."""
        analyses = {
            p.id: self.db.get_paper_analysis(p.id) or self.analysis_agent.analyze_paper(p)
            for p in papers
        }
        return self.draft_generator.generate_section(
            section_name=section_name,
            topic=topic,
            papers=papers,
            analyses=analyses,
            gap_context=gap_context,
            recommendation_context=recommendation_context,
            existing_sections=existing_sections,
        )

    def save_draft(self, draft: ResearchDraft, create_new_version: bool = True) -> ResearchDraft:
        """Persist a draft or new draft version to SQLite."""
        if draft.source_paper_ids:
            # Ensure referenced papers exist in DB
            pass
        saved = self.db.save_draft(draft, create_new_version=create_new_version)
        self.db.log_activity(
            action_type="draft_saved",
            status="success",
            description=f"Saved draft '{saved.title[:55]}' (v{saved.version}).",
            metadata={"draft_key": saved.draft_key, "version": saved.version},
        )
        return saved
