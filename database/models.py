"""Data models and structured dataclasses for LitLens."""

from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Any, Dict, List, Optional


DRAFT_SECTION_ORDER: List[str] = [
    "Introduction",
    "Literature Review",
    "Research Problem",
    "Research Gap",
    "Research Objectives",
    "Proposed Methodology",
    "Expected Outcomes",
    "References",
]

READING_STATUSES: List[str] = ["Unread", "Reading", "Completed"]


@dataclass
class Paper:
    """Canonical representation of an academic research paper."""

    id: str
    title: str
    authors: List[str] = field(default_factory=list)
    year: Optional[int] = None
    abstract: str = ""
    venue: Optional[str] = None
    doi: Optional[str] = None
    arxiv_id: Optional[str] = None
    semantic_scholar_id: Optional[str] = None
    citation_count: Optional[int] = None
    reference_count: Optional[int] = None
    source: str = "Unknown"
    url: str = ""
    relevance_score: float = 0.0
    fields: List[str] = field(default_factory=list)
    normalized_title: str = ""

    def to_dict(self) -> Dict[str, Any]:
        """Serialize the paper record to a plain dictionary."""
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "Paper":
        """Construct a Paper instance from a dictionary."""
        return cls(
            id=str(data.get("id", "")),
            title=str(data.get("title", "Untitled Paper")),
            authors=list(data.get("authors") or []),
            year=data.get("year"),
            abstract=str(data.get("abstract") or ""),
            venue=data.get("venue"),
            doi=data.get("doi"),
            arxiv_id=data.get("arxiv_id"),
            semantic_scholar_id=data.get("semantic_scholar_id"),
            citation_count=data.get("citation_count"),
            reference_count=data.get("reference_count"),
            source=str(data.get("source") or "Unknown"),
            url=str(data.get("url") or ""),
            relevance_score=float(data.get("relevance_score") or 0.0),
            fields=list(data.get("fields") or []),
            normalized_title=str(data.get("normalized_title") or ""),
        )


@dataclass
class TopicOverview:
    """AI-assisted or NLP-synthesized overview of a research topic."""

    topic: str
    background: str
    main_research_areas: List[str]
    important_concepts: List[str]
    major_applications: List[str]
    general_challenges: List[str]
    generation_mode: str  # "llm" or "nlp_fallback"
    limitation_note: str


@dataclass
class DiscoveryResult:
    """Complete result bundle returned by the Research Discovery Agent."""

    query: str
    papers: List[Paper]
    topic_overview: TopicOverview
    keywords: List[str]
    related_topics: List[str]
    api_statuses: Dict[str, str]
    deduplicated_count: int
    raw_count: int
    from_cache: bool = False


@dataclass
class PaperAnalysis:
    """Structured analysis of a single academic paper."""

    paper_id: str
    paper_title: str
    research_problem: str
    research_objectives: str
    methodology: str
    dataset: str
    key_findings: str
    limitations: str
    future_scope: str
    author_reported: Dict[str, str]
    ai_interpretation: Dict[str, str]
    generation_mode: str
    disclaimer: str
    status: str = "success"
    error_message: Optional[str] = None
    analysis_id: Optional[int] = None
    created_at: Optional[str] = None


@dataclass
class ComparisonResult:
    """Structured side-by-side comparison of 2 to 5 papers."""

    paper_ids: List[str]
    paper_titles: List[str]
    comparison_rows: List[Dict[str, Any]]
    similarities: List[str]
    differences: List[str]
    common_limitations: List[str]
    contrasting_methodologies: List[str]
    unexplored_areas: List[str]
    generation_mode: str
    disclaimer: str
    status: str = "success"
    error_message: Optional[str] = None
    comparison_id: Optional[int] = None
    created_at: Optional[str] = None


@dataclass
class GapItem:
    """Single identified research gap backed by selected papers."""

    category: str
    title: str
    description: str
    reasoning: str
    supporting_papers: List[str]
    evidence_type: str  # "Author-Stated Limitation" or "AI/NLP-Inferred Opportunity"


@dataclass
class GapAnalysisResult:
    """Structured gap analysis strictly scoped to user-selected papers."""

    paper_ids: List[str]
    paper_titles: List[str]
    methodological_gaps: List[GapItem]
    dataset_gaps: List[GapItem]
    common_limitations: List[GapItem]
    underexplored_areas: List[GapItem]
    future_opportunities: List[GapItem]
    generation_mode: str
    scope_disclaimer: str
    status: str = "success"
    error_message: Optional[str] = None
    gap_analysis_id: Optional[int] = None
    created_at: Optional[str] = None


@dataclass
class RecommendationItem:
    """Actionable research recommendation linked to identified gaps."""

    title: str
    suggested_direction: str
    research_question: str
    relevance_explanation: str
    possible_methodology: str
    expected_contribution: str
    supporting_gap: str
    supporting_papers: List[str]


@dataclass
class RecommendationResult:
    """Collection of gap-grounded research recommendations."""

    paper_ids: List[str]
    gap_analysis_id: Optional[int]
    items: List[RecommendationItem]
    generation_mode: str
    disclaimer: str
    status: str = "success"
    recommendation_id: Optional[int] = None
    created_at: Optional[str] = None


@dataclass
class SavedPaperRecord:
    """Reading-list entry combining Paper metadata with user tracking fields."""

    paper: Paper
    reading_status: str = "Unread"
    topic_tag: str = "General"
    notes: str = ""
    saved_at: str = ""
    updated_at: str = ""
    has_analysis: bool = False


@dataclass
class ResearchDraft:
    """Structured, editable research proposal draft."""

    draft_key: str
    version: int
    title: str
    topic: str
    source_paper_ids: List[str]
    sections: Dict[str, str]
    generation_mode: str
    disclaimer: str
    gap_context: Optional[Dict[str, Any]] = None
    recommendation_context: Optional[Dict[str, Any]] = None
    draft_id: Optional[int] = None
    created_at: Optional[str] = None
    updated_at: Optional[str] = None


@dataclass
class DashboardMetrics:
    """Genuine database-backed dashboard statistics."""

    papers_discovered: int = 0
    papers_saved: int = 0
    papers_analyzed: int = 0
    comparisons_completed: int = 0
    drafts_generated: int = 0
