"""Database package for LitLens."""

from database.db import DatabaseManager
from database.models import (
    ComparisonResult,
    DashboardMetrics,
    DiscoveryResult,
    DRAFT_SECTION_ORDER,
    GapAnalysisResult,
    GapItem,
    Paper,
    PaperAnalysis,
    READING_STATUSES,
    RecommendationItem,
    RecommendationResult,
    ResearchDraft,
    SavedPaperRecord,
    TopicOverview,
)

__all__ = [
    "DatabaseManager",
    "ComparisonResult",
    "DashboardMetrics",
    "DiscoveryResult",
    "DRAFT_SECTION_ORDER",
    "GapAnalysisResult",
    "GapItem",
    "Paper",
    "PaperAnalysis",
    "READING_STATUSES",
    "RecommendationItem",
    "RecommendationResult",
    "ResearchDraft",
    "SavedPaperRecord",
    "TopicOverview",
]
