"""SQLite persistence layer for LitLens."""

from __future__ import annotations

import json
import os
import sqlite3
from contextlib import contextmanager
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional

from database.models import (
    ComparisonResult,
    DashboardMetrics,
    GapAnalysisResult,
    GapItem,
    Paper,
    PaperAnalysis,
    RecommendationItem,
    RecommendationResult,
    ResearchDraft,
    SavedPaperRecord,
)


def _utc_now() -> str:
    """Return an ISO-8601 UTC timestamp string."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


class DatabaseManager:
    """Manages SQLite schema initialization and CRUD operations for LitLens."""

    def __init__(self, db_path: Optional[str] = None) -> None:
        resolved = db_path or os.getenv("LITLENS_DB_PATH", "data/litlens.db")
        self.db_path = resolved
        if self.db_path != ":memory:":
            Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        self.init_db()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        """Yield a SQLite connection with row factory and foreign keys enabled."""
        conn = sqlite3.connect(self.db_path, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def init_db(self) -> None:
        """Create all required tables and indexes if they do not already exist."""
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS papers (
                    id TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    normalized_title TEXT NOT NULL,
                    authors_json TEXT NOT NULL,
                    year INTEGER,
                    abstract TEXT,
                    venue TEXT,
                    doi TEXT UNIQUE,
                    arxiv_id TEXT,
                    semantic_scholar_id TEXT,
                    citation_count INTEGER,
                    reference_count INTEGER,
                    source TEXT NOT NULL,
                    url TEXT,
                    relevance_score REAL DEFAULT 0.0,
                    fields_json TEXT DEFAULT '[]',
                    last_query TEXT,
                    discovered_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_papers_norm_title
                    ON papers(normalized_title);
                CREATE INDEX IF NOT EXISTS idx_papers_year
                    ON papers(year);

                CREATE TABLE IF NOT EXISTS saved_papers (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    paper_id TEXT NOT NULL UNIQUE REFERENCES papers(id) ON DELETE CASCADE,
                    reading_status TEXT NOT NULL DEFAULT 'Unread',
                    topic_tag TEXT NOT NULL DEFAULT 'General',
                    notes TEXT DEFAULT '',
                    saved_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS paper_analyses (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    paper_id TEXT NOT NULL UNIQUE REFERENCES papers(id) ON DELETE CASCADE,
                    status TEXT NOT NULL,
                    generation_mode TEXT NOT NULL,
                    research_problem TEXT,
                    research_objectives TEXT,
                    methodology TEXT,
                    dataset TEXT,
                    key_findings TEXT,
                    limitations TEXT,
                    future_scope TEXT,
                    author_reported_json TEXT NOT NULL,
                    ai_interpretation_json TEXT NOT NULL,
                    disclaimer TEXT NOT NULL,
                    error_message TEXT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS comparisons (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    paper_ids_json TEXT NOT NULL,
                    paper_titles_json TEXT NOT NULL,
                    status TEXT NOT NULL,
                    generation_mode TEXT NOT NULL,
                    comparison_rows_json TEXT NOT NULL,
                    similarities_json TEXT NOT NULL,
                    differences_json TEXT NOT NULL,
                    common_limitations_json TEXT NOT NULL,
                    contrasting_methodologies_json TEXT NOT NULL,
                    unexplored_areas_json TEXT NOT NULL,
                    disclaimer TEXT NOT NULL,
                    error_message TEXT,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS gap_analyses (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    paper_ids_json TEXT NOT NULL,
                    paper_titles_json TEXT NOT NULL,
                    status TEXT NOT NULL,
                    generation_mode TEXT NOT NULL,
                    methodological_gaps_json TEXT NOT NULL,
                    dataset_gaps_json TEXT NOT NULL,
                    common_limitations_json TEXT NOT NULL,
                    underexplored_areas_json TEXT NOT NULL,
                    future_opportunities_json TEXT NOT NULL,
                    scope_disclaimer TEXT NOT NULL,
                    error_message TEXT,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS recommendations (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    gap_analysis_id INTEGER REFERENCES gap_analyses(id) ON DELETE SET NULL,
                    paper_ids_json TEXT NOT NULL,
                    status TEXT NOT NULL,
                    generation_mode TEXT NOT NULL,
                    items_json TEXT NOT NULL,
                    disclaimer TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS research_drafts (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    draft_key TEXT NOT NULL,
                    version INTEGER NOT NULL DEFAULT 1,
                    title TEXT NOT NULL,
                    topic TEXT DEFAULT '',
                    source_paper_ids_json TEXT NOT NULL,
                    gap_context_json TEXT,
                    recommendation_context_json TEXT,
                    sections_json TEXT NOT NULL,
                    generation_mode TEXT NOT NULL,
                    disclaimer TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_drafts_key
                    ON research_drafts(draft_key, version);

                CREATE TABLE IF NOT EXISTS discovery_queries (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    query TEXT NOT NULL,
                    normalized_query TEXT NOT NULL,
                    paper_ids_json TEXT NOT NULL,
                    topic_overview_json TEXT NOT NULL,
                    keywords_json TEXT NOT NULL,
                    related_topics_json TEXT NOT NULL,
                    api_statuses_json TEXT NOT NULL,
                    raw_count INTEGER NOT NULL DEFAULT 0,
                    deduplicated_count INTEGER NOT NULL DEFAULT 0,
                    generation_mode TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS research_activity (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    action_type TEXT NOT NULL,
                    status TEXT NOT NULL,
                    description TEXT NOT NULL,
                    metadata_json TEXT DEFAULT '{}',
                    created_at TEXT NOT NULL
                );
                """
            )

    # ------------------------------------------------------------------
    # Papers CRUD & Deduplication
    # ------------------------------------------------------------------

    @staticmethod
    def _row_to_paper(row: sqlite3.Row) -> Paper:
        return Paper(
            id=row["id"],
            title=row["title"],
            normalized_title=row["normalized_title"] or "",
            authors=json.loads(row["authors_json"] or "[]"),
            year=row["year"],
            abstract=row["abstract"] or "",
            venue=row["venue"],
            doi=row["doi"],
            arxiv_id=row["arxiv_id"],
            semantic_scholar_id=row["semantic_scholar_id"],
            citation_count=row["citation_count"],
            reference_count=row["reference_count"],
            source=row["source"] or "Unknown",
            url=row["url"] or "",
            relevance_score=float(row["relevance_score"] or 0.0),
            fields=json.loads(row["fields_json"] or "[]"),
        )

    def upsert_papers(self, papers: List[Paper], query: str = "") -> List[Paper]:
        """Insert or update unique papers in SQLite and return the persisted list."""
        now = _utc_now()
        persisted: List[Paper] = []

        with self._connect() as conn:
            for paper in papers:
                existing_row = None
                if paper.doi:
                    existing_row = conn.execute(
                        "SELECT * FROM papers WHERE LOWER(doi) = LOWER(?)",
                        (paper.doi,),
                    ).fetchone()
                if existing_row is None and paper.id:
                    existing_row = conn.execute(
                        "SELECT * FROM papers WHERE id = ?",
                        (paper.id,),
                    ).fetchone()
                if existing_row is None and paper.normalized_title:
                    existing_row = conn.execute(
                        "SELECT * FROM papers WHERE normalized_title = ?",
                        (paper.normalized_title,),
                    ).fetchone()

                if existing_row is not None:
                    # Merge richer metadata without overwriting existing non-empty values with empty ones
                    canonical_id = existing_row["id"]
                    merged_authors = (
                        paper.authors
                        if len(paper.authors) >= len(json.loads(existing_row["authors_json"] or "[]"))
                        else json.loads(existing_row["authors_json"] or "[]")
                    )
                    merged_abstract = (
                        paper.abstract
                        if len(paper.abstract or "") >= len(existing_row["abstract"] or "")
                        else existing_row["abstract"]
                    )
                    existing_sources = {
                        s.strip() for s in (existing_row["source"] or "").split(",") if s.strip()
                    }
                    new_sources = {s.strip() for s in (paper.source or "").split(",") if s.strip()}
                    merged_source = ", ".join(sorted(existing_sources | new_sources)) or "Unknown"

                    merged_fields = sorted(
                        set(json.loads(existing_row["fields_json"] or "[]")) | set(paper.fields or [])
                    )

                    citation_count = paper.citation_count
                    if citation_count is None:
                        citation_count = existing_row["citation_count"]
                    elif existing_row["citation_count"] is not None:
                        citation_count = max(citation_count, existing_row["citation_count"])

                    reference_count = (
                        paper.reference_count
                        if paper.reference_count is not None
                        else existing_row["reference_count"]
                    )

                    conn.execute(
                        """
                        UPDATE papers
                        SET title = ?,
                            normalized_title = ?,
                            authors_json = ?,
                            year = COALESCE(?, year),
                            abstract = ?,
                            venue = COALESCE(?, venue),
                            doi = COALESCE(doi, ?),
                            arxiv_id = COALESCE(arxiv_id, ?),
                            semantic_scholar_id = COALESCE(semantic_scholar_id, ?),
                            citation_count = ?,
                            reference_count = ?,
                            source = ?,
                            url = CASE WHEN ? != '' THEN ? ELSE url END,
                            relevance_score = ?,
                            fields_json = ?,
                            last_query = CASE WHEN ? != '' THEN ? ELSE last_query END,
                            updated_at = ?
                        WHERE id = ?
                        """,
                        (
                            paper.title or existing_row["title"],
                            paper.normalized_title or existing_row["normalized_title"],
                            json.dumps(merged_authors),
                            paper.year,
                            merged_abstract,
                            paper.venue,
                            paper.doi,
                            paper.arxiv_id,
                            paper.semantic_scholar_id,
                            citation_count,
                            reference_count,
                            merged_source,
                            paper.url or "",
                            paper.url or "",
                            max(float(paper.relevance_score or 0.0), float(existing_row["relevance_score"] or 0.0))
                            if query == ""
                            else float(paper.relevance_score or 0.0),
                            json.dumps(merged_fields),
                            query,
                            query,
                            now,
                            canonical_id,
                        ),
                    )
                    paper.id = canonical_id
                    updated_row = conn.execute(
                        "SELECT * FROM papers WHERE id = ?", (canonical_id,)
                    ).fetchone()
                    persisted.append(self._row_to_paper(updated_row))
                else:
                    conn.execute(
                        """
                        INSERT INTO papers (
                            id, title, normalized_title, authors_json, year, abstract, venue,
                            doi, arxiv_id, semantic_scholar_id, citation_count, reference_count,
                            source, url, relevance_score, fields_json, last_query,
                            discovered_at, updated_at
                        )
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            paper.id,
                            paper.title,
                            paper.normalized_title,
                            json.dumps(paper.authors),
                            paper.year,
                            paper.abstract,
                            paper.venue,
                            paper.doi,
                            paper.arxiv_id,
                            paper.semantic_scholar_id,
                            paper.citation_count,
                            paper.reference_count,
                            paper.source,
                            paper.url,
                            float(paper.relevance_score or 0.0),
                            json.dumps(paper.fields),
                            query,
                            now,
                            now,
                        ),
                    )
                    persisted.append(paper)
        return persisted

    def get_paper(self, paper_id: str) -> Optional[Paper]:
        """Fetch a single paper by its canonical ID."""
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM papers WHERE id = ?", (paper_id,)).fetchone()
            return self._row_to_paper(row) if row else None

    def get_papers_by_ids(self, paper_ids: List[str]) -> List[Paper]:
        """Fetch multiple papers preserving the requested order."""
        if not paper_ids:
            return []
        placeholders = ",".join("?" for _ in paper_ids)
        with self._connect() as conn:
            rows = conn.execute(
                f"SELECT * FROM papers WHERE id IN ({placeholders})",
                tuple(paper_ids),
            ).fetchall()
        by_id = {row["id"]: self._row_to_paper(row) for row in rows}
        return [by_id[pid] for pid in paper_ids if pid in by_id]

    def get_all_papers(self, limit: int = 200) -> List[Paper]:
        """Return discovered papers ordered by most recently updated."""
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM papers ORDER BY updated_at DESC, rowid DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [self._row_to_paper(row) for row in rows]

    # ------------------------------------------------------------------
    # Reading List (Saved Papers)
    # ------------------------------------------------------------------

    def save_paper_to_library(
        self,
        paper: Paper,
        topic_tag: str = "General",
        reading_status: str = "Unread",
        notes: str = "",
    ) -> bool:
        """Persist a paper in the user's reading list without duplicates.

        Returns True if newly saved, False if already present (and metadata updated).
        """
        persisted = self.upsert_papers([paper])[0]
        now = _utc_now()
        with self._connect() as conn:
            existing = conn.execute(
                "SELECT id FROM saved_papers WHERE paper_id = ?",
                (persisted.id,),
            ).fetchone()
            if existing:
                return False
            conn.execute(
                """
                INSERT INTO saved_papers (
                    paper_id, reading_status, topic_tag, notes, saved_at, updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    persisted.id,
                    reading_status,
                    topic_tag.strip() or "General",
                    notes,
                    now,
                    now,
                ),
            )
        return True

    def is_paper_saved(self, paper_id: str) -> bool:
        """Check whether a paper is already saved in My Library."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT 1 FROM saved_papers WHERE paper_id = ?", (paper_id,)
            ).fetchone()
            return row is not None

    def get_saved_papers(
        self,
        status_filter: Optional[str] = None,
        topic_filter: Optional[str] = None,
    ) -> List[SavedPaperRecord]:
        """Retrieve all saved reading-list entries with analysis availability flags."""
        query = """
            SELECT
                p.*,
                sp.reading_status,
                sp.topic_tag,
                sp.notes,
                sp.saved_at,
                sp.updated_at AS sp_updated_at,
                CASE WHEN pa.id IS NOT NULL AND pa.status = 'success' THEN 1 ELSE 0 END AS has_analysis
            FROM saved_papers sp
            JOIN papers p ON p.id = sp.paper_id
            LEFT JOIN paper_analyses pa ON pa.paper_id = sp.paper_id
            WHERE 1 = 1
        """
        params: List[Any] = []
        if status_filter and status_filter != "All":
            query += " AND sp.reading_status = ?"
            params.append(status_filter)
        if topic_filter and topic_filter != "All":
            query += " AND sp.topic_tag = ?"
            params.append(topic_filter)
        query += " ORDER BY sp.saved_at DESC, sp.id DESC"

        with self._connect() as conn:
            rows = conn.execute(query, tuple(params)).fetchall()

        records: List[SavedPaperRecord] = []
        for row in rows:
            records.append(
                SavedPaperRecord(
                    paper=self._row_to_paper(row),
                    reading_status=row["reading_status"],
                    topic_tag=row["topic_tag"],
                    notes=row["notes"] or "",
                    saved_at=row["saved_at"],
                    updated_at=row["sp_updated_at"],
                    has_analysis=bool(row["has_analysis"]),
                )
            )
        return records

    def update_saved_paper(
        self,
        paper_id: str,
        reading_status: Optional[str] = None,
        topic_tag: Optional[str] = None,
        notes: Optional[str] = None,
    ) -> bool:
        """Update reading status, topic tag, or notes for a saved paper."""
        now = _utc_now()
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM saved_papers WHERE paper_id = ?", (paper_id,)
            ).fetchone()
            if row is None:
                return False
            new_status = reading_status if reading_status is not None else row["reading_status"]
            new_tag = (topic_tag.strip() or "General") if topic_tag is not None else row["topic_tag"]
            new_notes = notes if notes is not None else row["notes"]
            conn.execute(
                """
                UPDATE saved_papers
                SET reading_status = ?, topic_tag = ?, notes = ?, updated_at = ?
                WHERE paper_id = ?
                """,
                (new_status, new_tag, new_notes, now, paper_id),
            )
        return True

    def remove_saved_paper(self, paper_id: str) -> bool:
        """Delete a paper from the reading list."""
        with self._connect() as conn:
            cur = conn.execute("DELETE FROM saved_papers WHERE paper_id = ?", (paper_id,))
            return cur.rowcount > 0

    def get_library_topics(self) -> List[str]:
        """Return sorted unique topic tags in the user's reading list."""
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT DISTINCT topic_tag FROM saved_papers ORDER BY topic_tag ASC"
            ).fetchall()
        return [row["topic_tag"] for row in rows if row["topic_tag"]]

    # ------------------------------------------------------------------
    # Paper Analyses
    # ------------------------------------------------------------------

    def save_paper_analysis(self, analysis: PaperAnalysis) -> int:
        """Persist or update a paper analysis record."""
        now = _utc_now()
        with self._connect() as conn:
            existing = conn.execute(
                "SELECT id FROM paper_analyses WHERE paper_id = ?",
                (analysis.paper_id,),
            ).fetchone()
            if existing:
                conn.execute(
                    """
                    UPDATE paper_analyses
                    SET status = ?,
                        generation_mode = ?,
                        research_problem = ?,
                        research_objectives = ?,
                        methodology = ?,
                        dataset = ?,
                        key_findings = ?,
                        limitations = ?,
                        future_scope = ?,
                        author_reported_json = ?,
                        ai_interpretation_json = ?,
                        disclaimer = ?,
                        error_message = ?,
                        updated_at = ?
                    WHERE paper_id = ?
                    """,
                    (
                        analysis.status,
                        analysis.generation_mode,
                        analysis.research_problem,
                        analysis.research_objectives,
                        analysis.methodology,
                        analysis.dataset,
                        analysis.key_findings,
                        analysis.limitations,
                        analysis.future_scope,
                        json.dumps(analysis.author_reported),
                        json.dumps(analysis.ai_interpretation),
                        analysis.disclaimer,
                        analysis.error_message,
                        now,
                        analysis.paper_id,
                    ),
                )
                return int(existing["id"])
            cur = conn.execute(
                """
                INSERT INTO paper_analyses (
                    paper_id, status, generation_mode, research_problem,
                    research_objectives, methodology, dataset, key_findings,
                    limitations, future_scope, author_reported_json,
                    ai_interpretation_json, disclaimer, error_message,
                    created_at, updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    analysis.paper_id,
                    analysis.status,
                    analysis.generation_mode,
                    analysis.research_problem,
                    analysis.research_objectives,
                    analysis.methodology,
                    analysis.dataset,
                    analysis.key_findings,
                    analysis.limitations,
                    analysis.future_scope,
                    json.dumps(analysis.author_reported),
                    json.dumps(analysis.ai_interpretation),
                    analysis.disclaimer,
                    analysis.error_message,
                    now,
                    now,
                ),
            )
            return int(cur.lastrowid)

    def get_paper_analysis(self, paper_id: str) -> Optional[PaperAnalysis]:
        """Fetch a saved analysis for a specific paper."""
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT pa.*, p.title AS paper_title
                FROM paper_analyses pa
                JOIN papers p ON p.id = pa.paper_id
                WHERE pa.paper_id = ? AND pa.status = 'success'
                """,
                (paper_id,),
            ).fetchone()
        if not row:
            return None
        return PaperAnalysis(
            analysis_id=row["id"],
            paper_id=row["paper_id"],
            paper_title=row["paper_title"],
            status=row["status"],
            generation_mode=row["generation_mode"],
            research_problem=row["research_problem"] or "",
            research_objectives=row["research_objectives"] or "",
            methodology=row["methodology"] or "",
            dataset=row["dataset"] or "",
            key_findings=row["key_findings"] or "",
            limitations=row["limitations"] or "",
            future_scope=row["future_scope"] or "",
            author_reported=json.loads(row["author_reported_json"] or "{}"),
            ai_interpretation=json.loads(row["ai_interpretation_json"] or "{}"),
            disclaimer=row["disclaimer"],
            error_message=row["error_message"],
            created_at=row["created_at"],
        )

    def get_all_successful_analyses(self) -> List[PaperAnalysis]:
        """Return all successful paper analyses."""
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT pa.*, p.title AS paper_title
                FROM paper_analyses pa
                JOIN papers p ON p.id = pa.paper_id
                WHERE pa.status = 'success'
                ORDER BY pa.updated_at DESC
                """
            ).fetchall()
        return [
            PaperAnalysis(
                analysis_id=r["id"],
                paper_id=r["paper_id"],
                paper_title=r["paper_title"],
                status=r["status"],
                generation_mode=r["generation_mode"],
                research_problem=r["research_problem"] or "",
                research_objectives=r["research_objectives"] or "",
                methodology=r["methodology"] or "",
                dataset=r["dataset"] or "",
                key_findings=r["key_findings"] or "",
                limitations=r["limitations"] or "",
                future_scope=r["future_scope"] or "",
                author_reported=json.loads(r["author_reported_json"] or "{}"),
                ai_interpretation=json.loads(r["ai_interpretation_json"] or "{}"),
                disclaimer=r["disclaimer"],
                error_message=r["error_message"],
                created_at=r["created_at"],
            )
            for r in rows
        ]

    # ------------------------------------------------------------------
    # Comparisons
    # ------------------------------------------------------------------

    def save_comparison(self, comparison: ComparisonResult) -> int:
        """Persist a paper comparison record."""
        now = _utc_now()
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO comparisons (
                    paper_ids_json, paper_titles_json, status, generation_mode,
                    comparison_rows_json, similarities_json, differences_json,
                    common_limitations_json, contrasting_methodologies_json,
                    unexplored_areas_json, disclaimer, error_message, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    json.dumps(comparison.paper_ids),
                    json.dumps(comparison.paper_titles),
                    comparison.status,
                    comparison.generation_mode,
                    json.dumps(comparison.comparison_rows),
                    json.dumps(comparison.similarities),
                    json.dumps(comparison.differences),
                    json.dumps(comparison.common_limitations),
                    json.dumps(comparison.contrasting_methodologies),
                    json.dumps(comparison.unexplored_areas),
                    comparison.disclaimer,
                    comparison.error_message,
                    now,
                ),
            )
            return int(cur.lastrowid)

    def get_recent_comparisons(self, limit: int = 10) -> List[ComparisonResult]:
        """Return recent successful comparisons."""
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT * FROM comparisons
                WHERE status = 'success'
                ORDER BY id DESC LIMIT ?
                """,
                (limit,),
            ).fetchall()
        return [
            ComparisonResult(
                comparison_id=r["id"],
                paper_ids=json.loads(r["paper_ids_json"]),
                paper_titles=json.loads(r["paper_titles_json"]),
                comparison_rows=json.loads(r["comparison_rows_json"]),
                similarities=json.loads(r["similarities_json"]),
                differences=json.loads(r["differences_json"]),
                common_limitations=json.loads(r["common_limitations_json"]),
                contrasting_methodologies=json.loads(r["contrasting_methodologies_json"]),
                unexplored_areas=json.loads(r["unexplored_areas_json"]),
                generation_mode=r["generation_mode"],
                disclaimer=r["disclaimer"],
                status=r["status"],
                error_message=r["error_message"],
                created_at=r["created_at"],
            )
            for r in rows
        ]

    # ------------------------------------------------------------------
    # Gap Analyses & Recommendations
    # ------------------------------------------------------------------

    @staticmethod
    def _serialize_gap_items(items: List[GapItem]) -> str:
        return json.dumps([item.__dict__ for item in items])

    @staticmethod
    def _deserialize_gap_items(raw: str) -> List[GapItem]:
        return [GapItem(**entry) for entry in json.loads(raw or "[]")]

    def save_gap_analysis(self, result: GapAnalysisResult) -> int:
        """Persist a gap analysis record."""
        now = _utc_now()
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO gap_analyses (
                    paper_ids_json, paper_titles_json, status, generation_mode,
                    methodological_gaps_json, dataset_gaps_json,
                    common_limitations_json, underexplored_areas_json,
                    future_opportunities_json, scope_disclaimer, error_message, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    json.dumps(result.paper_ids),
                    json.dumps(result.paper_titles),
                    result.status,
                    result.generation_mode,
                    self._serialize_gap_items(result.methodological_gaps),
                    self._serialize_gap_items(result.dataset_gaps),
                    self._serialize_gap_items(result.common_limitations),
                    self._serialize_gap_items(result.underexplored_areas),
                    self._serialize_gap_items(result.future_opportunities),
                    result.scope_disclaimer,
                    result.error_message,
                    now,
                ),
            )
            return int(cur.lastrowid)

    def get_recent_gap_analyses(self, limit: int = 10) -> List[GapAnalysisResult]:
        """Return recent successful gap analyses."""
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT * FROM gap_analyses
                WHERE status = 'success'
                ORDER BY id DESC LIMIT ?
                """,
                (limit,),
            ).fetchall()
        return [
            GapAnalysisResult(
                gap_analysis_id=r["id"],
                paper_ids=json.loads(r["paper_ids_json"]),
                paper_titles=json.loads(r["paper_titles_json"]),
                methodological_gaps=self._deserialize_gap_items(r["methodological_gaps_json"]),
                dataset_gaps=self._deserialize_gap_items(r["dataset_gaps_json"]),
                common_limitations=self._deserialize_gap_items(r["common_limitations_json"]),
                underexplored_areas=self._deserialize_gap_items(r["underexplored_areas_json"]),
                future_opportunities=self._deserialize_gap_items(r["future_opportunities_json"]),
                generation_mode=r["generation_mode"],
                scope_disclaimer=r["scope_disclaimer"],
                status=r["status"],
                error_message=r["error_message"],
                created_at=r["created_at"],
            )
            for r in rows
        ]

    def save_recommendations(self, rec_result: RecommendationResult) -> int:
        """Persist generated research recommendations."""
        now = _utc_now()
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO recommendations (
                    gap_analysis_id, paper_ids_json, status, generation_mode,
                    items_json, disclaimer, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    rec_result.gap_analysis_id,
                    json.dumps(rec_result.paper_ids),
                    rec_result.status,
                    rec_result.generation_mode,
                    json.dumps([item.__dict__ for item in rec_result.items]),
                    rec_result.disclaimer,
                    now,
                ),
            )
            return int(cur.lastrowid)

    def get_recent_recommendations(self, limit: int = 10) -> List[RecommendationResult]:
        """Return recent successful recommendations."""
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT * FROM recommendations
                WHERE status = 'success'
                ORDER BY id DESC LIMIT ?
                """,
                (limit,),
            ).fetchall()
        return [
            RecommendationResult(
                recommendation_id=r["id"],
                gap_analysis_id=r["gap_analysis_id"],
                paper_ids=json.loads(r["paper_ids_json"]),
                items=[RecommendationItem(**item) for item in json.loads(r["items_json"] or "[]")],
                generation_mode=r["generation_mode"],
                disclaimer=r["disclaimer"],
                status=r["status"],
                created_at=r["created_at"],
            )
            for r in rows
        ]

    # ------------------------------------------------------------------
    # Research Drafts & Versions
    # ------------------------------------------------------------------

    def save_draft(self, draft: ResearchDraft, create_new_version: bool = True) -> ResearchDraft:
        """Save a research draft (either as a new version or updating the latest version)."""
        now = _utc_now()
        with self._connect() as conn:
            latest = conn.execute(
                """
                SELECT MAX(version) AS max_ver FROM research_drafts WHERE draft_key = ?
                """,
                (draft.draft_key,),
            ).fetchone()
            max_ver = int(latest["max_ver"]) if latest and latest["max_ver"] is not None else 0

            if max_ver > 0 and not create_new_version and draft.draft_id is not None:
                conn.execute(
                    """
                    UPDATE research_drafts
                    SET title = ?,
                        topic = ?,
                        source_paper_ids_json = ?,
                        gap_context_json = ?,
                        recommendation_context_json = ?,
                        sections_json = ?,
                        generation_mode = ?,
                        disclaimer = ?,
                        updated_at = ?
                    WHERE id = ?
                    """,
                    (
                        draft.title,
                        draft.topic,
                        json.dumps(draft.source_paper_ids),
                        json.dumps(draft.gap_context or {}),
                        json.dumps(draft.recommendation_context or {}),
                        json.dumps(draft.sections),
                        draft.generation_mode,
                        draft.disclaimer,
                        now,
                        draft.draft_id,
                    ),
                )
                return replace(draft, updated_at=now)

            next_version = max_ver + 1
            cur = conn.execute(
                """
                INSERT INTO research_drafts (
                    draft_key, version, title, topic, source_paper_ids_json,
                    gap_context_json, recommendation_context_json, sections_json,
                    generation_mode, disclaimer, created_at, updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    draft.draft_key,
                    next_version,
                    draft.title,
                    draft.topic,
                    json.dumps(draft.source_paper_ids),
                    json.dumps(draft.gap_context or {}),
                    json.dumps(draft.recommendation_context or {}),
                    json.dumps(draft.sections),
                    draft.generation_mode,
                    draft.disclaimer,
                    now,
                    now,
                ),
            )
            return replace(
                draft,
                draft_id=int(cur.lastrowid),
                version=next_version,
                created_at=now,
                updated_at=now,
            )

    def get_all_drafts(self) -> List[ResearchDraft]:
        """Return all saved draft versions ordered by most recently updated."""
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM research_drafts ORDER BY updated_at DESC, id DESC"
            ).fetchall()
        return [
            ResearchDraft(
                draft_id=r["id"],
                draft_key=r["draft_key"],
                version=r["version"],
                title=r["title"],
                topic=r["topic"] or "",
                source_paper_ids=json.loads(r["source_paper_ids_json"] or "[]"),
                gap_context=json.loads(r["gap_context_json"] or "{}"),
                recommendation_context=json.loads(r["recommendation_context_json"] or "{}"),
                sections=json.loads(r["sections_json"] or "{}"),
                generation_mode=r["generation_mode"],
                disclaimer=r["disclaimer"],
                created_at=r["created_at"],
                updated_at=r["updated_at"],
            )
            for r in rows
        ]

    def delete_draft_version(self, draft_id: int) -> bool:
        """Delete a specific saved draft version."""
        with self._connect() as conn:
            cur = conn.execute("DELETE FROM research_drafts WHERE id = ?", (draft_id,))
            return cur.rowcount > 0

    # ------------------------------------------------------------------
    # Discovery Query Cache
    # ------------------------------------------------------------------

    def save_discovery_query(
        self,
        query: str,
        normalized_query: str,
        paper_ids: List[str],
        topic_overview: Dict[str, Any],
        keywords: List[str],
        related_topics: List[str],
        api_statuses: Dict[str, str],
        raw_count: int,
        deduplicated_count: int,
        generation_mode: str,
    ) -> int:
        """Record a successful discovery query for history and API caching."""
        now = _utc_now()
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO discovery_queries (
                    query, normalized_query, paper_ids_json, topic_overview_json,
                    keywords_json, related_topics_json, api_statuses_json,
                    raw_count, deduplicated_count, generation_mode, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    query,
                    normalized_query,
                    json.dumps(paper_ids),
                    json.dumps(topic_overview),
                    json.dumps(keywords),
                    json.dumps(related_topics),
                    json.dumps(api_statuses),
                    raw_count,
                    deduplicated_count,
                    generation_mode,
                    now,
                ),
            )
            return int(cur.lastrowid)

    def get_cached_discovery_query(self, normalized_query: str) -> Optional[Dict[str, Any]]:
        """Return the latest cached discovery record for an identical normalized query."""
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT * FROM discovery_queries
                WHERE normalized_query = ?
                ORDER BY id DESC LIMIT 1
                """,
                (normalized_query,),
            ).fetchone()
        if not row:
            return None
        return {
            "query": row["query"],
            "paper_ids": json.loads(row["paper_ids_json"]),
            "topic_overview": json.loads(row["topic_overview_json"]),
            "keywords": json.loads(row["keywords_json"]),
            "related_topics": json.loads(row["related_topics_json"]),
            "api_statuses": json.loads(row["api_statuses_json"]),
            "raw_count": row["raw_count"],
            "deduplicated_count": row["deduplicated_count"],
            "generation_mode": row["generation_mode"],
            "created_at": row["created_at"],
        }

    # ------------------------------------------------------------------
    # Activity Logging & Dashboard Metrics
    # ------------------------------------------------------------------

    def log_activity(
        self,
        action_type: str,
        status: str,
        description: str,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Record an application activity entry in SQLite."""
        now = _utc_now()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO research_activity (
                    action_type, status, description, metadata_json, created_at
                )
                VALUES (?, ?, ?, ?, ?)
                """,
                (
                    action_type,
                    status,
                    description,
                    json.dumps(metadata or {}),
                    now,
                ),
            )

    def get_recent_activity(self, limit: int = 12) -> List[Dict[str, Any]]:
        """Return recent successful research activities from SQLite."""
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT id, action_type, status, description, metadata_json, created_at
                FROM research_activity
                WHERE status = 'success'
                ORDER BY id DESC LIMIT ?
                """,
                (limit,),
            ).fetchall()
        return [
            {
                "id": r["id"],
                "action_type": r["action_type"],
                "status": r["status"],
                "description": r["description"],
                "metadata": json.loads(r["metadata_json"] or "{}"),
                "created_at": r["created_at"],
            }
            for r in rows
        ]

    def get_dashboard_metrics(self) -> DashboardMetrics:
        """Compute genuine dashboard statistics strictly from SQLite records."""
        with self._connect() as conn:
            papers_discovered = int(
                conn.execute("SELECT COUNT(*) FROM papers").fetchone()[0]
            )
            papers_saved = int(
                conn.execute("SELECT COUNT(DISTINCT paper_id) FROM saved_papers").fetchone()[0]
            )
            papers_analyzed = int(
                conn.execute(
                    "SELECT COUNT(DISTINCT paper_id) FROM paper_analyses WHERE status = 'success'"
                ).fetchone()[0]
            )
            comparisons_completed = int(
                conn.execute(
                    "SELECT COUNT(*) FROM comparisons WHERE status = 'success'"
                ).fetchone()[0]
            )
            drafts_generated = int(
                conn.execute("SELECT COUNT(DISTINCT draft_key) FROM research_drafts").fetchone()[0]
            )

        return DashboardMetrics(
            papers_discovered=papers_discovered,
            papers_saved=papers_saved,
            papers_analyzed=papers_analyzed,
            comparisons_completed=comparisons_completed,
            drafts_generated=drafts_generated,
        )
