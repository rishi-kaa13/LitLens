"""Shared UI helpers and state navigation utilities for LitLens pages."""

from __future__ import annotations

import html
from typing import List

import streamlit as st

from database.models import Paper
from utils.helpers import format_authors


NAV_PAGES: List[str] = [
    "Home",
    "Discover",
    "Analyze",
    "Compare",
    "Research Insights",
    "My Library",
    "Draft Studio",
]


def navigate_to(page_name: str) -> None:
    """Switch the active page cleanly and rerun."""
    if page_name in NAV_PAGES:
        st.session_state["active_page"] = page_name
        st.rerun()


def render_page_header(title: str, subtitle: str) -> None:
    """Render a consistent academic header banner."""
    st.markdown(
        f"""
        <div class="ll-hero">
            <h1>{html.escape(title)}</h1>
            <p>{html.escape(subtitle)}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_notice(message: str) -> None:
    """Render an accessible lavender notice box."""
    st.markdown(
        f'<div class="ll-notice">{html.escape(message)}</div>',
        unsafe_allow_html=True,
    )


def render_paper_summary_card(paper: Paper) -> None:
    """Render paper metadata cleanly inside a white card with high-contrast badges."""
    authors_str = format_authors(paper.authors, max_authors=5)
    year_str = str(paper.year) if paper.year else "Year unavailable"
    venue_str = paper.venue or "Venue unavailable"
    doi_str = paper.doi or "DOI unavailable"
    cit_str = f"{paper.citation_count} citations" if paper.citation_count is not None else "Citations unavailable"
    rel_str = f"Relevance {paper.relevance_score:.2f}" if paper.relevance_score else "Relevance n/a"

    st.markdown(
        f"""
        <div class="ll-card">
            <h4 style="margin:0 0 0.35rem 0; color:#322B3A;">{html.escape(paper.title)}</h4>
            <div style="font-size:0.88rem; color:#766D7C; margin-bottom:0.55rem;">
                {html.escape(authors_str)} &bull; {html.escape(year_str)} &bull; {html.escape(venue_str)}
            </div>
            <div style="margin-bottom:0.65rem;">
                <span class="ll-badge">{html.escape(paper.source)}</span>
                <span class="ll-badge-muted">{html.escape(rel_str)}</span>
                <span class="ll-badge-muted">{html.escape(cit_str)}</span>
                <span class="ll-badge-muted">DOI: {html.escape(doi_str)}</span>
            </div>
            <p style="font-size:0.93rem; color:#4B4354; line-height:1.55; margin:0;">
                {html.escape(paper.abstract) if (paper.abstract and paper.abstract.strip()) else "<i>Abstract unavailable from source</i>"}
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def get_available_papers(orchestrator) -> List[Paper]:
    """Return deduplicated list of papers from current session plus SQLite history."""
    papers_by_id = {}
    for p in orchestrator.db.get_all_papers(limit=150):
        papers_by_id[p.id] = p
    discovery_res = st.session_state.get("last_discovery_result")
    if discovery_res and getattr(discovery_res, "papers", None):
        for p in discovery_res.papers:
            papers_by_id[p.id] = p
    return list(papers_by_id.values())
