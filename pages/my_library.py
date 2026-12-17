"""My Library (Reading List) page backed by SQLite."""

from __future__ import annotations

import html

import streamlit as st

from agents.orchestrator import AgentOrchestrator
from database.models import READING_STATUSES
from utils.helpers import format_authors
from utils.ui_components import navigate_to, render_notice, render_page_header


def render(orchestrator: AgentOrchestrator) -> None:
    """Render the persistent Reading List page."""
    render_page_header(
        "My Library — Reading List",
        "Organize saved research papers by topic and reading status, inspect saved analyses, and open source links.",
    )

    topics = orchestrator.db.get_library_topics()
    f1, f2 = st.columns(2)
    with f1:
        status_filter = st.selectbox("Filter by Reading Status", options=["All"] + READING_STATUSES)
    with f2:
        topic_filter = st.selectbox("Filter by Topic Tag", options=["All"] + topics)

    records = orchestrator.get_library_papers(status_filter=status_filter, topic_filter=topic_filter)

    if not records:
        render_notice(
            "No saved papers match your current filters. Save papers from Discover to build your reading list."
        )
        return

    st.caption(f"Showing {len(records)} saved paper(s).")

    for idx, rec in enumerate(records):
        p = rec.paper
        status_badge = f"Status: {rec.reading_status}"
        topic_badge = f"Topic: {rec.topic_tag}"
        analysis_badge = "Analysis Saved" if rec.has_analysis else "Not Analyzed Yet"

        st.markdown(
            f"""
            <div class="ll-card">
                <h4 style="margin:0 0 0.35rem 0; color:#322B3A;">{html.escape(p.title)}</h4>
                <div style="font-size:0.86rem; color:#766D7C; margin-bottom:0.5rem;">
                    {html.escape(format_authors(p.authors))} &bull; {p.year or 'Year unavailable'} &bull;
                    {html.escape(p.venue or 'Venue unavailable')} &bull; Saved {html.escape(rec.saved_at)}
                </div>
                <div style="margin-bottom:0.4rem;">
                    <span class="ll-badge">{html.escape(status_badge)}</span>
                    <span class="ll-badge-muted">{html.escape(topic_badge)}</span>
                    <span class="ll-badge-muted">{html.escape(analysis_badge)}</span>
                    <span class="ll-badge-muted">{html.escape(p.source)}</span>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        c1, c2, c3 = st.columns([1.1, 1.3, 1.6])
        with c1:
            new_status = st.selectbox(
                "Reading Status",
                options=READING_STATUSES,
                index=READING_STATUSES.index(rec.reading_status) if rec.reading_status in READING_STATUSES else 0,
                key=f"lib_status_{p.id}",
            )
        with c2:
            new_topic = st.text_input(
                "Topic Tag",
                value=rec.topic_tag,
                key=f"lib_topic_{p.id}",
            )
        with c3:
            new_notes = st.text_input(
                "Notes",
                value=rec.notes,
                placeholder="Optional reading notes...",
                key=f"lib_notes_{p.id}",
            )

        b1, b2, b3, b4 = st.columns([1.1, 1.1, 1.1, 1.1])
        with b1:
            if st.button("Save Changes", key=f"lib_update_{p.id}", type="primary", use_container_width=True):
                orchestrator.db.update_saved_paper(
                    paper_id=p.id,
                    reading_status=new_status,
                    topic_tag=new_topic,
                    notes=new_notes,
                )
                st.success("Reading list entry updated.")
                st.rerun()
        with b2:
            if p.url:
                st.link_button("Original Source", url=p.url, use_container_width=True)
            else:
                st.button("Link Unavailable", disabled=True, key=f"lib_nolink_{idx}", use_container_width=True)
        with b3:
            if st.button("Open in Analyze", key=f"lib_analyze_{p.id}", use_container_width=True):
                st.session_state["selected_analysis_paper_id"] = p.id
                navigate_to("Analyze")
        with b4:
            if st.button("Remove", key=f"lib_remove_{p.id}", use_container_width=True):
                orchestrator.db.remove_saved_paper(p.id)
                st.info("Removed from My Library.")
                st.rerun()

        if rec.has_analysis:
            saved_analysis = orchestrator.db.get_paper_analysis(p.id)
            if saved_analysis:
                with st.expander("View Saved Paper Analysis"):
                    st.markdown(f"**Research Problem:** {saved_analysis.research_problem}")
                    st.markdown(f"**Research Objectives:** {saved_analysis.research_objectives}")
                    st.markdown(f"**Methodology:** {saved_analysis.methodology}")
                    st.markdown(f"**Dataset:** {saved_analysis.dataset}")
                    st.markdown(f"**Key Findings:** {saved_analysis.key_findings}")
                    st.markdown(f"**Limitations:** {saved_analysis.limitations}")
                    st.markdown(f"**Future Scope:** {saved_analysis.future_scope}")

        st.markdown("<hr style='border-color:#DED6E5; margin:0.8rem 0;'>", unsafe_allow_html=True)
