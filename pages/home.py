"""Home Dashboard page for LitLens."""

from __future__ import annotations

import html

import streamlit as st

from agents.orchestrator import AgentOrchestrator
from utils.ui_components import navigate_to, render_page_header


def _render_metric_card(label: str, value: int) -> None:
    st.markdown(
        f"""
        <div class="ll-metric-card">
            <div class="ll-metric-label">{html.escape(label)}</div>
            <div class="ll-metric-value">{value}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render(orchestrator: AgentOrchestrator) -> None:
    """Render the LitLens Home Dashboard backed strictly by SQLite records."""
    render_page_header(
        "Welcome to LitLens",
        "See beyond the literature — discover, analyze, compare, and draft academic research in one organized workflow.",
    )

    # Research Topic Search Shortcut
    with st.container():
        st.markdown("### Quick Topic Search")
        with st.form("home_search_form", clear_on_submit=False):
            col_q, col_btn = st.columns([4, 1])
            with col_q:
                quick_query = st.text_input(
                    "Search academic papers",
                    placeholder="e.g., Retrieval Augmented Generation in Healthcare, Graph Neural Networks...",
                    label_visibility="collapsed",
                )
            with col_btn:
                submitted = st.form_submit_button("Search Literature", type="primary", use_container_width=True)

            if submitted:
                if quick_query.strip():
                    st.session_state["pending_search_query"] = quick_query.strip()
                    navigate_to("Discover")
                else:
                    st.warning("Enter a research topic before searching.")

    st.markdown("### Research Workspace Metrics")
    metrics = orchestrator.get_dashboard_metrics()
    m1, m2, m3, m4, m5 = st.columns(5)
    with m1:
        _render_metric_card("Papers Discovered", metrics.papers_discovered)
    with m2:
        _render_metric_card("Papers Saved", metrics.papers_saved)
    with m3:
        _render_metric_card("Papers Analyzed", metrics.papers_analyzed)
    with m4:
        _render_metric_card("Comparisons Done", metrics.comparisons_completed)
    with m5:
        _render_metric_card("Drafts Generated", metrics.drafts_generated)

    st.markdown("<div style='height:0.6rem;'></div>", unsafe_allow_html=True)

    # Quick Navigation & Recent Research Activity
    col_nav, col_act = st.columns([1.15, 1.35], gap="large")

    with col_nav:
        st.markdown("### Quick Navigation")
        nav_items = [
            ("Discover", "Discover Papers", "Multi-API retrieval across Semantic Scholar, arXiv, and Crossref."),
            ("Analyze", "Analyze a Paper", "Extract research problem, methodology, findings, and limitations."),
            ("Compare", "Compare 2–5 Papers", "Side-by-side matrix and comparative methodological insights."),
            ("Research Insights", "Explore Insights", "Gap analysis, recommendations, Citation Explorer, and Timeline."),
            ("My Library", "Open Reading List", "Organize saved papers by status (Unread, Reading, Completed)."),
            ("Draft Studio", "Open Draft Studio", "Generate, edit, version, and export DOCX, PDF, and Markdown drafts."),
        ]
        for target_page, btn_label, desc in nav_items:
            c1, c2 = st.columns([1.6, 1])
            with c1:
                st.markdown(
                    f"<div style='font-size:0.9rem; color:#4B4354; padding-top:0.2rem;'>"
                    f"<strong>{html.escape(target_page)}</strong><br>"
                    f"<span style='color:#766D7C; font-size:0.82rem;'>{html.escape(desc)}</span></div>",
                    unsafe_allow_html=True,
                )
            with c2:
                if st.button(btn_label, key=f"home_nav_{target_page}", use_container_width=True):
                    navigate_to(target_page)
            st.markdown("<hr style='margin:0.45rem 0; border-color:#DED6E5;'>", unsafe_allow_html=True)

    with col_act:
        st.markdown("### Recent Research Activity")
        activities = orchestrator.get_recent_activity(limit=10)
        if not activities:
            st.markdown(
                """
                <div class="ll-card">
                    <p style="margin:0; color:#766D7C;">
                        No research activity recorded yet. Start by searching a topic in
                        <strong>Discover</strong> to populate your workspace metrics and activity log.
                    </p>
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            for item in activities:
                action_label = item["action_type"].replace("_", " ").title()
                st.markdown(
                    f"""
                    <div class="ll-activity-item">
                        <div>
                            <span class="ll-badge">{html.escape(action_label)}</span>
                            <span class="ll-activity-desc">{html.escape(item["description"])}</span>
                        </div>
                        <div class="ll-activity-time">{html.escape(item["created_at"])}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
