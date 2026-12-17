"""Comparative Analysis page for comparing 2 to 5 selected papers."""

from __future__ import annotations

import html

import pandas as pd
import streamlit as st

from agents.orchestrator import AgentOrchestrator
from database.models import ComparisonResult
from utils.ui_components import get_available_papers, navigate_to, render_notice, render_page_header


def _render_insight_list(title: str, items: list[str]) -> None:
    st.markdown(f"**{title}**")
    if not items:
        st.caption("No items identified.")
        return
    for item in items:
        st.markdown(f"- {item}")


def render(orchestrator: AgentOrchestrator) -> None:
    """Render the Compare page supporting 2 to 5 papers."""
    render_page_header(
        "Comparative Paper Analysis",
        "Select between 2 and 5 papers to compare problems, methodologies, datasets, findings, and limitations side by side.",
    )

    papers = get_available_papers(orchestrator)
    if len(papers) < 2:
        render_notice(
            "At least 2 papers are required for comparison. Discover or save papers first."
        )
        return

    paper_map = {p.id: p for p in papers}
    default_selected = [
        pid for pid in st.session_state.get("selected_compare_paper_ids", []) if pid in paper_map
    ]
    if not default_selected and len(papers) >= 2:
        default_selected = [papers[0].id, papers[1].id]

    selected_ids = st.multiselect(
        "Select 2 to 5 Papers to Compare",
        options=list(paper_map.keys()),
        default=default_selected[:5],
        format_func=lambda pid: f"{paper_map[pid].title} ({paper_map[pid].year or 'n.d.'})",
        max_selections=5,
    )
    st.session_state["selected_compare_paper_ids"] = selected_ids

    if len(selected_ids) < 2 or len(selected_ids) > 5:
        st.warning("Please select between 2 and 5 papers to run comparative analysis.")

    col_btn, _ = st.columns([1.4, 2.6])
    with col_btn:
        compare_clicked = st.button(
            "Compare Selected Papers",
            type="primary",
            disabled=not (2 <= len(selected_ids) <= 5),
            use_container_width=True,
        )

    if compare_clicked:
        selected_papers = [paper_map[pid] for pid in selected_ids]
        progress_bar = st.progress(0.05, text="Starting comparative analysis...")
        result = orchestrator.run_comparison(
            selected_papers,
            progress_cb=lambda msg, frac: progress_bar.progress(min(1.0, max(0.0, frac)), text=msg),
        )
        progress_bar.empty()
        st.session_state["active_comparison_result"] = result

    comparison: ComparisonResult | None = st.session_state.get("active_comparison_result")
    if not comparison:
        recent = orchestrator.db.get_recent_comparisons(limit=1)
        if recent:
            comparison = recent[0]

    if not comparison:
        render_notice("Select 2–5 papers and click 'Compare Selected Papers' to build a side-by-side matrix.")
        return

    if comparison.status != "success":
        st.error(comparison.error_message or "Comparison failed.")
        return

    render_notice(comparison.disclaimer)

    st.markdown("### Side-by-Side Comparison Matrix")
    df = pd.DataFrame(comparison.comparison_rows)
    st.dataframe(df, use_container_width=True, hide_index=True)

    st.markdown("### Comparative Insights")
    c1, c2 = st.columns(2, gap="large")
    with c1:
        with st.container():
            st.markdown('<div class="ll-card">', unsafe_allow_html=True)
            _render_insight_list("Similarities", comparison.similarities)
            st.markdown("<hr style='border-color:#DED6E5;'>", unsafe_allow_html=True)
            _render_insight_list("Common Limitations", comparison.common_limitations)
            st.markdown("<hr style='border-color:#DED6E5;'>", unsafe_allow_html=True)
            _render_insight_list("Potential Unexplored Areas", comparison.unexplored_areas)
            st.markdown("</div>", unsafe_allow_html=True)
    with c2:
        with st.container():
            st.markdown('<div class="ll-card">', unsafe_allow_html=True)
            _render_insight_list("Differences", comparison.differences)
            st.markdown("<hr style='border-color:#DED6E5;'>", unsafe_allow_html=True)
            _render_insight_list("Contrasting Methodologies", comparison.contrasting_methodologies)
            st.markdown("</div>", unsafe_allow_html=True)

    st.markdown("### Next Step")
    if st.button(
        "Proceed to Research Gap Analysis with These Selected Papers",
        type="primary",
    ):
        st.session_state["selected_gap_paper_ids"] = list(comparison.paper_ids)
        st.session_state["insights_default_tab"] = "Gap Analysis & Recommendations"
        navigate_to("Research Insights")
