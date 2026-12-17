"""Structured Paper Analysis page for LitLens."""

from __future__ import annotations

import html

import streamlit as st

from agents.orchestrator import AgentOrchestrator
from database.models import PaperAnalysis
from utils.helpers import format_authors
from utils.ui_components import get_available_papers, render_notice, render_page_header


_ANALYSIS_FIELDS = [
    ("1. Research Problem", "research_problem"),
    ("2. Research Objectives", "research_objectives"),
    ("3. Methodology", "methodology"),
    ("4. Dataset", "dataset"),
    ("5. Key Findings", "key_findings"),
    ("6. Limitations", "limitations"),
    ("7. Future Scope", "future_scope"),
]


def _render_analysis_view(analysis: PaperAnalysis) -> None:
    render_notice(analysis.disclaimer)

    if analysis.status != "success":
        st.error(analysis.error_message or "Structured analysis could not be generated for this paper.")
        return

    mode_label = "LLM Synthesis" if analysis.generation_mode == "llm" else "Local NLP Fallback"
    st.markdown(
        f'<span class="ll-badge">Mode: {html.escape(mode_label)}</span> '
        f'<span class="ll-badge-muted">Paper: {html.escape(analysis.paper_title)}</span>',
        unsafe_allow_html=True,
    )

    for heading, key in _ANALYSIS_FIELDS:
        author_val = analysis.author_reported.get(key, "Not explicitly stated in the abstract.")
        interp_val = analysis.ai_interpretation.get(key, "Unavailable.")
        main_val = getattr(analysis, key, "")

        st.markdown(
            f"""
            <div class="ll-card">
                <h4 style="margin:0 0 0.5rem 0; color:#322B3A;">{html.escape(heading)}</h4>
                <p style="margin:0 0 0.65rem 0; color:#4B4354; font-size:0.95rem;">
                    {html.escape(main_val)}
                </p>
                <div style="display:grid; grid-template-columns: 1fr 1fr; gap:0.8rem;">
                    <div style="background:#F7F5F8; border:1px solid #DED6E5; border-radius:8px; padding:0.7rem;">
                        <div style="font-size:0.76rem; font-weight:700; color:#6A5880; text-transform:uppercase; margin-bottom:0.25rem;">
                            Author-Reported (Abstract Evidence)
                        </div>
                        <div style="font-size:0.86rem; color:#4B4354;">{html.escape(author_val)}</div>
                    </div>
                    <div style="background:#F1ECF6; border:1px solid #C7B7D5; border-radius:8px; padding:0.7rem;">
                        <div style="font-size:0.76rem; font-weight:700; color:#4B4354; text-transform:uppercase; margin-bottom:0.25rem;">
                            AI / NLP Interpretation
                        </div>
                        <div style="font-size:0.86rem; color:#4B4354;">{html.escape(interp_val)}</div>
                    </div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )


def render(orchestrator: AgentOrchestrator) -> None:
    """Render the Paper Analysis page."""
    render_page_header(
        "Paper Analysis Agent",
        "Generate structured, abstract-grounded analyses that separate author-reported evidence from AI/NLP interpretation.",
    )

    papers = get_available_papers(orchestrator)
    if not papers:
        render_notice(
            "No discovered or saved papers are available yet. Search for papers in Discover first."
        )
        return

    paper_map = {p.id: p for p in papers}
    paper_ids = list(paper_map.keys())
    preselected_id = st.session_state.get("selected_analysis_paper_id")
    default_idx = paper_ids.index(preselected_id) if preselected_id in paper_ids else 0

    selected_id = st.selectbox(
        "Select Paper to Analyze",
        options=paper_ids,
        index=default_idx,
        format_func=lambda pid: f"{paper_map[pid].title} ({paper_map[pid].year or 'n.d.'})",
    )
    selected_paper = paper_map[selected_id]
    st.session_state["selected_analysis_paper_id"] = selected_id

    st.markdown(
        f"""
        <div class="ll-card-soft">
            <strong>{html.escape(selected_paper.title)}</strong><br>
            <span style="font-size:0.86rem; color:#4B4354;">
                {html.escape(format_authors(selected_paper.authors))} &bull;
                {selected_paper.year or 'Year unavailable'} &bull;
                {html.escape(selected_paper.venue or 'Venue unavailable')}
            </span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    c1, c2, c3 = st.columns([1.3, 1.3, 1.2])
    with c1:
        analyze_clicked = st.button("Analyze This Paper", type="primary", use_container_width=True)
    with c2:
        force_rerun = st.checkbox("Re-generate fresh analysis", value=False)
    with c3:
        if selected_paper.url:
            st.link_button("Open Original Source", url=selected_paper.url, use_container_width=True)

    auto_trigger = st.session_state.pop("trigger_analysis_now", False)

    if analyze_clicked or auto_trigger:
        with st.spinner("Analyzing abstract and metadata..."):
            analysis = orchestrator.run_paper_analysis(
                selected_paper,
                save_result=True,
                force_refresh=force_rerun,
            )
            st.session_state["active_analysis_result"] = analysis

    # Show current or previously saved analysis for the selected paper
    display_analysis = st.session_state.get("active_analysis_result")
    if not display_analysis or display_analysis.paper_id != selected_paper.id:
        display_analysis = orchestrator.db.get_paper_analysis(selected_paper.id)

    if display_analysis:
        _render_analysis_view(display_analysis)
        if display_analysis.status == "success":
            if st.button("Save Paper & Analysis to My Library", key=f"save_analyzed_{selected_paper.id}"):
                added = orchestrator.save_paper_to_library(selected_paper, topic_tag="Analyzed")
                if added:
                    st.success("Paper and its analysis are saved in My Library.")
                else:
                    st.info("This paper is already in My Library with its saved analysis linked.")
    else:
        render_notice("Click 'Analyze This Paper' above to generate and save a structured 7-part analysis.")

    # Saved Analyses Archive
    saved_analyses = orchestrator.db.get_all_successful_analyses()
    if saved_analyses:
        st.markdown("### Saved Paper Analyses")
        for item in saved_analyses:
            with st.expander(f"{item.paper_title} ({item.generation_mode}) — {item.created_at or ''}"):
                st.markdown(f"**Research Problem:** {item.research_problem}")
                st.markdown(f"**Methodology:** {item.methodology}")
                st.markdown(f"**Dataset:** {item.dataset}")
                st.markdown(f"**Key Findings:** {item.key_findings}")
                st.markdown(f"**Limitations:** {item.limitations}")
