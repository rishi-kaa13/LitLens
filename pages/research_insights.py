"""Research Insights page: Gap Analysis, Recommendations, Citation Explorer, and Timeline."""

from __future__ import annotations

import html
from collections import Counter
from typing import Dict, List

import pandas as pd
import plotly.express as px
import streamlit as st

from agents.orchestrator import AgentOrchestrator
from database.models import GapAnalysisResult, GapItem, Paper, RecommendationResult
from utils.helpers import format_authors
from utils.text_processing import extract_keywords_tfidf
from utils.ui_components import get_available_papers, navigate_to, render_notice, render_page_header


def _render_gap_group(heading: str, items: List[GapItem]) -> None:
    st.markdown(f"#### {heading}")
    if not items:
        st.caption("No items identified in this category for the selected papers.")
        return
    for item in items:
        papers_str = ", ".join(item.supporting_papers) if item.supporting_papers else "Selected papers"
        st.markdown(
            f"""
            <div class="ll-card">
                <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:0.5rem;">
                    <strong style="color:#322B3A; font-size:1rem;">{html.escape(item.title)}</strong>
                    <span class="ll-badge">{html.escape(item.evidence_type)}</span>
                </div>
                <p style="margin:0.45rem 0; color:#4B4354; font-size:0.93rem;">{html.escape(item.description)}</p>
                <div style="font-size:0.85rem; color:#766D7C;">
                    <strong>Reasoning:</strong> {html.escape(item.reasoning)}<br>
                    <strong>Supporting Papers:</strong> {html.escape(papers_str)}
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )


def _render_gaps_and_recommendations(orchestrator: AgentOrchestrator, papers: List[Paper]) -> None:
    st.markdown("### Selected-Papers Research Gap Analysis")
    render_notice(
        "Gap analysis runs ONLY on papers you explicitly select below. LitLens never extrapolates "
        "a small selection of abstracts into a claim that a topic is globally unexplored."
    )

    if len(papers) < 2:
        st.info("Discover or save at least 2 papers to run Research Gap Analysis.")
        return

    paper_map = {p.id: p for p in papers}
    preselected = [
        pid for pid in st.session_state.get("selected_gap_paper_ids", []) if pid in paper_map
    ]

    selected_ids = st.multiselect(
        "Explicitly Select Papers for Gap Analysis (minimum 2)",
        options=list(paper_map.keys()),
        default=preselected,
        format_func=lambda pid: f"{paper_map[pid].title} ({paper_map[pid].year or 'n.d.'})",
    )
    st.session_state["selected_gap_paper_ids"] = selected_ids

    col_gap, col_rec = st.columns([1.4, 1.4])
    with col_gap:
        run_gap_btn = st.button(
            "Identify Research Gaps (Selected Only)",
            type="primary",
            disabled=len(selected_ids) < 2,
            use_container_width=True,
        )

    if run_gap_btn:
        selected_papers = [paper_map[pid] for pid in selected_ids]
        bar = st.progress(0.05, text="Analyzing selected papers for research gaps...")
        gap_res = orchestrator.run_gap_analysis(
            selected_papers,
            progress_cb=lambda msg, frac: bar.progress(min(1.0, max(0.0, frac)), text=msg),
        )
        bar.empty()
        st.session_state["active_gap_result"] = gap_res
        st.session_state["active_gap_papers"] = selected_papers
        # Clear stale recommendations when a new gap analysis runs
        st.session_state.pop("active_rec_result", None)

    gap_result: GapAnalysisResult | None = st.session_state.get("active_gap_result")
    gap_papers: List[Paper] = st.session_state.get("active_gap_papers", [])

    if not gap_result:
        st.caption("Select 2 or more papers and click 'Identify Research Gaps' to begin.")
        return

    if gap_result.status != "success":
        st.error(gap_result.error_message or "Gap analysis failed.")
        return

    render_notice(gap_result.scope_disclaimer)

    _render_gap_group("Methodological Gaps", gap_result.methodological_gaps)
    _render_gap_group("Dataset-Related Gaps", gap_result.dataset_gaps)
    _render_gap_group("Common Limitations", gap_result.common_limitations)
    _render_gap_group("Underexplored Research Areas (Within Selection)", gap_result.underexplored_areas)
    _render_gap_group("Future Research Opportunities", gap_result.future_opportunities)

    st.markdown("---")
    st.markdown("### Gap-Grounded Research Recommendations")
    if st.button("Generate Research Recommendations from These Gaps", type="primary"):
        with st.spinner("Generating gap-grounded recommendations..."):
            active_papers = gap_papers or orchestrator.db.get_papers_by_ids(gap_result.paper_ids)
            rec_res = orchestrator.run_recommendations(gap_result, active_papers)
            st.session_state["active_rec_result"] = rec_res

    rec_result: RecommendationResult | None = st.session_state.get("active_rec_result")
    if rec_result and rec_result.status == "success":
        render_notice(rec_result.disclaimer)
        for idx, rec in enumerate(rec_result.items):
            st.markdown(
                f"""
                <div class="ll-card">
                    <h4 style="margin:0 0 0.45rem 0; color:#322B3A;">{html.escape(rec.title)}</h4>
                    <p style="margin:0.25rem 0;"><strong>Suggested Research Direction:</strong> {html.escape(rec.suggested_direction)}</p>
                    <p style="margin:0.25rem 0;"><strong>Potential Research Question:</strong> {html.escape(rec.research_question)}</p>
                    <p style="margin:0.25rem 0;"><strong>Relevance Explanation:</strong> {html.escape(rec.relevance_explanation)}</p>
                    <p style="margin:0.25rem 0;"><strong>Possible Methodology:</strong> {html.escape(rec.possible_methodology)}</p>
                    <p style="margin:0.25rem 0;"><strong>Expected Research Contribution:</strong> {html.escape(rec.expected_contribution)}</p>
                    <p style="margin:0.35rem 0 0 0; font-size:0.86rem; color:#766D7C;">
                        <strong>Supporting Gap:</strong> {html.escape(rec.supporting_gap)}<br>
                        <strong>Supporting Papers:</strong> {html.escape(", ".join(rec.supporting_papers))}
                    </p>
                </div>
                """,
                unsafe_allow_html=True,
            )
            if st.button("Develop This Idea", key=f"develop_idea_{idx}", type="primary"):
                st.session_state["draft_seed"] = {
                    "title": f"Research Proposal: {rec.suggested_direction}",
                    "topic": rec.suggested_direction,
                    "paper_ids": list(gap_result.paper_ids),
                    "recommendation_context": rec.__dict__,
                    "gap_context": {
                        "summary": rec.supporting_gap,
                        "methodological_gaps": [g.__dict__ for g in gap_result.methodological_gaps],
                        "dataset_gaps": [g.__dict__ for g in gap_result.dataset_gaps],
                        "common_limitations": [g.__dict__ for g in gap_result.common_limitations],
                        "underexplored_areas": [g.__dict__ for g in gap_result.underexplored_areas],
                    },
                }
                navigate_to("Draft Studio")


def _render_citation_explorer(orchestrator: AgentOrchestrator, papers: List[Paper]) -> None:
    st.markdown("### Citation Explorer")
    if not papers:
        render_notice("Discover or save papers first to explore their live citations and references.")
        return

    paper_map = {p.id: p for p in papers}
    paper_ids = list(paper_map.keys())
    preselected = st.session_state.get("selected_citation_paper_id")
    default_idx = paper_ids.index(preselected) if preselected in paper_ids else 0

    selected_id = st.selectbox(
        "Select Paper to Inspect Citations & References",
        options=paper_ids,
        index=default_idx,
        format_func=lambda pid: f"{paper_map[pid].title} ({paper_map[pid].year or 'n.d.'})",
    )
    selected_paper = paper_map[selected_id]
    st.session_state["selected_citation_paper_id"] = selected_id

    c1, c2 = st.columns([1.3, 1.3])
    with c1:
        fetch_clicked = st.button("Fetch Live Citation Details", type="primary", use_container_width=True)
    with c2:
        if selected_paper.url:
            st.link_button("Open Original Source", url=selected_paper.url, use_container_width=True)

    if fetch_clicked:
        with st.spinner("Querying Semantic Scholar and Crossref for live citation data..."):
            cit_data = orchestrator.explore_citations(selected_paper, limit=10)
            st.session_state["active_citation_data"] = cit_data

    cit_data = st.session_state.get("active_citation_data")
    if not cit_data or cit_data["paper"].id != selected_paper.id:
        render_notice("Click 'Fetch Live Citation Details' to inspect citations, references, and related papers.")
        return

    k1, k2, k3 = st.columns(3)
    with k1:
        val = cit_data["citation_count"]
        st.metric("Citation Count", val if val is not None else "Unavailable")
    with k2:
        val = cit_data["reference_count"]
        st.metric("Reference Count", val if val is not None else "Unavailable")
    with k3:
        val = cit_data["influential_citation_count"]
        st.metric("Influential Citations", val if val is not None else "Unavailable")

    st.caption(
        f"API Status — Semantic Scholar: {cit_data['s2_status']} | Crossref: {cit_data['crossref_status']}"
    )
    for notice in cit_data.get("notices") or []:
        st.info(notice)

    t_cit, t_ref, t_rel = st.tabs(["Citing Papers", "References", "Related Papers"])
    with t_cit:
        citing = cit_data.get("citing_papers") or []
        if not citing:
            st.caption("No citing papers available from the upstream API.")
        else:
            for idx, cp in enumerate(citing):
                st.markdown(
                    f"**{idx + 1}. {cp.title}** ({cp.year or 'n.d.'}) — {format_authors(cp.authors)}  "
                    f"| Citations: {cp.citation_count if cp.citation_count is not None else 'n/a'}"
                )
                if cp.url:
                    st.link_button("Open Paper", url=cp.url, key=f"citing_link_{idx}_{cp.id}")

    with t_ref:
        s2_refs = cit_data.get("references_papers") or []
        cr_refs = cit_data.get("crossref_references") or []
        if s2_refs:
            for idx, rp in enumerate(s2_refs):
                st.markdown(f"**{idx + 1}. {rp.title}** ({rp.year or 'n.d.'}) — {format_authors(rp.authors)}")
                if rp.url:
                    st.link_button("Open Reference", url=rp.url, key=f"s2ref_link_{idx}_{rp.id}")
        elif cr_refs:
            for idx, ref in enumerate(cr_refs):
                st.markdown(
                    f"**{idx + 1}. {ref.get('title')}** ({ref.get('year') or 'n.d.'})"
                )
                if ref.get("url"):
                    st.link_button("Open DOI", url=ref["url"], key=f"crref_link_{idx}")
        else:
            st.caption("No reference list metadata exposed by the upstream APIs for this record.")

    with t_rel:
        related = cit_data.get("related_papers") or []
        st.caption(f"Discovery Source: {cit_data.get('related_source')}")
        if not related:
            st.caption("No related papers available.")
        else:
            for idx, rel in enumerate(related):
                st.markdown(
                    f"**{idx + 1}. {rel.title}** ({rel.year or 'n.d.'}) — {format_authors(rel.authors)}"
                )
                if rel.url:
                    st.link_button("Open Related Paper", url=rel.url, key=f"rel_link_{idx}_{rel.id}")


def _render_research_timeline(orchestrator: AgentOrchestrator, papers: List[Paper]) -> None:
    st.markdown("### Research Timeline")
    render_notice(
        "Scope Notice: These visualizations reflect ONLY the papers retrieved into your LitLens workspace "
        "(from your searches/library). They do NOT represent the complete historical volume of the entire research field."
    )

    last_discovery = st.session_state.get("last_discovery_result")
    scope_options = ["All Retrieved Papers in Workspace"]
    if last_discovery and getattr(last_discovery, "papers", None):
        scope_options.insert(0, f"Current Search Results ('{last_discovery.query}')")

    selected_scope = st.selectbox("Timeline Dataset Scope", options=scope_options)
    target_papers = (
        last_discovery.papers
        if selected_scope.startswith("Current Search Results") and last_discovery
        else papers
    )

    dated_papers = [p for p in target_papers if p.year is not None]
    if not dated_papers:
        st.info("No retrieved papers with publication year metadata are available yet.")
        return

    df_raw = pd.DataFrame(
        [
            {
                "Year": int(p.year),
                "Title": p.title,
                "Primary Source": p.source.split(",")[0].strip() if p.source else "Unknown",
                "Citations": p.citation_count if p.citation_count is not None else 0,
            }
            for p in dated_papers
        ]
    )

    by_year = df_raw.groupby("Year", as_index=False).size().rename(columns={"size": "Papers"}).sort_values("Year")
    by_year["Cumulative Papers"] = by_year["Papers"].cumsum()

    c1, c2 = st.columns(2)
    with c1:
        fig_bar = px.bar(
            by_year,
            x="Year",
            y="Papers",
            title="Retrieved Publications by Year",
            color_discrete_sequence=["#9180A6"],
        )
        fig_bar.update_layout(
            plot_bgcolor="#FFFFFF",
            paper_bgcolor="#FFFFFF",
            font_color="#4B4354",
            xaxis=dict(dtick=1),
        )
        st.plotly_chart(fig_bar, use_container_width=True)

    with c2:
        fig_line = px.area(
            by_year,
            x="Year",
            y="Cumulative Papers",
            title="Cumulative Retrieved Activity Over Time",
            markers=True,
            color_discrete_sequence=["#6A5880"],
        )
        fig_line.update_layout(
            plot_bgcolor="#FFFFFF",
            paper_bgcolor="#FFFFFF",
            font_color="#4B4354",
            xaxis=dict(dtick=1),
        )
        st.plotly_chart(fig_line, use_container_width=True)

    by_source = (
        df_raw.groupby(["Year", "Primary Source"], as_index=False)
        .size()
        .rename(columns={"size": "Count"})
    )
    fig_src = px.bar(
        by_source,
        x="Year",
        y="Count",
        color="Primary Source",
        barmode="stack",
        title="Retrieved Papers by Primary Source Over Time",
        color_discrete_sequence=["#6A5880", "#9180A6", "#C7B7D5", "#766D7C"],
    )
    fig_src.update_layout(plot_bgcolor="#FFFFFF", paper_bgcolor="#FFFFFF", font_color="#4B4354")
    st.plotly_chart(fig_src, use_container_width=True)

    # Honest Topic Development Observations computed from retrieved papers
    st.markdown("#### Topic Development Observations (From Retrieved Sample)")
    year_counts = Counter(int(p.year) for p in dated_papers)
    peak_year, peak_count = year_counts.most_common(1)[0]
    min_y, max_y = min(year_counts), max(year_counts)

    recent_cutoff = max(min_y, max_y - 2)
    older_docs = [f"{p.title}. {p.abstract}" for p in dated_papers if p.year < recent_cutoff]
    recent_docs = [f"{p.title}. {p.abstract}" for p in dated_papers if p.year >= recent_cutoff]
    older_kws = extract_keywords_tfidf(older_docs, top_k=5)
    recent_kws = extract_keywords_tfidf(recent_docs, top_k=5)

    obs_lines = [
        f"- **Sample Span:** {len(dated_papers)} dated papers ranging from **{min_y}** to **{max_y}** (excluding {len(target_papers) - len(dated_papers)} undated records).",
        f"- **Peak Year in Retrieved Sample:** **{peak_year}** with **{peak_count}** retrieved publication(s).",
    ]
    if recent_kws:
        obs_lines.append(
            f"- **Prominent Terms in {recent_cutoff}–{max_y} Papers:** {', '.join(recent_kws)}."
        )
    if older_kws:
        obs_lines.append(
            f"- **Prominent Terms in Pre-{recent_cutoff} Papers:** {', '.join(older_kws)}."
        )
    st.markdown("\n".join(obs_lines))


def render(orchestrator: AgentOrchestrator) -> None:
    """Render the Research Insights hub."""
    render_page_header(
        "Research Insights",
        "Identify gaps strictly from selected papers, generate recommendations, explore citations, and inspect publication trends.",
    )

    papers = get_available_papers(orchestrator)
    sections = ["Gap Analysis & Recommendations", "Citation Explorer", "Research Timeline"]
    default_tab = st.session_state.pop("insights_default_tab", None)
    if default_tab in sections:
        st.session_state["insights_active_section"] = default_tab

    active_section = st.radio(
        "Insights View",
        options=sections,
        horizontal=True,
        key="insights_active_section",
        label_visibility="collapsed",
    )
    st.markdown("<div style='height:0.5rem;'></div>", unsafe_allow_html=True)

    if active_section == "Gap Analysis & Recommendations":
        _render_gaps_and_recommendations(orchestrator, papers)
    elif active_section == "Citation Explorer":
        _render_citation_explorer(orchestrator, papers)
    else:
        _render_research_timeline(orchestrator, papers)
