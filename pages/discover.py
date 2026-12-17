"""Research Discovery page integrating Semantic Scholar, arXiv, and Crossref."""

from __future__ import annotations

import html
from typing import List

import streamlit as st

from agents.orchestrator import AgentOrchestrator
from database.models import DiscoveryResult, Paper
from utils.ui_components import navigate_to, render_notice, render_page_header, render_paper_summary_card


def _execute_discovery(
    orchestrator: AgentOrchestrator,
    query: str,
    limit_per_source: int,
    sources: List[str],
    use_cache: bool,
) -> None:
    progress_bar = st.progress(0.05, text="Starting research discovery...")

    def _update(msg: str, frac: float) -> None:
        progress_bar.progress(min(1.0, max(0.0, frac)), text=msg)

    try:
        result = orchestrator.run_discovery(
            query=query,
            limit_per_source=limit_per_source,
            sources=sources,
            use_cache=use_cache,
            progress_cb=_update,
        )
        st.session_state["last_discovery_result"] = result
        st.session_state["last_discovery_query"] = query
    except Exception as exc:
        st.error(f"Discovery failed: {exc}")
    finally:
        progress_bar.empty()


def render(orchestrator: AgentOrchestrator) -> None:
    """Render the Discover page with search, overview, filters, and paper cards."""
    render_page_header(
        "Research Discovery",
        "Search live academic repositories, inspect AI/NLP topic overviews, filter papers, and save to your library.",
    )

    pending_query = st.session_state.pop("pending_search_query", None)
    default_query = pending_query or st.session_state.get("last_discovery_query", "")

    with st.form("discover_search_form", clear_on_submit=False):
        c1, c2 = st.columns([4, 1])
        with c1:
            query_input = st.text_input(
                "Research Topic or Keywords",
                value=default_query,
                placeholder="Enter a topic (e.g., transformer interpretability, federated learning healthcare)",
            )
        with c2:
            st.markdown("<div style='height:1.72rem;'></div>", unsafe_allow_html=True)
            search_btn = st.form_submit_button("Discover Papers", type="primary", use_container_width=True)

        opt1, opt2, opt3 = st.columns([2, 1, 1])
        with opt1:
            selected_sources = st.multiselect(
                "Academic APIs",
                options=["Semantic Scholar", "arXiv", "Crossref"],
                default=["Semantic Scholar", "arXiv", "Crossref"],
            )
        with opt2:
            limit_per_source = st.slider("Results per API", min_value=5, max_value=20, value=8, step=1)
        with opt3:
            force_refresh = st.checkbox("Bypass local query cache", value=False)

    if pending_query and pending_query.strip():
        _execute_discovery(
            orchestrator=orchestrator,
            query=pending_query.strip(),
            limit_per_source=limit_per_source,
            sources=selected_sources or ["Semantic Scholar", "arXiv", "Crossref"],
            use_cache=not force_refresh,
        )
    elif search_btn:
        if not query_input.strip():
            st.warning("Please enter a research topic to search.")
        elif not selected_sources:
            st.warning("Please select at least one academic API source.")
        else:
            _execute_discovery(
                orchestrator=orchestrator,
                query=query_input.strip(),
                limit_per_source=limit_per_source,
                sources=selected_sources,
                use_cache=not force_refresh,
            )

    result: DiscoveryResult | None = st.session_state.get("last_discovery_result")
    if not result:
        render_notice(
            "Enter a research topic above to retrieve genuine academic papers via Semantic Scholar, arXiv, and Crossref. "
            "LitLens retrieves abstracts and metadata only (no PDF downloading or scraping)."
        )
        return

    # API Status & Deduplication Summary
    status_badges = " ".join(
        f'<span class="ll-badge-muted"><strong>{html.escape(api)}:</strong> {html.escape(st_msg)}</span>'
        for api, st_msg in result.api_statuses.items()
    )
    cache_label = "Loaded from local query cache" if result.from_cache else "Live API query"
    st.markdown(
        f"""
        <div style="margin-bottom:0.85rem;">
            <span class="ll-badge">{html.escape(cache_label)}</span>
            <span class="ll-badge">{result.deduplicated_count} unique papers (from {result.raw_count} raw records)</span>
            {status_badges}
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Surface clear source-specific errors/warnings so failed or rate-limited APIs are never silent
    for api_name, api_status in result.api_statuses.items():
        if not str(api_status).startswith("OK"):
            st.warning(f"**{api_name} API issue:** {api_status}")

    if not result.papers:
        st.warning(
            "No papers matched your query or upstream APIs returned empty results. "
            "Try broadening your keywords or checking the API statuses above."
        )
        return

    # Topic Overview, Keywords & Related Topics
    overview = result.topic_overview
    with st.expander("AI-Assisted Topic Overview, Keywords & Related Topics", expanded=True):
        st.markdown(
            f"""
            <div class="ll-card-soft">
                <span class="ll-badge">Mode: {html.escape("LLM Synthesis" if overview.generation_mode == "llm" else "Local NLP Fallback")}</span>
                <p style="margin:0.4rem 0 0 0; font-size:0.88rem; color:#4B4354;">
                    {html.escape(overview.limitation_note)}
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.markdown("**Topic Background**")
        st.write(overview.background)

        ov1, ov2 = st.columns(2)
        with ov1:
            st.markdown("**Main Research Areas**")
            for item in overview.main_research_areas:
                st.markdown(f"- {item}")
            st.markdown("**Important Concepts**")
            for item in overview.important_concepts:
                st.markdown(f"- {item}")
        with ov2:
            st.markdown("**Major Applications**")
            for item in overview.major_applications:
                st.markdown(f"- {item}")
            st.markdown("**General Challenges**")
            for item in overview.general_challenges:
                st.markdown(f"- {item}")

        if result.keywords:
            st.markdown("**Extracted Research Keywords**")
            kw_html = " ".join(f'<span class="ll-badge">{html.escape(kw)}</span>' for kw in result.keywords)
            st.markdown(kw_html, unsafe_allow_html=True)

        if result.related_topics:
            st.markdown("**Related Research Topics** *(click any topic to search)*")
            rel_cols = st.columns(min(4, len(result.related_topics)))
            for idx, topic_name in enumerate(result.related_topics):
                with rel_cols[idx % len(rel_cols)]:
                    if st.button(topic_name, key=f"rel_topic_{idx}_{topic_name}", use_container_width=True):
                        st.session_state["pending_search_query"] = topic_name
                        st.rerun()

    # Filtering & Sorting Controls
    st.markdown("### Retrieved Academic Papers")
    years = [p.year for p in result.papers if p.year]
    min_year = min(years) if years else 1990
    max_year = max(years) if years else 2026

    f1, f2, f3, f4 = st.columns([1.2, 1.1, 1.1, 1.1])
    with f1:
        if min_year < max_year:
            year_range = st.slider("Publication Year", min_value=min_year, max_value=max_year, value=(min_year, max_year))
        else:
            year_range = (min_year, max_year)
            st.caption(f"Publication Year: {min_year if years else 'Unavailable'}")
    with f2:
        min_rel = st.slider("Minimum Relevance", min_value=0.0, max_value=1.0, value=0.0, step=0.05)
    with f3:
        source_filter = st.selectbox(
            "Filter by Source",
            options=["All", "Semantic Scholar", "arXiv", "Crossref"],
        )
    with f4:
        sort_by = st.selectbox(
            "Sort Results By",
            options=["Relevance Score", "Publication Year (Newest)", "Citation Count"],
        )

    include_unknown_year = st.checkbox("Include papers without publication year metadata", value=True)

    filtered: List[Paper] = []
    for p in result.papers:
        if p.year is not None:
            if not (year_range[0] <= p.year <= year_range[1]):
                continue
        elif not include_unknown_year:
            continue
        if p.relevance_score < min_rel:
            continue
        if source_filter != "All" and source_filter.lower() not in (p.source or "").lower():
            continue
        filtered.append(p)

    if sort_by == "Publication Year (Newest)":
        filtered.sort(key=lambda p: (p.year or 0, p.relevance_score), reverse=True)
    elif sort_by == "Citation Count":
        filtered.sort(key=lambda p: (p.citation_count if p.citation_count is not None else -1, p.relevance_score), reverse=True)
    else:
        filtered.sort(key=lambda p: p.relevance_score, reverse=True)

    st.caption(f"Showing {len(filtered)} of {len(result.papers)} discovered papers.")

    for idx, paper in enumerate(filtered):
        render_paper_summary_card(paper)
        b1, b2, b3, b4 = st.columns([1.2, 1.2, 1.2, 1.3])
        with b1:
            if paper.url:
                st.link_button("Original Source", url=paper.url, use_container_width=True)
            else:
                st.button("Link Unavailable", disabled=True, key=f"nolink_{idx}_{paper.id}", use_container_width=True)
        with b2:
            already_saved = orchestrator.db.is_paper_saved(paper.id)
            if already_saved:
                st.button("Saved in Library", disabled=True, key=f"saved_{idx}_{paper.id}", use_container_width=True)
            else:
                if st.button("Save to My Library", key=f"save_{idx}_{paper.id}", use_container_width=True):
                    saved_ok = orchestrator.save_paper_to_library(paper, topic_tag=result.query[:50])
                    if saved_ok:
                        st.success("Saved to My Library.")
                        st.rerun()
        with b3:
            if st.button("Analyze This Paper", key=f"analyze_{idx}_{paper.id}", type="primary", use_container_width=True):
                st.session_state["selected_analysis_paper_id"] = paper.id
                st.session_state["trigger_analysis_now"] = True
                navigate_to("Analyze")
        with b4:
            if st.button("Explore Citations", key=f"cit_{idx}_{paper.id}", use_container_width=True):
                st.session_state["selected_citation_paper_id"] = paper.id
                st.session_state["insights_default_tab"] = "Citation Explorer"
                navigate_to("Research Insights")
        st.markdown("<div style='height:0.35rem;'></div>", unsafe_allow_html=True)
