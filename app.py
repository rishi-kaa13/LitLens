"""Main Streamlit entry point for LitLens – Intelligent Academic Research Assistant."""

from __future__ import annotations

import html
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

from agents.orchestrator import AgentOrchestrator
from pages import (
    analyze,
    compare,
    discover,
    draft_studio,
    home,
    my_library,
    research_insights,
)
from utils.ui_components import NAV_PAGES


load_dotenv()

st.set_page_config(
    page_title="LitLens — Intelligent Academic Research Assistant",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded",
)


def _load_css() -> None:
    css_path = Path(__file__).resolve().parent / "assets" / "style.css"
    if css_path.exists():
        css_text = css_path.read_text(encoding="utf-8")
        st.markdown(f"<style>{css_text}</style>", unsafe_allow_html=True)


def _get_orchestrator() -> AgentOrchestrator:
    if "orchestrator" not in st.session_state:
        st.session_state["orchestrator"] = AgentOrchestrator()
    return st.session_state["orchestrator"]


_PAGE_DISPATCH = {
    "Home": home.render,
    "Discover": discover.render,
    "Analyze": analyze.render,
    "Compare": compare.render,
    "Research Insights": research_insights.render,
    "My Library": my_library.render,
    "Draft Studio": draft_studio.render,
}

_PAGE_ICONS = {
    "Home": "🏠",
    "Discover": "🔎",
    "Analyze": "🧪",
    "Compare": "⚖️",
    "Research Insights": "💡",
    "My Library": "📚",
    "Draft Studio": "✍️",
}


def main() -> None:
    """Initialize state, render persistent navigation sidebar, and dispatch active page."""
    _load_css()
    orchestrator = _get_orchestrator()

    if "active_page" not in st.session_state or st.session_state["active_page"] not in NAV_PAGES:
        st.session_state["active_page"] = "Home"

    active_page = st.session_state["active_page"]

    with st.sidebar:
        st.markdown(
            """
            <div class="ll-brand">
                <div class="ll-brand-title">LitLens</div>
                <div class="ll-brand-tagline">See beyond the literature.</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown(
            "<div style='font-size:0.75rem; font-weight:700; text-transform:uppercase; "
            "letter-spacing:0.06em; color:#766D7C; margin-bottom:0.4rem;'>Navigation</div>",
            unsafe_allow_html=True,
        )

        for page_name in NAV_PAGES:
            is_active = page_name == active_page
            icon = _PAGE_ICONS.get(page_name, "")
            if st.button(
                f"{icon}  {page_name}",
                key=f"sidebar_nav_{page_name}",
                type="primary" if is_active else "secondary",
                use_container_width=True,
            ):
                if not is_active:
                    st.session_state["active_page"] = page_name
                    st.rerun()

        st.markdown("<hr style='border-color:#DED6E5; margin:1rem 0;'>", unsafe_allow_html=True)
        ai_mode = orchestrator.get_ai_mode_label()
        metrics = orchestrator.get_dashboard_metrics()
        st.markdown(
            f"""
            <div class="ll-card" style="padding:0.85rem 0.95rem; font-size:0.82rem;">
                <div style="font-weight:700; color:#322B3A; margin-bottom:0.35rem;">Workspace Status</div>
                <div style="color:#4B4354; margin-bottom:0.25rem;">
                    <strong>Synthesis:</strong> {html.escape(ai_mode)}
                </div>
                <div style="color:#766D7C;">
                    Papers: {metrics.papers_discovered} &bull; Saved: {metrics.papers_saved} &bull; Drafts: {metrics.drafts_generated}
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    renderer = _PAGE_DISPATCH.get(active_page, home.render)
    renderer(orchestrator)


if __name__ == "__main__":
    main()
