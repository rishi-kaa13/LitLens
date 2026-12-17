"""Draft Studio page for generating, editing, versioning, and exporting proposals."""

from __future__ import annotations

import html
import re
import uuid
from typing import Any, Dict, List

import streamlit as st

from agents.orchestrator import AgentOrchestrator
from database.models import DRAFT_SECTION_ORDER, ResearchDraft
from utils.ui_components import get_available_papers, render_notice, render_page_header


def _ensure_draft_state() -> None:
    if "draft_sections" not in st.session_state:
        st.session_state["draft_sections"] = {sec: "" for sec in DRAFT_SECTION_ORDER}
    if "draft_key" not in st.session_state:
        st.session_state["draft_key"] = f"draft-{uuid.uuid4().hex[:10]}"
    if "draft_version" not in st.session_state:
        st.session_state["draft_version"] = 1
    if "draft_title" not in st.session_state:
        st.session_state["draft_title"] = "Untitled Research Proposal"
    if "draft_topic" not in st.session_state:
        st.session_state["draft_topic"] = ""
    if "draft_paper_ids" not in st.session_state:
        st.session_state["draft_paper_ids"] = []
    if "draft_gap_context" not in st.session_state:
        st.session_state["draft_gap_context"] = {}
    if "draft_rec_context" not in st.session_state:
        st.session_state["draft_rec_context"] = {}
    if "draft_mode" not in st.session_state:
        st.session_state["draft_mode"] = "nlp_fallback"
    if "draft_disclaimer" not in st.session_state:
        st.session_state["draft_disclaimer"] = (
            "Proposed methodology and expected outcomes represent planned research, not verified results. "
            "All references are linked strictly to retrieved papers."
        )


def _apply_draft_seed_if_present() -> None:
    seed = st.session_state.pop("draft_seed", None)
    if not seed:
        return
    st.session_state["draft_key"] = f"draft-{uuid.uuid4().hex[:10]}"
    st.session_state["draft_version"] = 1
    st.session_state["draft_id"] = None
    st.session_state["draft_title"] = seed.get("title") or "Research Proposal"
    st.session_state["draft_topic"] = seed.get("topic") or ""
    st.session_state["draft_paper_ids"] = list(seed.get("paper_ids") or [])
    st.session_state["draft_gap_context"] = seed.get("gap_context") or {}
    st.session_state["draft_rec_context"] = seed.get("recommendation_context") or {}
    st.session_state["draft_sections"] = {sec: "" for sec in DRAFT_SECTION_ORDER}
    st.session_state["draft_auto_generate_notice"] = True


def _build_draft_object() -> ResearchDraft:
    sections = {
        sec: st.session_state.get(f"editor_{sec}", st.session_state["draft_sections"].get(sec, ""))
        for sec in DRAFT_SECTION_ORDER
    }
    return ResearchDraft(
        draft_id=st.session_state.get("draft_id"),
        draft_key=st.session_state["draft_key"],
        version=int(st.session_state.get("draft_version", 1)),
        title=st.session_state.get("draft_title", "Untitled Research Proposal"),
        topic=st.session_state.get("draft_topic", ""),
        source_paper_ids=list(st.session_state.get("draft_paper_ids", [])),
        sections=sections,
        generation_mode=st.session_state.get("draft_mode", "nlp_fallback"),
        disclaimer=st.session_state.get("draft_disclaimer", ""),
        gap_context=st.session_state.get("draft_gap_context") or {},
        recommendation_context=st.session_state.get("draft_rec_context") or {},
    )


def render(orchestrator: AgentOrchestrator) -> None:
    """Render the editable Draft Studio with Mode A, Mode B, versioning, and exports."""
    _ensure_draft_state()
    _apply_draft_seed_if_present()

    render_page_header(
        "Draft Studio",
        "Generate, edit, version, and export structured academic research proposals grounded in your selected literature.",
    )

    if st.session_state.pop("draft_auto_generate_notice", False):
        st.success(
            "Loaded recommendation and supporting gap context from 'Develop This Idea'. "
            "Click 'Generate Complete Draft' or generate individual sections below."
        )

    available_papers = get_available_papers(orchestrator)
    paper_map = {p.id: p for p in available_papers}

    # Saved Draft Versions Loader
    saved_drafts = orchestrator.db.get_all_drafts()
    if saved_drafts:
        with st.expander("Load or Manage Saved Draft Versions", expanded=False):
            draft_options = {
                f"{d.draft_id}": d for d in saved_drafts if d.draft_id is not None
            }
            chosen_id = st.selectbox(
                "Saved Drafts",
                options=list(draft_options.keys()),
                format_func=lambda did: (
                    f"{draft_options[did].title} (v{draft_options[did].version}) — {draft_options[did].updated_at}"
                ),
            )
            ld1, ld2 = st.columns([1.2, 1.2])
            with ld1:
                if st.button("Load Selected Draft", use_container_width=True):
                    d = draft_options[chosen_id]
                    st.session_state["draft_id"] = d.draft_id
                    st.session_state["draft_key"] = d.draft_key
                    st.session_state["draft_version"] = d.version
                    st.session_state["draft_title"] = d.title
                    st.session_state["draft_topic"] = d.topic
                    st.session_state["draft_paper_ids"] = list(d.source_paper_ids)
                    st.session_state["draft_gap_context"] = d.gap_context or {}
                    st.session_state["draft_rec_context"] = d.recommendation_context or {}
                    st.session_state["draft_mode"] = d.generation_mode
                    st.session_state["draft_disclaimer"] = d.disclaimer
                    st.session_state["draft_sections"] = dict(d.sections)
                    for sec in DRAFT_SECTION_ORDER:
                        st.session_state[f"editor_{sec}"] = d.sections.get(sec, "")
                    st.rerun()
            with ld2:
                if st.button("Delete Selected Version", use_container_width=True):
                    orchestrator.db.delete_draft_version(int(chosen_id))
                    st.info("Deleted draft version.")
                    st.rerun()

    # Research Context & Metadata Setup
    st.markdown("### 1. Draft Context & Grounding")
    c_title, c_topic = st.columns(2)
    with c_title:
        st.session_state["draft_title"] = st.text_input(
            "Proposal Title",
            value=st.session_state["draft_title"],
        )
    with c_topic:
        st.session_state["draft_topic"] = st.text_input(
            "Research Topic / Focus",
            value=st.session_state["draft_topic"],
            placeholder="e.g., Improving Cross-Domain Generalization in Clinical RAG",
        )

    valid_default_ids = [pid for pid in st.session_state["draft_paper_ids"] if pid in paper_map]
    selected_paper_ids = st.multiselect(
        "Supporting Academic Papers (used for Literature Review & Verified References)",
        options=list(paper_map.keys()),
        default=valid_default_ids,
        format_func=lambda pid: f"{paper_map[pid].title} ({paper_map[pid].year or 'n.d.'})",
    )
    st.session_state["draft_paper_ids"] = selected_paper_ids
    selected_papers = [paper_map[pid] for pid in selected_paper_ids]

    rec_ctx: Dict[str, Any] = st.session_state.get("draft_rec_context") or {}
    if rec_ctx:
        st.markdown(
            f"""
            <div class="ll-card-soft">
                <strong>Linked Recommendation:</strong> {html.escape(str(rec_ctx.get("suggested_direction", "")))}<br>
                <span style="font-size:0.86rem;">
                    <strong>Research Question:</strong> {html.escape(str(rec_ctx.get("research_question", "")))}
                </span>
            </div>
            """,
            unsafe_allow_html=True,
        )

    # Mode A: Complete Draft Generation
    st.markdown("### 2. Generation Modes")
    g1, g2, g3 = st.columns([1.6, 1.3, 1.3])
    with g1:
        if st.button("MODE A: Generate Complete Draft (All 8 Sections)", type="primary", use_container_width=True):
            with st.spinner("Generating all 8 structured research sections..."):
                generated = orchestrator.generate_complete_draft(
                    title=st.session_state["draft_title"],
                    topic=st.session_state["draft_topic"],
                    papers=selected_papers,
                    gap_context=st.session_state.get("draft_gap_context"),
                    recommendation_context=st.session_state.get("draft_rec_context"),
                    draft_key=st.session_state["draft_key"],
                )
                st.session_state["draft_sections"] = dict(generated.sections)
                st.session_state["draft_mode"] = generated.generation_mode
                st.session_state["draft_disclaimer"] = generated.disclaimer
                for sec in DRAFT_SECTION_ORDER:
                    st.session_state[f"editor_{sec}"] = generated.sections.get(sec, "")
                st.success("Generated all 8 sections. Edit freely below and save when ready.")
                st.rerun()
    with g2:
        if st.button("Save as New Version", use_container_width=True):
            draft_obj = _build_draft_object()
            saved = orchestrator.save_draft(draft_obj, create_new_version=True)
            st.session_state["draft_id"] = saved.draft_id
            st.session_state["draft_version"] = saved.version
            st.success(f"Saved draft '{saved.title}' as v{saved.version}.")
    with g3:
        can_update = st.session_state.get("draft_id") is not None
        if st.button("Update Current Version", disabled=not can_update, use_container_width=True):
            draft_obj = _build_draft_object()
            saved = orchestrator.save_draft(draft_obj, create_new_version=False)
            st.success(f"Updated v{saved.version} in SQLite.")

    render_notice(st.session_state["draft_disclaimer"])

    # Mode B: Editable Sections & Individual Regeneration
    st.markdown("### 3. Editable Proposal Sections (Mode B: Individual Section Generation)")
    for idx, sec_name in enumerate(DRAFT_SECTION_ORDER, start=1):
        editor_key = f"editor_{sec_name}"
        if editor_key not in st.session_state:
            st.session_state[editor_key] = st.session_state["draft_sections"].get(sec_name, "")

        with st.container():
            h_col, b_col, c_col = st.columns([2.6, 1.3, 0.9])
            with h_col:
                st.markdown(f"#### {idx}. {sec_name}")
            with b_col:
                if st.button(f"Generate / Regenerate", key=f"regen_{sec_name}", use_container_width=True):
                    content, mode = orchestrator.generate_draft_section(
                        section_name=sec_name,
                        topic=st.session_state["draft_topic"],
                        papers=selected_papers,
                        gap_context=st.session_state.get("draft_gap_context"),
                        recommendation_context=st.session_state.get("draft_rec_context"),
                        existing_sections=st.session_state["draft_sections"],
                    )
                    st.session_state["draft_sections"][sec_name] = content
                    st.session_state[editor_key] = content
                    if mode != "verified_metadata":
                        st.session_state["draft_mode"] = mode
                    st.rerun()
            with c_col:
                show_copy = st.toggle("Copy Box", key=f"copy_toggle_{sec_name}")

            updated_val = st.text_area(
                label=sec_name,
                key=editor_key,
                height=190 if sec_name in {"Literature Review", "Proposed Methodology", "References"} else 145,
                label_visibility="collapsed",
            )
            st.session_state["draft_sections"][sec_name] = updated_val

            if show_copy:
                st.caption("Use the copy icon in the top-right corner of the box below:")
                st.code(updated_val or "(Empty section)", language="markdown")

    # Exports (Markdown, DOCX, PDF)
    st.markdown("### 4. Export Research Draft")
    current_draft = _build_draft_object()
    safe_slug = re.sub(r"[^a-zA-Z0-9_-]+", "_", current_draft.title).strip("_") or "litlens_draft"

    md_text = orchestrator.export_service.export_markdown(current_draft)
    docx_bytes = orchestrator.export_service.export_docx(current_draft)
    pdf_bytes = orchestrator.export_service.export_pdf(current_draft)

    e1, e2, e3 = st.columns(3)
    with e1:
        st.download_button(
            label="Export as Markdown (.md)",
            data=md_text.encode("utf-8"),
            file_name=f"{safe_slug}_v{current_draft.version}.md",
            mime="text/markdown",
            use_container_width=True,
        )
    with e2:
        st.download_button(
            label="Export as Word (.docx)",
            data=docx_bytes,
            file_name=f"{safe_slug}_v{current_draft.version}.docx",
            mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            use_container_width=True,
        )
    with e3:
        st.download_button(
            label="Export as PDF (.pdf)",
            data=pdf_bytes,
            file_name=f"{safe_slug}_v{current_draft.version}.pdf",
            mime="application/pdf",
            type="primary",
            use_container_width=True,
        )
