"""Structured Research Draft Generator supporting full and per-section synthesis."""

from __future__ import annotations

import uuid
from typing import Any, Dict, List, Optional

from database.models import (
    DRAFT_SECTION_ORDER,
    Paper,
    PaperAnalysis,
    ResearchDraft,
)
from services.llm_service import LLMService
from utils.helpers import format_citation_apa
from utils.text_processing import extract_keywords_tfidf


_DRAFT_DISCLAIMER = (
    "Academic Integrity Notice: Proposed research objectives, methodology, and expected outcomes "
    "represent planned research rather than completed findings. All references below correspond "
    "strictly to real retrieved papers in LitLens; verify full-text papers before formal submission."
)


class DraftGenerator:
    """Generates editable 8-section research proposal drafts grounded in selected context."""

    def __init__(self, llm_service: Optional[LLMService] = None) -> None:
        self.llm_service = llm_service or LLMService()

    @staticmethod
    def build_references_section(papers: List[Paper]) -> str:
        """Build a verified References section strictly from real Paper records."""
        if not papers:
            return (
                "Insufficient Reference Context: No papers are currently linked to this draft. "
                "Select papers from Discover, Compare, or My Library to populate verified references."
            )
        return "\n\n".join(
            format_citation_apa(paper, index=idx) for idx, paper in enumerate(papers, start=1)
        )

    def _build_nlp_section(
        self,
        section_name: str,
        topic: str,
        papers: List[Paper],
        analyses: Dict[str, PaperAnalysis],
        gap_context: Optional[Dict[str, Any]],
        recommendation_context: Optional[Dict[str, Any]],
    ) -> str:
        """Generate a single proposal section deterministically from real research context."""
        if section_name == "References":
            return self.build_references_section(papers)

        if not papers and not recommendation_context and not gap_context:
            return (
                f"[{section_name} — Insufficient Context]\n"
                "No supporting papers, gap analysis, or recommendation context has been linked yet. "
                "Please select papers or use 'Develop This Idea' from Research Insights to populate this section."
            )

        keywords = extract_keywords_tfidf([f"{p.title}. {p.abstract}" for p in papers], top_k=6)
        kw_phrase = ", ".join(keywords[:4]) if keywords else (topic or "the target research domain")
        rec = recommendation_context or {}
        gap = gap_context or {}

        direction = rec.get("suggested_direction") or rec.get("title") or topic or f"Investigating {kw_phrase}"
        rq = rec.get("research_question") or f"How can current limitations in {kw_phrase} be systematically addressed?"
        rec_method = rec.get("possible_methodology") or (
            "Design a reproducible empirical pipeline evaluating proposed improvements against baselines "
            "identified in the selected literature."
        )
        rec_contrib = rec.get("expected_contribution") or (
            "Expected to clarify baseline trade-offs and improve methodological rigor across the selected domain."
        )
        supporting_gap = rec.get("supporting_gap") or gap.get("summary") or ""

        if section_name == "Introduction":
            paper_titles = "; ".join(f"{p.title} ({p.year or 'n.d.'})" for p in papers[:3])
            return (
                f"Research in {topic or kw_phrase} has attracted growing attention across recent academic "
                f"publications, including {paper_titles or 'the selected literature'}. "
                f"Key themes emerging from these abstracts center on {kw_phrase}.\n\n"
                f"This proposed study focuses on '{direction}'. Motivated by observations from the "
                "selected abstracts (rather than full-text inspection), this proposal outlines an "
                "organized investigation to examine open methodological and empirical questions."
            )

        if section_name == "Literature Review":
            if not papers:
                return "Insufficient Context: Link at least one selected paper to synthesize a Literature Review."
            paragraphs: List[str] = [
                "The following summary synthesizes abstract-level evidence from the selected papers:"
            ]
            for idx, p in enumerate(papers, start=1):
                analysis = analyses.get(p.id)
                obj = analysis.research_objectives if analysis else (p.abstract[:220] or "Abstract unavailable.")
                find = analysis.key_findings if analysis else "Findings not parsed from abstract."
                paragraphs.append(
                    f"[{idx}] {p.title} ({p.year or 'n.d.'}): Focuses on {obj} "
                    f"Reported abstract summary/findings: {find}"
                )
            return "\n\n".join(paragraphs)

        if section_name == "Research Problem":
            problems = [
                f"- {p.title}: {analyses[p.id].research_problem}"
                for p in papers
                if p.id in analyses and "unavailable" not in analyses[p.id].research_problem.lower()
            ]
            problem_block = "\n".join(problems[:4]) if problems else (
                f"Current abstracts in {kw_phrase} exhibit fragmented evaluation protocols and unaddressed constraints."
            )
            return (
                f"Proposed Research Question: {rq}\n\n"
                f"Context from Selected Literature:\n{problem_block}"
            )

        if section_name == "Research Gap":
            gap_lines: List[str] = []
            if supporting_gap:
                gap_lines.append(f"Primary Target Gap: {supporting_gap}")
            for key in ("methodological_gaps", "dataset_gaps", "common_limitations", "underexplored_areas"):
                for item in gap.get(key) or []:
                    if isinstance(item, dict):
                        gap_lines.append(
                            f"- [{item.get('evidence_type', 'Inferred')}] {item.get('title', '')}: {item.get('description', '')}"
                        )
            if not gap_lines:
                return (
                    "Insufficient Gap Context: Run Research Gap Analysis on selected papers to populate "
                    "specific methodological, dataset, and limitation gaps here."
                )
            return (
                "Scoped strictly to the selected subset of papers and their abstracts:\n\n"
                + "\n".join(gap_lines[:6])
            )

        if section_name == "Research Objectives":
            return (
                f"1. To systematically review and benchmark existing approaches in {kw_phrase} represented by the {len(papers)} selected studies.\n"
                f"2. To investigate the research question: {rq}\n"
                f"3. To design and evaluate a reproducible prototype/methodology addressing: {supporting_gap or direction}.\n"
                "4. To document empirical trade-offs, limitations, and boundary conditions transparently."
            )

        if section_name == "Proposed Methodology":
            return (
                f"Proposed Approach (Planned Research — Not Yet Executed):\n{rec_method}\n\n"
                "Planned Workflow:\n"
                "- Phase 1: Baseline reproduction using publicly documented datasets and metrics from the selected papers.\n"
                "- Phase 2: Implementation of the proposed improvement targeting the identified gap.\n"
                "- Phase 3: Controlled ablation and statistical comparison against selected baselines."
            )

        if section_name == "Expected Outcomes":
            return (
                "Note: The following are anticipated outcomes of the proposed study, NOT proven experimental findings:\n\n"
                f"- Expected Contribution: {rec_contrib}\n"
                f"- Anticipated Benchmark Insight: Clearer comparative evidence on {kw_phrase} under consistent evaluation splits.\n"
                "- Reproducible Artifact: Documented experimental protocol and limitation analysis suitable for academic evaluation."
            )

        return ""

    def generate_section(
        self,
        section_name: str,
        topic: str,
        papers: List[Paper],
        analyses: Dict[str, PaperAnalysis],
        gap_context: Optional[Dict[str, Any]] = None,
        recommendation_context: Optional[Dict[str, Any]] = None,
        existing_sections: Optional[Dict[str, str]] = None,
    ) -> tuple[str, str]:
        """Generate or regenerate a single section. Returns (content, generation_mode)."""
        if section_name == "References":
            return self.build_references_section(papers), "verified_metadata"

        if self.llm_service.is_configured() and (papers or recommendation_context):
            refs_text = "\n".join(
                f"[{i}] {p.title} ({p.year or 'n.d.'}) - Abstract: {(p.abstract or 'Unavailable')[:300]}"
                for i, p in enumerate(papers[:6], start=1)
            )
            prompt = (
                f"Section to write: {section_name}\n"
                f"Topic: {topic}\n"
                f"Selected Recommendation: {recommendation_context or 'None'}\n"
                f"Identified Gap Context: {gap_context or 'None'}\n"
                f"Selected Papers:\n{refs_text or 'None'}\n\n"
                "Write ONLY the requested section in clear academic prose. "
                "Do NOT invent citations, authors, DOIs, or experimental results. "
                "Clearly distinguish proposed work from completed literature."
            )
            generated = self.llm_service.generate_text(
                system_prompt="You are a rigorous academic research proposal writer.",
                user_prompt=prompt,
                temperature=0.25,
            )
            if generated:
                return generated, "llm"

        content = self._build_nlp_section(
            section_name=section_name,
            topic=topic,
            papers=papers,
            analyses=analyses,
            gap_context=gap_context,
            recommendation_context=recommendation_context,
        )
        return content, "nlp_fallback"

    def generate_complete_draft(
        self,
        title: str,
        topic: str,
        papers: List[Paper],
        analyses: Dict[str, PaperAnalysis],
        gap_context: Optional[Dict[str, Any]] = None,
        recommendation_context: Optional[Dict[str, Any]] = None,
        draft_key: Optional[str] = None,
    ) -> ResearchDraft:
        """Mode A: Generate all 8 structured draft sections together."""
        sections: Dict[str, str] = {}
        modes_used = set()

        for section_name in DRAFT_SECTION_ORDER:
            content, mode = self.generate_section(
                section_name=section_name,
                topic=topic,
                papers=papers,
                analyses=analyses,
                gap_context=gap_context,
                recommendation_context=recommendation_context,
                existing_sections=sections,
            )
            sections[section_name] = content
            if mode != "verified_metadata":
                modes_used.add(mode)

        overall_mode = "llm" if "llm" in modes_used else "nlp_fallback"
        mode_note = (
            f"Generated with {self.llm_service.provider_label()}."
            if overall_mode == "llm"
            else "Generated with local NLP template & abstract synthesis (no LLM API key configured)."
        )

        return ResearchDraft(
            draft_key=draft_key or f"draft-{uuid.uuid4().hex[:10]}",
            version=1,
            title=title.strip() or f"Research Proposal: {topic or 'Literature Study'}",
            topic=topic.strip(),
            source_paper_ids=[p.id for p in papers],
            sections=sections,
            generation_mode=overall_mode,
            disclaimer=f"{_DRAFT_DISCLAIMER} {mode_note}",
            gap_context=gap_context,
            recommendation_context=recommendation_context,
        )
