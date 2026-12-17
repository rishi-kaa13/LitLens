"""Paper Analysis Agent for structured abstract-grounded dissection."""

from __future__ import annotations

from typing import Dict

from database.models import Paper, PaperAnalysis
from services.llm_service import LLMService
from utils.text_processing import clean_abstract, extract_author_reported_segments, extract_keywords_tfidf


_ABSTRACT_DISCLAIMER = (
    "Abstract-Only Analysis Notice: This structured analysis is derived strictly from the "
    "paper's publicly available abstract and bibliographic metadata. LitLens does not access, "
    "download, or read full-text PDFs; omitted details are marked as unavailable rather than inferred."
)

_SLOTS = (
    "research_problem",
    "research_objectives",
    "methodology",
    "dataset",
    "key_findings",
    "limitations",
    "future_scope",
)


class AnalysisAgent:
    """Produces structured 7-part analyses distinguishing author evidence from interpretation."""

    def __init__(self, llm_service: Optional[LLMService] = None) -> None:
        self.llm_service = llm_service or LLMService()

    @staticmethod
    def _nlp_interpret_slot(slot: str, paper: Paper, author_text: str | None, keywords: list[str]) -> str:
        """Create an honest heuristic interpretation when no LLM is configured."""
        if not author_text:
            return (
                f"Unavailable in the provided abstract. No explicit {slot.replace('_', ' ')} "
                "cues were detected; consult the original publication link for full-text details."
            )

        kw_hint = ", ".join(keywords[:4]) if keywords else "domain-specific techniques"
        if slot == "research_problem":
            return f"NLP Interpretation: The study motivates its work around challenges involving {kw_hint}, as framed in the extracted abstract statement."
        if slot == "research_objectives":
            return f"NLP Interpretation: The primary stated aim centers on advancing or evaluating {kw_hint}."
        if slot == "methodology":
            return f"NLP Interpretation: The abstract indicates an approach grounded in {kw_hint}; exact hyperparameters and architectural details require inspecting the full paper."
        if slot == "dataset":
            return "NLP Interpretation: Evaluation datasets/benchmarks referenced in the abstract are noted above; split sizes and preprocessing protocols are not fully specified in the abstract."
        if slot == "key_findings":
            return "NLP Interpretation: Reported outcomes reflect summary claims in the abstract; full ablation tables and statistical significance require the full publication."
        if slot == "limitations":
            return "NLP Interpretation: Stated constraints highlight boundary conditions or trade-offs acknowledged by the authors in the abstract."
        return "NLP Interpretation: Suggested extensions point toward follow-up directions noted by the authors; broader implications remain subject to full-text verification."

    def analyze_paper(self, paper: Paper) -> PaperAnalysis:
        """Analyze a single paper strictly from its abstract and metadata."""
        abstract = clean_abstract(paper.abstract)
        if not abstract or len(abstract) < 25:
            return PaperAnalysis(
                paper_id=paper.id,
                paper_title=paper.title,
                research_problem="Unavailable: No abstract was provided by the upstream academic API.",
                research_objectives="Unavailable: No abstract was provided by the upstream academic API.",
                methodology="Unavailable: No abstract was provided by the upstream academic API.",
                dataset="Unavailable: No abstract was provided by the upstream academic API.",
                key_findings="Unavailable: No abstract was provided by the upstream academic API.",
                limitations="Unavailable: No abstract was provided by the upstream academic API.",
                future_scope="Unavailable: No abstract was provided by the upstream academic API.",
                author_reported={s: "Unavailable (abstract missing from API metadata)." for s in _SLOTS},
                ai_interpretation={s: "Cannot interpret without an abstract." for s in _SLOTS},
                generation_mode="unavailable",
                disclaimer=_ABSTRACT_DISCLAIMER,
                status="failed",
                error_message=(
                    "This paper record does not include an abstract from the source API, "
                    "so an evidence-based analysis cannot be generated. Open the original academic link instead."
                ),
            )

        extracted = extract_author_reported_segments(abstract)
        keywords = extract_keywords_tfidf([f"{paper.title}. {abstract}"], top_k=6)

        author_reported: Dict[str, str] = {}
        for slot in _SLOTS:
            val = extracted.get(slot)
            author_reported[slot] = (
                val
                if val
                else f"Not explicitly stated in the abstract ({slot.replace('_', ' ')})."
            )

        # Try optional LLM first for richer synthesis while still preserving strict abstract grounding
        if self.llm_service.is_configured():
            payload = self.llm_service.generate_json(
                system_prompt=(
                    "You are a rigorous academic paper analyst. Analyze ONLY the supplied abstract and metadata. "
                    "NEVER invent datasets, metrics, or experimental results. If a field is not mentioned in the abstract, "
                    "state 'Unavailable in the abstract'. Clearly separate author-reported facts from interpretation."
                ),
                user_prompt=(
                    f"Title: {paper.title}\nYear: {paper.year or 'Unavailable'}\n"
                    f"Venue: {paper.venue or 'Unavailable'}\nAbstract: {abstract}\n\n"
                    "Return JSON with keys: research_problem, research_objectives, methodology, dataset, "
                    "key_findings, limitations, future_scope, ai_interpretation (object mapping the same 7 keys to concise interpretive notes)."
                ),
            )
            if payload and payload.get("research_problem"):
                ai_interp_raw = payload.get("ai_interpretation") or {}
                ai_interpretation = {
                    slot: str(ai_interp_raw.get(slot) or "Interpretation unavailable.").strip()
                    for slot in _SLOTS
                }
                return PaperAnalysis(
                    paper_id=paper.id,
                    paper_title=paper.title,
                    research_problem=str(payload.get("research_problem", "Unavailable in abstract.")).strip(),
                    research_objectives=str(payload.get("research_objectives", "Unavailable in abstract.")).strip(),
                    methodology=str(payload.get("methodology", "Unavailable in abstract.")).strip(),
                    dataset=str(payload.get("dataset", "Unavailable in abstract.")).strip(),
                    key_findings=str(payload.get("key_findings", "Unavailable in abstract.")).strip(),
                    limitations=str(payload.get("limitations", "Unavailable in abstract.")).strip(),
                    future_scope=str(payload.get("future_scope", "Unavailable in abstract.")).strip(),
                    author_reported=author_reported,
                    ai_interpretation=ai_interpretation,
                    generation_mode="llm",
                    disclaimer=f"{_ABSTRACT_DISCLAIMER} Synthesis via {self.llm_service.provider_label()}.",
                    status="success",
                )

        # Deterministic local NLP fallback
        ai_interpretation = {
            slot: self._nlp_interpret_slot(slot, paper, extracted.get(slot), keywords)
            for slot in _SLOTS
        }

        return PaperAnalysis(
            paper_id=paper.id,
            paper_title=paper.title,
            research_problem=author_reported["research_problem"],
            research_objectives=author_reported["research_objectives"],
            methodology=author_reported["methodology"],
            dataset=author_reported["dataset"],
            key_findings=author_reported["key_findings"],
            limitations=author_reported["limitations"],
            future_scope=author_reported["future_scope"],
            author_reported=author_reported,
            ai_interpretation=ai_interpretation,
            generation_mode="nlp_fallback",
            disclaimer=(
                f"{_ABSTRACT_DISCLAIMER} Generated using local NLP cue-extraction and TF-IDF interpretation "
                "(no LLM API key configured)."
            ),
            status="success",
        )
