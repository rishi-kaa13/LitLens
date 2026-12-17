"""Research Discovery Agent coordinating multi-API retrieval, deduplication, and ranking."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from typing import Callable, Dict, List, Optional, Tuple

from database.models import DiscoveryResult, Paper, TopicOverview
from services.arxiv_service import ArxivService
from services.crossref_service import CrossrefService
from services.llm_service import LLMService
from services.semantic_scholar import SemanticScholarService
from utils.ranking import SemanticRanker, deduplicate_papers
from utils.text_processing import (
    extract_keywords_tfidf,
    split_sentences,
    suggest_related_topics,
)


class DiscoveryAgent:
    """Retrieves, deduplicates, ranks, and summarizes academic papers for a topic."""

    def __init__(
        self,
        s2_service: Optional[SemanticScholarService] = None,
        arxiv_service: Optional[ArxivService] = None,
        crossref_service: Optional[CrossrefService] = None,
        ranker: Optional[SemanticRanker] = None,
        llm_service: Optional[LLMService] = None,
    ) -> None:
        self.s2_service = s2_service or SemanticScholarService()
        self.arxiv_service = arxiv_service or ArxivService()
        self.crossref_service = crossref_service or CrossrefService()
        self.ranker = ranker or SemanticRanker()
        self.llm_service = llm_service or LLMService()

    def _build_topic_overview_nlp(
        self,
        query: str,
        papers: List[Paper],
        keywords: List[str],
    ) -> TopicOverview:
        """Synthesize an honest, corpus-grounded topic overview using local NLP."""
        abstract_texts = [p.abstract for p in papers if p.abstract]
        years = sorted(p.year for p in papers if p.year)
        year_span = f"{years[0]}–{years[-1]}" if len(years) >= 2 else (str(years[0]) if years else "various years")

        all_sentences: List[str] = []
        challenge_sentences: List[str] = []
        application_sentences: List[str] = []

        for paper in papers[:12]:
            for sent in split_sentences(paper.abstract):
                all_sentences.append(sent)
                lowered = sent.lower()
                if any(c in lowered for c in ("challenge", "limitation", "problem", "difficult", "costly", "gap")):
                    challenge_sentences.append(sent)
                if any(a in lowered for a in ("application", "clinical", "real-world", "benchmark", "detection", "diagnosis", "system", "task")):
                    application_sentences.append(sent)

        background = (
            f"Based on {len(papers)} deduplicated academic records retrieved for '{query}' "
            f"(spanning {year_span}), current literature investigates methods and evaluations "
            f"centered around {', '.join(keywords[:5]) if keywords else query}. "
        )
        if all_sentences:
            background += all_sentences[0]

        areas = sorted(
            {f for p in papers for f in (p.fields or []) if f}
        )[:6]
        if not areas:
            areas = [kw.title() for kw in keywords[:5]] or [query]

        concepts = keywords[:8] if keywords else [query]

        applications = application_sentences[:3]
        if not applications:
            applications = [
                f"Applied tasks referenced in retrieved abstracts involving {kw}."
                for kw in keywords[:3]
            ] or ["Specific downstream applications were not explicitly detailed in the retrieved abstracts."]

        challenges = challenge_sentences[:3]
        if not challenges:
            challenges = [
                "Limited abstract-level detail regarding generalization, dataset bias, and deployment constraints across the retrieved sample."
            ]

        return TopicOverview(
            topic=query,
            background=background,
            main_research_areas=areas,
            important_concepts=concepts,
            major_applications=applications,
            general_challenges=challenges,
            generation_mode="nlp_fallback",
            limitation_note=(
                "Generated using local TF-IDF keyword extraction and extractive sentence synthesis "
                "(no LLM API key configured). Overview reflects only the retrieved abstracts and metadata."
            ),
        )

    def _build_topic_overview(
        self,
        query: str,
        papers: List[Paper],
        keywords: List[str],
    ) -> TopicOverview:
        """Generate a topic overview via optional LLM or fall back to local NLP."""
        if not papers:
            return TopicOverview(
                topic=query,
                background="No academic records were retrieved for this query.",
                main_research_areas=[],
                important_concepts=[],
                major_applications=[],
                general_challenges=[],
                generation_mode="nlp_fallback",
                limitation_note="No papers were returned by the academic APIs for this query.",
            )

        if self.llm_service.is_configured():
            snippets = "\n".join(
                f"- {p.title} ({p.year or 'n.d.'}): {(p.abstract or 'No abstract')[:360]}"
                for p in papers[:8]
            )
            payload = self.llm_service.generate_json(
                system_prompt=(
                    "You are an academic research assistant. Summarize the research topic strictly "
                    "using the provided retrieved paper titles and abstracts. Do not invent citations or facts."
                ),
                user_prompt=(
                    f"Topic: {query}\nExtracted keywords: {', '.join(keywords)}\n"
                    f"Retrieved papers:\n{snippets}\n\n"
                    "Return JSON with keys: background (string), main_research_areas (list of 3-5 strings), "
                    "important_concepts (list of 4-6 strings), major_applications (list of 3-4 strings), "
                    "general_challenges (list of 3-4 strings)."
                ),
            )
            if payload and payload.get("background"):
                return TopicOverview(
                    topic=query,
                    background=str(payload.get("background", "")).strip(),
                    main_research_areas=[str(x) for x in (payload.get("main_research_areas") or [])],
                    important_concepts=[str(x) for x in (payload.get("important_concepts") or [])],
                    major_applications=[str(x) for x in (payload.get("major_applications") or [])],
                    general_challenges=[str(x) for x in (payload.get("general_challenges") or [])],
                    generation_mode="llm",
                    limitation_note=(
                        f"Synthesized using {self.llm_service.provider_label()} strictly from retrieved abstracts and metadata."
                    ),
                )

        return self._build_topic_overview_nlp(query, papers, keywords)

    def discover(
        self,
        query: str,
        limit_per_source: int = 10,
        sources: Optional[List[str]] = None,
        progress_cb: Optional[Callable[[str, float], None]] = None,
    ) -> DiscoveryResult:
        """Query selected academic APIs, deduplicate, rank, and synthesize overview."""
        cleaned_query = (query or "").strip()
        if not cleaned_query:
            raise ValueError("Please enter a non-empty research topic query.")

        active_sources = sources or ["Semantic Scholar", "arXiv", "Crossref"]
        api_statuses: Dict[str, str] = {}
        raw_papers: List[Paper] = []

        if progress_cb:
            progress_cb("Querying academic APIs (Semantic Scholar, arXiv, Crossref)...", 0.2)

        tasks: Dict[str, Callable[[], Tuple[List[Paper], str]]] = {}
        if "Semantic Scholar" in active_sources:
            tasks["Semantic Scholar"] = lambda: self.s2_service.search_papers(cleaned_query, limit=limit_per_source)
        if "arXiv" in active_sources:
            tasks["arXiv"] = lambda: self.arxiv_service.search_papers(cleaned_query, limit=limit_per_source)
        if "Crossref" in active_sources:
            tasks["Crossref"] = lambda: self.crossref_service.search_papers(cleaned_query, limit=limit_per_source)

        with ThreadPoolExecutor(max_workers=max(1, len(tasks))) as pool:
            futures = {name: pool.submit(fn) for name, fn in tasks.items()}
            for name, future in futures.items():
                try:
                    found, status = future.result(timeout=25)
                    api_statuses[name] = status
                    raw_papers.extend(found)
                except Exception as exc:
                    api_statuses[name] = f"Unavailable ({type(exc).__name__})"

        if progress_cb:
            progress_cb("Deduplicating and ranking retrieved papers...", 0.55)

        deduped = deduplicate_papers(raw_papers)
        ranked = self.ranker.rank_papers(cleaned_query, deduped)

        if progress_cb:
            progress_cb("Extracting keywords and generating topic overview...", 0.8)

        corpus_texts = [f"{p.title}. {p.abstract}" for p in ranked]
        keywords = extract_keywords_tfidf(corpus_texts, top_k=12)
        related_topics = suggest_related_topics(cleaned_query, ranked, keywords, limit=8)
        overview = self._build_topic_overview(cleaned_query, ranked, keywords)

        if progress_cb:
            progress_cb("Discovery complete.", 1.0)

        return DiscoveryResult(
            query=cleaned_query,
            papers=ranked,
            topic_overview=overview,
            keywords=keywords,
            related_topics=related_topics,
            api_statuses=api_statuses,
            deduplicated_count=len(ranked),
            raw_count=len(raw_papers),
            from_cache=False,
        )
