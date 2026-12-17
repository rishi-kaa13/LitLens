"""Semantic Scholar Graph & Recommendations API integration for LitLens."""

from __future__ import annotations

import os
import time
from typing import Any, Dict, List, Optional, Tuple

import requests

from database.models import Paper
from utils.helpers import build_academic_url, build_canonical_paper_id, normalize_arxiv_id, normalize_doi, normalize_title
from utils.text_processing import clean_abstract


class SemanticScholarService:
    """Client for the public Semantic Scholar Academic Graph API."""

    BASE_URL = "https://api.semanticscholar.org/graph/v1"
    RECOMMENDATIONS_URL = "https://api.semanticscholar.org/recommendations/v1/papers/forpaper"
    SEARCH_FIELDS = (
        "paperId,title,abstract,year,authors,venue,externalIds,"
        "citationCount,referenceCount,url,fieldsOfStudy"
    )

    def __init__(self, timeout: int = 15) -> None:
        self.timeout = timeout
        self.api_key = os.getenv("SEMANTIC_SCHOLAR_API_KEY", "").strip()

    def _headers(self) -> Dict[str, str]:
        headers = {
            "User-Agent": "LitLens-Academic-Assistant/1.0",
            "Accept": "application/json",
        }
        api_key = os.getenv("SEMANTIC_SCHOLAR_API_KEY", self.api_key).strip()
        if api_key:
            headers["x-api-key"] = api_key
        return headers

    def _request_json(
        self, url: str, params: Optional[Dict[str, Any]] = None, retries: int = 2
    ) -> Tuple[Optional[Dict[str, Any]], str]:
        """Perform a GET request with polite rate-limit handling."""
        last_status = "OK"
        for attempt in range(retries + 1):
            try:
                resp = requests.get(
                    url,
                    params=params,
                    headers=self._headers(),
                    timeout=self.timeout,
                )
                if resp.status_code == 200:
                    return resp.json(), "OK"
                if resp.status_code == 429:
                    last_status = (
                        "Rate-limited (HTTP 429): Semantic Scholar public quota exceeded; "
                        "set SEMANTIC_SCHOLAR_API_KEY in .env or wait before retrying"
                    )
                    if attempt < retries:
                        retry_after = resp.headers.get("Retry-After")
                        try:
                            delay = min(5.0, float(retry_after)) if retry_after else 1.5 * (attempt + 1)
                        except ValueError:
                            delay = 1.5 * (attempt + 1)
                        time.sleep(delay)
                        continue
                    return None, last_status
                if resp.status_code == 404:
                    return None, "Not found (HTTP 404)"
                last_status = f"HTTP {resp.status_code}: {resp.text[:120].strip()}"
                return None, last_status
            except requests.Timeout:
                last_status = "Request timed out"
            except requests.RequestException as exc:
                last_status = f"Network error: {type(exc).__name__}"
                break
        return None, last_status

    @classmethod
    def _parse_paper(cls, raw: Dict[str, Any], source_label: str = "Semantic Scholar") -> Optional[Paper]:
        title = (raw.get("title") or "").strip()
        if not title:
            return None

        ext_ids = raw.get("externalIds") or {}
        doi = normalize_doi(ext_ids.get("DOI"))
        arxiv_id = normalize_arxiv_id(ext_ids.get("ArXiv"))
        s2_id = (raw.get("paperId") or "").strip() or None
        authors = [
            a.get("name", "").strip()
            for a in (raw.get("authors") or [])
            if a and a.get("name")
        ]
        fields = [str(f).strip() for f in (raw.get("fieldsOfStudy") or []) if f]
        url = build_academic_url(doi=doi, arxiv_id=arxiv_id, fallback_url=raw.get("url"))

        return Paper(
            id=build_canonical_paper_id(doi=doi, arxiv_id=arxiv_id, semantic_scholar_id=s2_id, title=title),
            title=title,
            normalized_title=normalize_title(title),
            authors=authors,
            year=raw.get("year"),
            abstract=clean_abstract(raw.get("abstract")),
            venue=(raw.get("venue") or "").strip() or None,
            doi=doi,
            arxiv_id=arxiv_id,
            semantic_scholar_id=s2_id,
            citation_count=raw.get("citationCount"),
            reference_count=raw.get("referenceCount"),
            source=source_label,
            url=url,
            fields=fields,
        )

    def search_papers(self, query: str, limit: int = 12) -> Tuple[List[Paper], str]:
        """Search papers on Semantic Scholar by topic query."""
        if not query or not query.strip():
            return [], "Empty query"

        data, status = self._request_json(
            f"{self.BASE_URL}/paper/search",
            params={
                "query": query.strip(),
                "limit": max(1, min(limit, 50)),
                "fields": self.SEARCH_FIELDS,
            },
        )
        if not data:
            return [], status

        papers: List[Paper] = []
        for item in data.get("data") or []:
            parsed = self._parse_paper(item)
            if parsed:
                papers.append(parsed)
        return papers, f"OK ({len(papers)} retrieved)"

    def resolve_paper_identifier(self, paper: Paper) -> Optional[str]:
        """Return the best identifier accepted by the Semantic Scholar Graph API."""
        if paper.semantic_scholar_id:
            return paper.semantic_scholar_id
        if paper.doi:
            return f"DOI:{paper.doi}"
        if paper.arxiv_id:
            return f"ARXIV:{paper.arxiv_id}"
        return None

    def get_citation_details(
        self, paper: Paper, limit: int = 10
    ) -> Dict[str, Any]:
        """Fetch live citation counts, citing papers, references, and recommendations."""
        identifier = self.resolve_paper_identifier(paper)
        if not identifier:
            return {
                "available": False,
                "status": "No Semantic Scholar ID, DOI, or arXiv ID available for lookup.",
                "citation_count": paper.citation_count,
                "reference_count": paper.reference_count,
                "influential_citation_count": None,
                "citing_papers": [],
                "references": [],
                "related_papers": [],
            }

        detail_fields = (
            "paperId,title,year,citationCount,referenceCount,influentialCitationCount,"
            "url,externalIds,venue,authors"
        )
        detail_data, detail_status = self._request_json(
            f"{self.BASE_URL}/paper/{identifier}",
            params={"fields": detail_fields},
        )
        if not detail_data:
            return {
                "available": False,
                "status": f"Semantic Scholar lookup unavailable ({detail_status}).",
                "citation_count": paper.citation_count,
                "reference_count": paper.reference_count,
                "influential_citation_count": None,
                "citing_papers": [],
                "references": [],
                "related_papers": [],
            }

        s2_id = detail_data.get("paperId") or identifier
        sub_fields = "paperId,title,year,authors,venue,externalIds,citationCount,url"

        citing_data, _ = self._request_json(
            f"{self.BASE_URL}/paper/{s2_id}/citations",
            params={"fields": sub_fields, "limit": limit},
        )
        citing_papers: List[Paper] = []
        if citing_data:
            for item in citing_data.get("data") or []:
                inner = item.get("citingPaper")
                if inner:
                    parsed = self._parse_paper(inner)
                    if parsed:
                        citing_papers.append(parsed)

        ref_data, _ = self._request_json(
            f"{self.BASE_URL}/paper/{s2_id}/references",
            params={"fields": sub_fields, "limit": limit},
        )
        references: List[Paper] = []
        if ref_data:
            for item in ref_data.get("data") or []:
                inner = item.get("citedPaper")
                if inner:
                    parsed = self._parse_paper(inner)
                    if parsed:
                        references.append(parsed)

        rec_data, _ = self._request_json(
            f"{self.RECOMMENDATIONS_URL}/{s2_id}",
            params={"fields": sub_fields, "limit": limit},
        )
        related_papers: List[Paper] = []
        if rec_data:
            for item in rec_data.get("recommendedPapers") or []:
                parsed = self._parse_paper(item)
                if parsed:
                    related_papers.append(parsed)

        return {
            "available": True,
            "status": "OK",
            "citation_count": detail_data.get("citationCount", paper.citation_count),
            "reference_count": detail_data.get("referenceCount", paper.reference_count),
            "influential_citation_count": detail_data.get("influentialCitationCount"),
            "citing_papers": citing_papers,
            "references": references,
            "related_papers": related_papers,
        }
