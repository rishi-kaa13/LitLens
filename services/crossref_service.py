"""Crossref REST API integration for publication metadata and DOIs."""

from __future__ import annotations

import os
from typing import Any, Dict, List, Optional, Tuple

import requests

from database.models import Paper
from utils.helpers import build_academic_url, build_canonical_paper_id, normalize_doi, normalize_title
from utils.text_processing import clean_abstract


class CrossrefService:
    """Client for the public Crossref Works API."""

    BASE_URL = "https://api.crossref.org/works"

    def __init__(self, timeout: int = 15) -> None:
        self.timeout = timeout
        self.mailto = os.getenv("CROSSREF_MAILTO", "").strip()

    def _headers(self) -> Dict[str, str]:
        agent = "LitLens-Academic-Assistant/1.0"
        if self.mailto:
            agent = f"{agent} (mailto:{self.mailto})"
        return {"User-Agent": agent, "Accept": "application/json"}

    @staticmethod
    def _extract_year(item: Dict[str, Any]) -> Optional[int]:
        for key in ("published-print", "published-online", "issued", "created"):
            part = (item.get(key) or {}).get("date-parts")
            if part and isinstance(part, list) and part[0] and isinstance(part[0], list):
                try:
                    return int(part[0][0])
                except (ValueError, TypeError):
                    continue
        return None

    @classmethod
    def _parse_work(cls, item: Dict[str, Any]) -> Optional[Paper]:
        titles = item.get("title") or []
        title = " ".join(str(titles[0]).split()) if titles else ""
        if not title:
            return None

        doi = normalize_doi(item.get("DOI"))
        authors: List[str] = []
        for a in item.get("author") or []:
            given = (a.get("given") or "").strip()
            family = (a.get("family") or "").strip()
            full = f"{given} {family}".strip() or (a.get("name") or "").strip()
            if full:
                authors.append(full)

        container = item.get("container-title") or []
        venue = str(container[0]).strip() if container else None
        abstract = clean_abstract(item.get("abstract"))
        fields = [str(s).strip() for s in (item.get("subject") or []) if s]
        url = build_academic_url(doi=doi, fallback_url=item.get("URL"))

        return Paper(
            id=build_canonical_paper_id(doi=doi, title=title),
            title=title,
            normalized_title=normalize_title(title),
            authors=authors,
            year=cls._extract_year(item),
            abstract=abstract,
            venue=venue,
            doi=doi,
            citation_count=item.get("is-referenced-by-count"),
            reference_count=item.get("references-count"),
            source="Crossref",
            url=url,
            fields=fields,
        )

    def search_papers(self, query: str, limit: int = 12) -> Tuple[List[Paper], str]:
        """Search Crossref works by bibliographic query."""
        cleaned_query = (query or "").strip()
        if not cleaned_query:
            return [], "Empty query"

        try:
            resp = requests.get(
                self.BASE_URL,
                params={
                    "query": cleaned_query,
                    "rows": max(1, min(limit, 40)),
                    "select": (
                        "DOI,title,author,abstract,published-print,published-online,"
                        "issued,container-title,is-referenced-by-count,references-count,"
                        "URL,subject"
                    ),
                },
                headers=self._headers(),
                timeout=self.timeout,
            )
            if resp.status_code != 200:
                return [], f"HTTP {resp.status_code}"
            payload = resp.json()
        except requests.Timeout:
            return [], "Request timed out"
        except requests.RequestException as exc:
            return [], f"Network error: {type(exc).__name__}"
        except ValueError:
            return [], "Invalid JSON response"

        items = (payload.get("message") or {}).get("items") or []
        papers: List[Paper] = []
        for item in items:
            parsed = self._parse_work(item)
            if parsed:
                papers.append(parsed)
        return papers, f"OK ({len(papers)} retrieved)"

    def lookup_doi(self, doi: str) -> Dict[str, Any]:
        """Retrieve citation count and reference list metadata for a specific DOI."""
        norm_doi = normalize_doi(doi)
        if not norm_doi:
            return {"available": False, "status": "No DOI provided."}

        try:
            resp = requests.get(
                f"{self.BASE_URL}/{norm_doi}",
                headers=self._headers(),
                timeout=self.timeout,
            )
            if resp.status_code != 200:
                return {"available": False, "status": f"HTTP {resp.status_code}"}
            msg = resp.json().get("message") or {}
        except requests.RequestException as exc:
            return {"available": False, "status": f"Network error: {type(exc).__name__}"}
        except ValueError:
            return {"available": False, "status": "Invalid JSON response"}

        raw_refs = msg.get("reference") or []
        parsed_refs: List[Dict[str, Optional[str]]] = []
        for ref in raw_refs[:15]:
            ref_doi = normalize_doi(ref.get("DOI"))
            parsed_refs.append(
                {
                    "title": ref.get("article-title") or ref.get("volume-title") or ref.get("unstructured") or "Untitled Reference",
                    "author": ref.get("author"),
                    "year": ref.get("year"),
                    "doi": ref_doi,
                    "url": f"https://doi.org/{ref_doi}" if ref_doi else None,
                }
            )

        return {
            "available": True,
            "status": "OK",
            "citation_count": msg.get("is-referenced-by-count"),
            "reference_count": msg.get("references-count"),
            "references": parsed_refs,
        }
