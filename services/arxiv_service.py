"""arXiv Atom API integration for LitLens (metadata and abstract links only)."""

from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from typing import List, Optional, Tuple

import requests

from database.models import Paper
from utils.helpers import build_academic_url, build_canonical_paper_id, normalize_arxiv_id, normalize_doi, normalize_title
from utils.text_processing import clean_abstract


_ATOM_NS = {
    "atom": "http://www.w3.org/2005/Atom",
    "arxiv": "http://arxiv.org/schemas/atom",
}


class ArxivService:
    """Client for the public arXiv Export API."""

    BASE_URL = "https://export.arxiv.org/api/query"

    def __init__(self, timeout: int = 15) -> None:
        self.timeout = timeout

    _QUERY_STOPWORDS = {
        "a",
        "an",
        "and",
        "by",
        "for",
        "from",
        "in",
        "into",
        "of",
        "on",
        "or",
        "the",
        "to",
        "using",
        "via",
        "with",
    }

    @classmethod
    def _build_arxiv_search_query(cls, query: str) -> str:
        """Build an arXiv boolean query so all meaningful terms must match."""
        tokens = re.findall(r"[A-Za-z0-9\-]+", query.strip())
        meaningful = [t for t in tokens if t.lower() not in cls._QUERY_STOPWORDS]
        terms = meaningful or tokens
        if not terms:
            return f"all:{query.strip()}"
        return " AND ".join(f"all:{term}" for term in terms)

    def search_papers(self, query: str, limit: int = 12) -> Tuple[List[Paper], str]:
        """Search arXiv preprints using title/abstract matching."""
        cleaned_query = (query or "").strip()
        if not cleaned_query:
            return [], "Empty query"

        arxiv_query = self._build_arxiv_search_query(cleaned_query)

        try:
            resp = requests.get(
                self.BASE_URL,
                params={
                    "search_query": arxiv_query,
                    "start": 0,
                    "max_results": max(1, min(limit, 50)),
                    "sortBy": "relevance",
                    "sortOrder": "descending",
                },
                headers={"User-Agent": "LitLens-Academic-Assistant/1.0"},
                timeout=self.timeout,
            )
            if resp.status_code != 200:
                return [], f"HTTP {resp.status_code}"
        except requests.Timeout:
            return [], "Request timed out"
        except requests.RequestException as exc:
            return [], f"Network error: {type(exc).__name__}"

        try:
            root = ET.fromstring(resp.text)
        except ET.ParseError:
            return [], "XML parse error"

        papers: List[Paper] = []
        for entry in root.findall("atom:entry", _ATOM_NS):
            title_el = entry.find("atom:title", _ATOM_NS)
            title = " ".join((title_el.text or "").split()) if title_el is not None else ""
            if not title or title.lower() == "error":
                continue

            id_el = entry.find("atom:id", _ATOM_NS)
            raw_id = (id_el.text or "").strip() if id_el is not None else ""
            arxiv_id = normalize_arxiv_id(raw_id)

            doi_el = entry.find("arxiv:doi", _ATOM_NS)
            doi = normalize_doi(doi_el.text if doi_el is not None else None)

            summary_el = entry.find("atom:summary", _ATOM_NS)
            abstract = clean_abstract(summary_el.text if summary_el is not None else "")

            published_el = entry.find("atom:published", _ATOM_NS)
            year: Optional[int] = None
            if published_el is not None and published_el.text:
                try:
                    year = int(published_el.text[:4])
                except ValueError:
                    year = None

            authors: List[str] = []
            for author_el in entry.findall("atom:author", _ATOM_NS):
                name_el = author_el.find("atom:name", _ATOM_NS)
                if name_el is not None and name_el.text:
                    authors.append(name_el.text.strip())

            fields: List[str] = []
            for cat_el in entry.findall("atom:category", _ATOM_NS):
                term = cat_el.attrib.get("term")
                if term:
                    fields.append(term.strip())

            journal_ref_el = entry.find("arxiv:journal_ref", _ATOM_NS)
            venue = (
                " ".join((journal_ref_el.text or "").split())
                if journal_ref_el is not None and journal_ref_el.text
                else "arXiv Preprint"
            )

            # Strictly use the HTML abstract page or DOI link, never PDF endpoints.
            abs_url = build_academic_url(
                doi=doi,
                arxiv_id=arxiv_id,
                fallback_url=f"https://arxiv.org/abs/{arxiv_id}" if arxiv_id else "",
            )

            papers.append(
                Paper(
                    id=build_canonical_paper_id(doi=doi, arxiv_id=arxiv_id, title=title),
                    title=title,
                    normalized_title=normalize_title(title),
                    authors=authors,
                    year=year,
                    abstract=abstract,
                    venue=venue,
                    doi=doi,
                    arxiv_id=arxiv_id,
                    citation_count=None,
                    reference_count=None,
                    source="arXiv",
                    url=abs_url,
                    fields=fields,
                )
            )

        return papers, f"OK ({len(papers)} retrieved)"
