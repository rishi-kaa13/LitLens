"""Tests for DOCX/PDF/Markdown export and academic API parsers."""

from __future__ import annotations

import io
import zipfile

from unittest.mock import MagicMock, patch

from docx import Document

from database.models import DRAFT_SECTION_ORDER, ResearchDraft
from services.arxiv_service import ArxivService
from services.crossref_service import CrossrefService
from services.export_service import ExportService
from services.semantic_scholar import SemanticScholarService


def test_export_markdown_docx_and_pdf_with_special_chars() -> None:
    sections = {
        sec: f"Sample content for {sec} with special characters: A & B < C > D."
        for sec in DRAFT_SECTION_ORDER
    }
    draft = ResearchDraft(
        draft_key="draft-export",
        version=2,
        title="LitLens & Academic Synthesis <Test>",
        topic="Information Retrieval",
        source_paper_ids=[],
        sections=sections,
        generation_mode="nlp_fallback",
        disclaimer="Proposed research notice & disclosure.",
    )

    md = ExportService.export_markdown(draft)
    assert "# LitLens & Academic Synthesis <Test>" in md
    assert "## Proposed Methodology" in md

    docx_bytes = ExportService.export_docx(draft)
    assert zipfile.is_zipfile(io.BytesIO(docx_bytes))
    loaded_doc = Document(io.BytesIO(docx_bytes))
    full_text = "\n".join(p.text for p in loaded_doc.paragraphs)
    assert "LitLens & Academic Synthesis <Test>" in full_text
    assert "Literature Review" in full_text

    pdf_bytes = ExportService.export_pdf(draft)
    assert pdf_bytes.startswith(b"%PDF-")
    assert len(pdf_bytes) > 1000


def test_api_parsers_handle_real_payload_shapes() -> None:
    s2_raw = {
        "paperId": "abc123",
        "title": "Attention Is All You Need",
        "abstract": "The dominant sequence transduction models...",
        "year": 2017,
        "authors": [{"name": "Ashish Vaswani"}],
        "venue": "NeurIPS",
        "externalIds": {"DOI": "10.5555/3295222.3295349", "ArXiv": "1706.03762"},
        "citationCount": 100000,
        "referenceCount": 40,
        "url": "https://www.semanticscholar.org/paper/abc123",
        "fieldsOfStudy": ["Computer Science"],
    }
    s2_paper = SemanticScholarService._parse_paper(s2_raw)
    assert s2_paper is not None
    assert s2_paper.arxiv_id == "1706.03762"
    assert s2_paper.doi == "10.5555/3295222.3295349"
    assert s2_paper.url == "https://doi.org/10.5555/3295222.3295349"

    cr_raw = {
        "DOI": "10.1000/test-cr",
        "title": ["Crossref Sample Title"],
        "author": [{"given": "Jane", "family": "Doe"}],
        "abstract": "<jats:p>Sample Crossref abstract.</jats:p>",
        "published-print": {"date-parts": [[2022, 5]]},
        "container-title": ["IEEE Access"],
        "is-referenced-by-count": 7,
        "references-count": 21,
        "subject": ["Artificial Intelligence"],
    }
    cr_paper = CrossrefService._parse_work(cr_raw)
    assert cr_paper is not None
    assert cr_paper.year == 2022
    assert cr_paper.abstract == "Sample Crossref abstract."
    assert cr_paper.venue == "IEEE Access"
    assert cr_paper.citation_count == 7

    # Ensure ArxivService builds multi-term boolean queries and maps summary -> abstract
    for required_field in ("abstract", "title", "authors", "year", "venue", "externalIds", "citationCount"):
        assert required_field in SemanticScholarService.SEARCH_FIELDS

    assert ArxivService.BASE_URL.startswith("https://export.arxiv.org")
    assert ArxivService._build_arxiv_search_query("Machine Learning in Healthcare") == (
        "all:Machine AND all:Learning AND all:Healthcare"
    )

    sample_atom = """<?xml version="1.0" encoding="UTF-8"?>
    <feed xmlns="http://www.w3.org/2005/Atom" xmlns:arxiv="http://arxiv.org/schemas/atom">
      <entry>
        <id>http://arxiv.org/abs/2401.12345v1</id>
        <published>2024-02-01T00:00:00Z</published>
        <title>Clinical Machine Learning Survey</title>
        <summary>This paper surveys machine learning methods in healthcare diagnostics.</summary>
        <author><name>Jane Researcher</name></author>
        <category term="cs.LG"/>
      </entry>
    </feed>"""
    mock_resp = MagicMock(status_code=200, text=sample_atom)
    with patch("services.arxiv_service.requests.get", return_value=mock_resp):
        arxiv_papers, arxiv_status = ArxivService().search_papers("Machine Learning in Healthcare", limit=5)
    assert arxiv_status.startswith("OK")
    assert len(arxiv_papers) == 1
    assert arxiv_papers[0].abstract == "This paper surveys machine learning methods in healthcare diagnostics."
    assert arxiv_papers[0].url == "https://arxiv.org/abs/2401.12345"
