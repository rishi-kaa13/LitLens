# LitLens — Intelligent Academic Research Assistant

**Tagline:** *See beyond the literature.*

LitLens is a full-stack, modular AI-powered academic research assistant built with Python, Streamlit, SQLite, and scikit-learn / Sentence Transformers. Designed for B.Tech Computer Science Project Based Learning (PBL), it transforms academic literature discovery into an organized, evidence-grounded workflow—from multi-API paper retrieval and structured abstract analysis to comparative review, gap detection, gap-linked recommendations, citation exploration, publication trend timelines, reading-list management, and editable proposal drafting.

---

## 1. Problem Statement & Objectives

Students and early-stage researchers frequently face fragmented tools when conducting a literature survey: searching multiple databases separately, tracking papers in ad-hoc spreadsheets, comparing methodologies manually, struggling to pinpoint grounded research gaps, and writing proposals without traceable citations.

**LitLens addresses this by providing:**
1. **Unified Academic Discovery** across Semantic Scholar, arXiv, and Crossref with deterministic deduplication and relevance ranking.
2. **Transparent Topic Overviews & Keywords** via optional LLM synthesis or an honest, deterministic local NLP pipeline.
3. **Structured Single-Paper Analysis** separating author-reported abstract evidence from AI/NLP interpretation.
4. **Multi-Paper Comparison (2–5 Papers)** with side-by-side matrices and comparative insights.
5. **Scoped Research Gap Analysis** operating strictly on user-selected papers (never falsely claiming a topic is globally unexplored).
6. **Actionable Research Recommendations** linked directly to identified gaps, with one-click handoff (**Develop This Idea**) into Draft Studio.
7. **Citation Explorer & Research Timeline** for inspecting live citation/reference metadata and Plotly publication trends.
8. **Persistent Reading List (My Library)** and an **Editable Draft Studio** with versioning and Markdown, DOCX, and PDF exports.

---

## 2. Features & Academic Integrity Rules

- **Strict Abstract & Metadata Scope:** LitLens does **not** download, upload, parse, or check availability of PDF files. Every paper links directly to its genuine external publication or repository URL (DOI / arXiv abstract / Semantic Scholar).
- **Zero Fabricated Data:** Dashboard KPIs are computed directly from SQLite (`COUNT(DISTINCT ...)`), start at zero on fresh installations, and never increment on failed operations.
- **Honest Unavailable Metadata:** Missing fields (such as dataset names, venues, DOIs, or citation counts) are explicitly labeled as unavailable rather than invented.
- **Optional LLM with NLP Fallback:** Works out of the box with zero API keys using TF-IDF, cosine similarity, and rule-based cue extraction, clearly labeled as `Local NLP Fallback`.

---

## 3. Central Agent & System Architecture

LitLens follows a layered modular architecture coordinated by `AgentOrchestrator` (`agents/orchestrator.py`):

```
Streamlit Frontend (app.py + pages/*.py + assets/style.css)
                        │
                        ▼
      Central Agent Orchestrator (agents/orchestrator.py)
       ├── 1. DiscoveryAgent       ──► Semantic Scholar, arXiv, Crossref APIs + SemanticRanker
       ├── 2. AnalysisAgent        ──► Abstract Cue Miner + Optional LLM / NLP Interpretation
       ├── 3. ComparisonAgent      ──► 2–5 Paper Matrix + Pairwise Cosine Similarity
       ├── 4. GapAnalysisAgent     ──► Scoped Multi-Paper Pattern & Limitation Synthesis
       ├── 5. RecommendationAgent  ──► Gap-Linked Research Questions & Methodology Proposals
       ├──    DraftGenerator       ──► Mode A (Full 8-Section) & Mode B (Per-Section) Editor
       └──    CitationService      ──► Live Citations, References & Related Papers
                        │
                        ▼
      SQLite Persistence Layer (database/db.py + database/models.py)
```

---

## 4. Algorithms Explained (For Academic Evaluation)

1. **Multi-Source Deduplication (`utils/ranking.py`):**
   - Normalizes DOIs (`doi:...`), arXiv IDs (stripping `v1`/`v2` suffixes), Semantic Scholar IDs, and alphanumeric titles.
   - Uses exact identifier matching followed by `difflib.SequenceMatcher` title similarity (`>= 0.92` for titles >= 20 chars), merging duplicates into the richest metadata record (combining sources, keeping longest abstract, max citation count, and canonical URL).
2. **Hybrid Relevance Ranking (`SemanticRanker` in `utils/ranking.py`):**
   - Computes query-document similarity using **TF-IDF (`ngram_range=(1, 2)`) + Cosine Similarity**, optionally enhanced with **Sentence Transformers (`all-MiniLM-L6-v2`)** when locally cached and enabled.
   - Blends normalized topical similarity (`76%`) with abstract completeness (`+0.12`) and logarithmic citation impact (`min(0.12, 0.03 * log10(citations + 1))`).
3. **Keyword & Topic Extraction (`utils/text_processing.py`):**
   - Extracts unigram and bigram domain terms by summing TF-IDF matrix weights across retrieved abstracts while filtering generic academic boilerplate words.
4. **Abstract Cue Mining (`extract_author_reported_segments`):**
   - Splits abstracts into sentences and applies curated domain cue lexicons across 7 dimensions (*Research Problem, Objectives, Methodology, Dataset, Key Findings, Limitations, Future Scope*) to distinguish **Author-Reported Evidence** from **AI/NLP Interpretation**.
5. **Pairwise Comparative Similarity (`ComparisonAgent`):**
   - Computes an `N × N` cosine similarity matrix across selected paper abstracts to quantify thematic overlap alongside differences in publication year, venue, dataset disclosure, and methodology.

---

## 5. Folder Structure

```text
LitLens/
├── .streamlit/
│   └── config.toml               # Light muted-lavender Streamlit theme & navigation settings
├── agents/
│   ├── __init__.py
│   ├── discovery_agent.py        # Multi-API discovery, deduplication, ranking, topic overview
│   ├── analysis_agent.py         # 7-part structured abstract analysis
│   ├── comparison_agent.py       # 2-5 paper side-by-side comparison & insights
│   ├── gap_analysis_agent.py     # Scoped gap detection on user-selected papers only
│   ├── recommendation_agent.py   # Gap-grounded research direction & RQ generator
│   ├── draft_generator.py        # Mode A & Mode B 8-section research proposal synthesizer
│   └── orchestrator.py           # Central workflow coordinator, caching & SQLite logging
├── assets/
│   └── style.css                 # Accessible muted-lavender & charcoal SaaS styling
├── database/
│   ├── __init__.py
│   ├── db.py                     # SQLite schema & CRUD operations
│   └── models.py                 # Typed dataclasses & constants
├── pages/
│   ├── __init__.py
│   ├── home.py                   # SQLite-backed dashboard & quick search
│   ├── discover.py               # Multi-API discovery, filters, overview & save actions
│   ├── analyze.py                # Single-paper structured analyzer
│   ├── compare.py                # Side-by-side 2-5 paper comparison
│   ├── research_insights.py      # Gap Analysis, Recommendations, Citation Explorer, Timeline
│   ├── my_library.py             # Persistent reading list (Unread / Reading / Completed)
│   └── draft_studio.py           # Editable 8-section draft studio, versioning & exports
├── services/
│   ├── __init__.py
│   ├── semantic_scholar.py       # Semantic Scholar Graph & Recommendations REST client
│   ├── arxiv_service.py          # arXiv Atom XML API client
│   ├── crossref_service.py       # Crossref Works REST API client
│   ├── citation_service.py       # Unified Citation Explorer backend
│   ├── llm_service.py            # Optional OpenAI-compatible / Gemini synthesis client
│   └── export_service.py         # Markdown, DOCX (python-docx), and PDF (ReportLab) exporter
├── tests/                        # Pytest unit, integration, export, and Streamlit AppTest suite
├── utils/
│   ├── __init__.py
│   ├── helpers.py                # Canonical IDs, URL builders, APA citation formatter
│   ├── ranking.py                # Deduplication & SemanticRanker
│   ├── text_processing.py        # Abstract cleaning, TF-IDF keywords & cue mining
│   └── ui_components.py          # Shared Streamlit UI components & page navigation helpers
├── app.py                        # Main Streamlit entrypoint & persistent sidebar
├── requirements.txt
├── .env.example
├── .gitignore
└── README.md
```

---

## 6. Database Design (SQLite)

All application state persists locally in `data/litlens.db` (configurable via `LITLENS_DB_PATH`):
- `papers`: Deduplicated paper records keyed by deterministic canonical ID (`doi:...`, `arxiv:...`, `s2:...`, `title:...`).
- `saved_papers`: Reading list entries referencing `papers(id)` with `reading_status` (`Unread`, `Reading`, `Completed`), `topic_tag`, and `notes`.
- `paper_analyses`: Structured 7-field analyses with `status` (`success` / `failed`), `author_reported_json`, and `ai_interpretation_json`.
- `comparisons`: Saved 2–5 paper comparison matrices and insights.
- `gap_analyses`: Scoped gap analyses tied strictly to `paper_ids_json`.
- `recommendations`: Actionable research recommendations linked to `gap_analysis_id`.
- `research_drafts`: Versioned editable drafts grouped by `draft_key` and `version`.
- `discovery_queries`: Local query cache avoiding unnecessary repeated API calls.
- `research_activity`: Chronological log of operations; only successful operations increment dashboard metrics.

---

## 7. Technology Stack

- **Backend & Storage:** Python 3.12+ (verified on Python 3.15.3), SQLite3
- **Frontend:** Streamlit, Custom CSS, Plotly
- **Academic APIs:** Semantic Scholar Academic Graph API, arXiv Export Atom API, Crossref Works REST API
- **NLP & ML:** scikit-learn (TF-IDF, cosine similarity), Sentence Transformers, NumPy, Pandas
- **Document Export:** `python-docx` (DOCX), `reportlab` (PDF), UTF-8 Markdown
- **Testing:** `pytest` & `streamlit.testing.v1.AppTest`

---

## 8. Setup & Execution (Windows PowerShell)

```powershell
# 1. Create and activate a virtual environment
python -m venv venv
venv\Scripts\activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. (Optional) Configure environment variables
Copy-Item .env.example .env
# Edit .env if you want to add SEMANTIC_SCHOLAR_API_KEY, CROSSREF_MAILTO, LLM_API_KEY, or GEMINI_API_KEY

# 4. Launch LitLens
streamlit run app.py
```

### Environment Variables (`.env`)
All keys are **optional**. Without any keys, LitLens runs using public academic APIs and its deterministic local NLP engine:
- `SEMANTIC_SCHOLAR_API_KEY` — Optional key for higher Semantic Scholar rate limits.
- `CROSSREF_MAILTO` — Optional email for Crossref Polite Pool headers.
- `LLM_API_KEY`, `LLM_BASE_URL`, `LLM_MODEL` — Optional OpenAI-compatible LLM configuration.
- `GEMINI_API_KEY`, `GEMINI_MODEL` — Optional Google Gemini API configuration.
- `LITLENS_DB_PATH` — SQLite path (default: `data/litlens.db`).
- `ENABLE_EMBEDDINGS` — `true`/`false` to enable locally cached `all-MiniLM-L6-v2` embeddings.

---

## 9. Testing

Run the automated test suite from the project root:

```powershell
pytest -v
```

Tests verify:
- Fresh-install zero metrics and exclusion of failed operations from dashboard statistics.
- Deduplication across DOI, arXiv ID, and title similarity.
- TF-IDF ranking, abstract cue extraction, and API payload parsing.
- End-to-end agent workflow (Discovery, Analysis, 2–5 Paper Comparison, Selected-Only Gap Analysis, Gap-Linked Recommendations, Draft Studio Mode A & Mode B).
- Valid Markdown, DOCX, and PDF byte generation.
- Full Streamlit `AppTest` navigation across all 7 pages.

---

## 10. Limitations & Future Scope

**Current Limitations:**
- Analyses, comparisons, and gap detection rely strictly on publicly available abstracts and metadata (no full-text PDF inspection).
- Upstream public APIs (especially unauthenticated Semantic Scholar) may impose rate limits during rapid successive queries.
- When no external LLM key is configured, summaries use extractive/template NLP synthesis rather than generative prose.

**Future Scope:**
- BibTeX / RIS import and export for reference managers (Zotero, Mendeley).
- Scheduled literature alerts for tracked topics in My Library.
- Interactive citation graph visualization using network layouts.
