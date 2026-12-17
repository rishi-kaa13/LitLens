"""Streamlit AppTest smoke and navigation tests across all 7 LitLens pages."""

from __future__ import annotations

import os
from pathlib import Path

from streamlit.testing.v1 import AppTest


def test_app_renders_and_navigates_all_pages(tmp_path: Path, monkeypatch) -> None:
    db_file = tmp_path / "ui_test.db"
    monkeypatch.setenv("LITLENS_DB_PATH", str(db_file))
    monkeypatch.setenv("ENABLE_EMBEDDINGS", "false")

    app_path = Path(__file__).resolve().parent.parent / "app.py"
    at = AppTest.from_file(app_path, default_timeout=20)
    at.run()
    assert not at.exception

    # Navigate through all 7 sidebar pages and confirm zero runtime exceptions
    for page_name in [
        "Discover",
        "Analyze",
        "Compare",
        "Research Insights",
        "My Library",
        "Draft Studio",
        "Home",
    ]:
        btn_key = f"sidebar_nav_{page_name}"
        matching = [b for b in at.sidebar.button if b.key == btn_key]
        assert matching, f"Missing sidebar navigation button for {page_name}"
        matching[0].click().run()
        assert not at.exception, f"Exception on page {page_name}: {at.exception}"
