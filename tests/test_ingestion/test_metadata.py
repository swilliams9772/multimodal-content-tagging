"""Tests for metadata loading."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

from src.ingestion.metadata import TitleMetadata, load_metadata_json, metadata_to_text


class TestMetadata:
    def test_load_single(self, tmp_path):
        data = {
            "title_id": "tt_001",
            "genre": ["thriller", "drama"],
            "maturity_rating": "TV-14",
            "title": "Test Movie",
        }
        path = tmp_path / "meta.json"
        path.write_text(json.dumps(data))
        results = load_metadata_json(path)
        assert len(results) == 1
        assert results[0].title_id == "tt_001"
        assert results[0].genre == ["thriller", "drama"]

    def test_load_array(self, tmp_path):
        data = [
            {"title_id": "tt_001", "genre": "action", "maturity_rating": "R"},
            {"title_id": "tt_002", "genre": "comedy,drama", "maturity_rating": "PG"},
        ]
        path = tmp_path / "meta.json"
        path.write_text(json.dumps(data))
        results = load_metadata_json(path)
        assert len(results) == 2
        assert results[1].genre == ["comedy", "drama"]

    def test_to_text(self):
        meta = TitleMetadata(
            title_id="tt_001",
            title="Test",
            genre=["thriller"],
            maturity_rating="R",
            synopsis="A test synopsis.",
        )
        text = metadata_to_text(meta)
        assert "Test" in text
        assert "thriller" in text
        assert "R" in text
