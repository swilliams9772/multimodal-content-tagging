"""Tests for weak label generation."""

from __future__ import annotations

from src.labeling.weak_labels import WeakLabelGenerator


class TestWeakLabels:
    def test_subtitle_keyword_match(self):
        config = {
            "subtitle_keywords": {
                "violence": {
                    "high": ["kill", "murder"],
                    "medium": ["fight", "punch"],
                }
            },
            "metadata_priors": {"genre_to_tone": {}, "maturity_to_violence": {}},
        }
        gen = WeakLabelGenerator(config)
        labels = gen.generate_from_subtitle("sc_001", "They plan to kill him tonight")
        assert len(labels) >= 1
        assert any("violence" in l.tag_id for l in labels)

    def test_no_match(self):
        config = {
            "subtitle_keywords": {
                "violence": {"high": ["kill"]},
            },
            "metadata_priors": {"genre_to_tone": {}, "maturity_to_violence": {}},
        }
        gen = WeakLabelGenerator(config)
        labels = gen.generate_from_subtitle("sc_001", "It was a beautiful sunny day")
        assert len(labels) == 0

    def test_metadata_genre_prior(self):
        config = {
            "subtitle_keywords": {},
            "metadata_priors": {
                "genre_to_tone": {"horror": ["dark", "tense"]},
                "maturity_to_violence": {},
            },
        }
        gen = WeakLabelGenerator(config)
        labels = gen.generate_from_metadata("sc_001", {"genre": ["horror"]})
        assert len(labels) >= 1
        assert any("emotional_tone" in l.tag_id for l in labels)

    def test_maturity_mapping(self):
        config = {
            "subtitle_keywords": {},
            "metadata_priors": {
                "genre_to_tone": {},
                "maturity_to_violence": {"TV-MA": "high"},
            },
        }
        gen = WeakLabelGenerator(config)
        labels = gen.generate_from_metadata("sc_001", {"maturity_rating": "TV-MA"})
        assert len(labels) >= 1
        assert any("violence" in l.tag_id for l in labels)

    def test_combined_generate(self):
        config = {
            "subtitle_keywords": {"violence": {"high": ["murder"]}},
            "metadata_priors": {
                "genre_to_tone": {"thriller": ["suspenseful"]},
                "maturity_to_violence": {"R": "high"},
            },
        }
        gen = WeakLabelGenerator(config)
        result = gen.generate(
            "sc_001",
            subtitle_text="The murder happened at midnight",
            metadata={"genre": ["thriller"], "maturity_rating": "R"},
        )
        assert result.scene_id == "sc_001"
        assert len(result.labels) >= 2
