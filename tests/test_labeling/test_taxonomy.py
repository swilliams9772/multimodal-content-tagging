"""Tests for taxonomy loader and validation."""

from __future__ import annotations

import pytest

from src.labeling.taxonomy import Taxonomy


@pytest.fixture()
def taxonomy(taxonomy_config) -> Taxonomy:
    from pathlib import Path
    config_path = Path(__file__).parent.parent.parent / "configs" / "taxonomy.yaml"
    return Taxonomy(config_path)


class TestTaxonomy:
    def test_load(self, taxonomy: Taxonomy):
        assert taxonomy.version == "1.0.0"
        assert taxonomy.num_tags > 0
        assert taxonomy.num_leaf_tags > 0

    def test_domains(self, taxonomy: Taxonomy):
        domains = taxonomy.domains
        assert "emotional_tone" in domains
        assert "violence_level" in domains
        assert "brand_safety" in domains
        assert len(domains) >= 10

    def test_leaf_tags(self, taxonomy: Taxonomy):
        leaf_names = taxonomy.leaf_tag_names
        assert len(leaf_names) > 0
        assert all(isinstance(n, str) for n in leaf_names)

    def test_label_map(self, taxonomy: Taxonomy):
        label_map = taxonomy.to_label_map()
        id_map = taxonomy.to_id_map()
        assert len(label_map) == taxonomy.num_leaf_tags
        assert len(id_map) == taxonomy.num_leaf_tags
        for idx, tag_id in label_map.items():
            assert id_map[tag_id] == idx

    def test_get_ancestors(self, taxonomy: Taxonomy):
        leaf_tags = taxonomy.leaf_tag_ids
        if leaf_tags:
            ancestors = taxonomy.get_ancestors(leaf_tags[0])
            assert len(ancestors) >= 1

    def test_sensitive_tags(self, taxonomy: Taxonomy):
        sensitive = taxonomy.get_sensitive_tags("medium")
        assert len(sensitive) > 0
        for tag in sensitive:
            assert tag.sensitivity in ("medium", "high")

    def test_validate(self, taxonomy: Taxonomy):
        issues = taxonomy.validate()
        assert isinstance(issues, list)

    def test_content_hash(self, taxonomy: Taxonomy):
        h = taxonomy.content_hash()
        assert len(h) == 16
        assert taxonomy.content_hash() == h  # deterministic

    def test_walk(self, taxonomy: Taxonomy):
        nodes = list(taxonomy.walk())
        assert len(nodes) == taxonomy.num_tags

    def test_summary(self, taxonomy: Taxonomy):
        s = taxonomy.summary()
        assert "Taxonomy v" in s
        assert "Domains:" in s
