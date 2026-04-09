"""Tests for FastAPI service."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from src.serving.api import app


@pytest.fixture()
def client():
    return TestClient(app)


class TestAPI:
    def test_health(self, client):
        resp = client.get("/health")
        assert resp.status_code == 200
        data = resp.json()
        assert data["status"] == "healthy"
        assert "version" in data

    def test_tag_missing_input(self, client):
        resp = client.post("/tag", json={"title_id": "tt_001"})
        assert resp.status_code == 400

    def test_tag_with_video_path(self, client):
        resp = client.post("/tag", json={
            "title_id": "tt_001",
            "video_path": "/tmp/test.mp4",
        })
        assert resp.status_code == 200
        data = resp.json()
        assert data["title_id"] == "tt_001"

    def test_batch_submit(self, client):
        resp = client.post("/tag/batch", json=["tt_001", "tt_002"])
        assert resp.status_code == 200
        data = resp.json()
        assert "batch_id" in data
        assert data["num_titles"] == 2
