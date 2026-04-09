"""Shared test fixtures for multimodal content tagging."""

from __future__ import annotations

import pathlib

import pytest
import torch
import yaml


FIXTURES_DIR = pathlib.Path(__file__).parent / "fixtures"
CONFIGS_DIR = pathlib.Path(__file__).parent.parent / "configs"


@pytest.fixture()
def taxonomy_config() -> dict:
    with open(CONFIGS_DIR / "taxonomy.yaml") as f:
        return yaml.safe_load(f)


@pytest.fixture()
def model_config() -> dict:
    with open(CONFIGS_DIR / "model.yaml") as f:
        return yaml.safe_load(f)


@pytest.fixture()
def pipeline_config() -> dict:
    with open(CONFIGS_DIR / "pipeline.yaml") as f:
        return yaml.safe_load(f)


@pytest.fixture()
def labeling_config() -> dict:
    with open(CONFIGS_DIR / "labeling.yaml") as f:
        return yaml.safe_load(f)


@pytest.fixture()
def sample_frames() -> torch.Tensor:
    """Batch of 4 synthetic RGB frames at 224x224."""
    return torch.randn(4, 3, 224, 224)


@pytest.fixture()
def sample_audio() -> torch.Tensor:
    """10-second mono audio waveform at 16kHz."""
    return torch.randn(1, 160_000)


@pytest.fixture()
def sample_text() -> str:
    return "The detective entered the dark alley, rain dripping from the fire escapes above."


@pytest.fixture()
def sample_metadata() -> dict:
    return {
        "title_id": "tt_001",
        "title": "Test Title",
        "genre": ["thriller", "drama"],
        "maturity_rating": "TV-14",
        "synopsis": "A detective investigates a series of mysterious disappearances.",
        "logline": "One detective. One night. Zero witnesses.",
        "cast": ["Actor A", "Actor B"],
        "director": "Director X",
        "release_year": 2025,
        "runtime_min": 120,
    }


@pytest.fixture()
def sample_scene_segment() -> dict:
    return {
        "scene_id": "sc_001",
        "title_id": "tt_001",
        "scene_index": 0,
        "start_time_sec": 0.0,
        "end_time_sec": 45.0,
        "duration_sec": 45.0,
        "num_shots": 5,
    }
