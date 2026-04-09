# Multimodal Content Tagging for Scene-Level Understanding

Automatically assign fine-grained editorial and merchandising tags to scenes, episodes, films, and promotional assets using video, audio, subtitles, OCR, and metadata.

## Features

- **Multimodal ingestion** — video frames, audio tracks, subtitles/OCR, editorial metadata
- **Scene-level tagging** — shot boundary detection, scene segmentation, per-scene predictions
- **Hierarchical taxonomy** — configurable tag tree with annotation guidelines and versioning
- **Cross-modal fusion** — transformer-based fusion with gated attention and missing-modality support
- **Uncertainty-aware outputs** — MC Dropout confidence estimates for human-in-the-loop routing
- **Explainability** — per-modality attribution and evidence snippet extraction
- **Policy safety** — specialist heads for violence/intimacy/brand-safety with review thresholds
- **Hybrid labeling** — weak labels, VLM pre-labeling, active learning, disagreement capture
- **Production serving** — FastAPI service, batch pipeline, fast fallback model

## Quick Start

```bash
# Install
pip install -e ".[dev]"

# Run tests
pytest

# Start API server
uvicorn src.serving.api:app --host 0.0.0.0 --port 8000

# Train
python scripts/train.py --config configs/model.yaml

# Evaluate
python scripts/evaluate.py --config configs/model.yaml --split test
```

## Project Structure

```
configs/          Tag taxonomy, model hyperparameters, pipeline config
src/
  ingestion/      Video, audio, text, metadata ingest + scene segmentation
  encoders/       Video, audio, text, metadata encoders
  fusion/         Cross-modal fusion transformer
  heads/          Multi-label, hierarchical, uncertainty, sensitive heads
  aggregation/    Scene-to-title aggregation
  retrieval/      Retrieval-augmented prediction with vector index
  explainability/ Modality attribution and evidence extraction
  labeling/       Taxonomy, weak labels, VLM pre-labeling, active learning
  evaluation/     Offline metrics, sliced eval, business metrics
  serving/        FastAPI API, batch pipeline, fallback, policy gate
  pipeline/       End-to-end orchestration
scripts/          Training, evaluation, export entry points
tests/            Unit and integration tests
notebooks/        Exploration and analysis notebooks
```

## Configuration

All configuration lives in `configs/`:

- `taxonomy.yaml` — hierarchical tag taxonomy with annotation guidelines
- `model.yaml` — model architecture and training hyperparameters
- `pipeline.yaml` — pipeline orchestration settings
- `labeling.yaml` — labeling policy, thresholds, VLM prompt templates

## Docker

```bash
docker compose up            # API + batch worker + Postgres + vector DB
docker compose up --profile gpu  # with GPU support
```
