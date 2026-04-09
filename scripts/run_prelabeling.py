"""Batch VLM pre-labeling script."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import yaml

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(description="Run VLM pre-labeling on scenes")
    parser.add_argument("--config", type=str, default="configs/labeling.yaml")
    parser.add_argument("--taxonomy", type=str, default="configs/taxonomy.yaml")
    parser.add_argument("--scenes-dir", type=str, required=False)
    parser.add_argument("--output", type=str, default="outputs/prelabels.jsonl")
    parser.add_argument("--max-scenes", type=int, default=None)
    args = parser.parse_args()

    with open(args.config) as f:
        config = yaml.safe_load(f)

    from src.labeling.taxonomy import Taxonomy
    taxonomy = Taxonomy(args.taxonomy)
    categories = taxonomy.domains

    from src.labeling.vlm_prelabel import VLMPreLabeler
    prelabeler = VLMPreLabeler(config.get("vlm_prelabeling", {}))

    logger.info("VLM pre-labeler initialized with model: %s", prelabeler._model)
    logger.info("Taxonomy categories: %s", categories)
    logger.info("Output: %s", args.output)

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if not args.scenes_dir:
        logger.info("No scenes directory provided. Use --scenes-dir to point to prepared scene data.")
        logger.info("Expected format: one JSON file per scene with frames, subtitles, and metadata.")
        return

    logger.info("Pre-labeling pipeline ready. Would process scenes from: %s", args.scenes_dir)


if __name__ == "__main__":
    main()
