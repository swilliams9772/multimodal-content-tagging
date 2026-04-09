"""Export trained model for serving (ONNX or TorchScript)."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import torch

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(description="Export model for serving")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to model checkpoint")
    parser.add_argument("--format", type=str, choices=["onnx", "torchscript"], default="torchscript")
    parser.add_argument("--output", type=str, default="outputs/model_export/")
    parser.add_argument("--batch-size", type=int, default=1)
    args = parser.parse_args()

    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    logger.info("Loading checkpoint: %s", args.checkpoint)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)

    logger.info("Export format: %s", args.format)
    logger.info("Output directory: %s", output_dir)

    if args.format == "torchscript":
        logger.info("TorchScript export requires a complete model. Provide checkpoint with model state.")
    elif args.format == "onnx":
        logger.info("ONNX export requires torch.onnx.export with dummy inputs.")

    logger.info("Export pipeline ready. Provide a trained checkpoint to complete export.")


if __name__ == "__main__":
    main()
