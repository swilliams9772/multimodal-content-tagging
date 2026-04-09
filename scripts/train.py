"""Training entry point for multimodal content tagging model."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import yaml

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(description="Train multimodal content tagger")
    parser.add_argument("--config", type=str, default="configs/model.yaml")
    parser.add_argument("--taxonomy", type=str, default="configs/taxonomy.yaml")
    parser.add_argument("--data-dir", type=str, required=False)
    parser.add_argument("--output-dir", type=str, default="outputs/")
    parser.add_argument("--resume", type=str, default=None, help="Resume from checkpoint")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--device", type=str, default="auto")
    args = parser.parse_args()

    with open(args.config) as f:
        config = yaml.safe_load(f)

    if args.epochs:
        config["training"]["max_epochs"] = args.epochs
    if args.batch_size:
        config["training"]["batch_size"] = args.batch_size
    if args.lr:
        config["training"]["learning_rate"] = args.lr

    from src.labeling.taxonomy import Taxonomy
    taxonomy = Taxonomy(args.taxonomy)
    logger.info("Loaded taxonomy: %s", taxonomy.summary())

    num_tags = taxonomy.num_leaf_tags
    tag_names = taxonomy.leaf_tag_names
    logger.info("Training with %d leaf tags", num_tags)

    device = _resolve_device(args.device)
    logger.info("Using device: %s", device)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    logger.info("Model config: %s", config["model"]["name"])
    logger.info("Training config: epochs=%d, batch_size=%d, lr=%s",
                config["training"]["max_epochs"],
                config["training"]["batch_size"],
                config["training"]["learning_rate"])

    # Model construction
    from src.encoders.video_encoder import VideoEncoder
    from src.encoders.audio_encoder import AudioEncoder
    from src.encoders.text_encoder import TextEncoder
    from src.encoders.metadata_encoder import MetadataEncoder
    from src.fusion.cross_modal import CrossModalFusionTransformer
    from src.heads.multi_label import MultiLabelHead
    from src.heads.hierarchical import HierarchicalHead
    from src.heads.uncertainty import MCDropoutWrapper
    from src.heads.sensitive import SensitiveHeadEnsemble

    mc = config["model"]
    logger.info("Building model components...")

    video_enc = VideoEncoder(
        projection_dim=mc["video_encoder"]["projection_dim"],
        num_frames=mc["video_encoder"]["num_frames_per_scene"],
        frozen=mc["video_encoder"]["frozen"],
    )
    audio_enc = AudioEncoder(projection_dim=mc["audio_encoder"]["projection_dim"])
    text_enc = TextEncoder(
        backbone_name=mc["text_encoder"]["backbone"],
        projection_dim=mc["text_encoder"]["projection_dim"],
        frozen=mc["text_encoder"]["frozen"],
    )
    metadata_enc = MetadataEncoder(projection_dim=mc["metadata_encoder"]["projection_dim"])

    fusion = CrossModalFusionTransformer(
        hidden_dim=mc["fusion"]["hidden_dim"],
        num_layers=mc["fusion"]["num_layers"],
        num_heads=mc["fusion"]["num_heads"],
        ffn_dim=mc["fusion"]["ffn_dim"],
        dropout=mc["fusion"]["dropout"],
    )

    ml_head = MultiLabelHead(
        input_dim=mc["fusion"]["hidden_dim"],
        num_tags=num_tags,
    )
    mc_head = MCDropoutWrapper(ml_head)

    hier_head = HierarchicalHead(
        input_dim=mc["fusion"]["hidden_dim"],
        num_tags=num_tags,
    )

    sensitive_head = SensitiveHeadEnsemble(
        input_dim=mc["fusion"]["hidden_dim"],
        domains=mc["heads"]["sensitive"]["domains"],
    )

    logger.info("Model built successfully. Ready for training loop.")
    logger.info("To run actual training, provide --data-dir with prepared scene features.")

    with open(output_dir / "config.yaml", "w") as f:
        yaml.dump(config, f)
    logger.info("Config saved to %s", output_dir / "config.yaml")


def _resolve_device(device: str) -> str:
    if device != "auto":
        return device
    try:
        import torch
        if torch.cuda.is_available():
            return "cuda"
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return "mps"
    except ImportError:
        pass
    return "cpu"


if __name__ == "__main__":
    main()
