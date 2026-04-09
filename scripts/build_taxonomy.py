"""Generate and validate taxonomy from config."""

from __future__ import annotations

import argparse
import logging

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(description="Build and validate taxonomy")
    parser.add_argument("--config", type=str, default="configs/taxonomy.yaml")
    args = parser.parse_args()

    from src.labeling.taxonomy import Taxonomy

    taxonomy = Taxonomy(args.config)
    print(taxonomy.summary())
    print()

    issues = taxonomy.validate()
    if issues:
        print(f"Validation issues ({len(issues)}):")
        for issue in issues:
            print(f"  - {issue}")
    else:
        print("Taxonomy is valid.")

    print(f"\nContent hash: {taxonomy.content_hash()}")
    print(f"Label map size: {len(taxonomy.to_label_map())}")

    sensitive = taxonomy.get_sensitive_tags()
    print(f"Sensitive tags (medium+): {len(sensitive)}")
    for tag in sensitive[:10]:
        print(f"  - {tag.full_path} (sensitivity={tag.sensitivity})")


if __name__ == "__main__":
    main()
