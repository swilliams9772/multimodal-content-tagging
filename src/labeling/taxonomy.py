"""Hierarchical tag taxonomy loader, traversal, and validation."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator

import yaml


@dataclass
class TagNode:
    """A single tag in the taxonomy tree."""

    id: str
    name: str
    description: str
    guidelines: dict | None = None
    sensitivity: str = "low"
    parent_path: str = ""
    children: list[TagNode] = field(default_factory=list)
    depth: int = 0

    @property
    def full_path(self) -> str:
        if self.parent_path:
            return f"{self.parent_path}.{self.name}"
        return self.name

    @property
    def is_leaf(self) -> bool:
        return len(self.children) == 0


class Taxonomy:
    """Hierarchical tag taxonomy with loading, traversal, validation, and versioning."""

    def __init__(self, config_path: str | Path):
        self._config_path = Path(config_path)
        self._raw: dict = {}
        self._root_nodes: list[TagNode] = []
        self._tag_index: dict[str, TagNode] = {}
        self._leaf_tags: list[TagNode] = []
        self._version: str = ""
        self._load()

    @property
    def version(self) -> str:
        return self._version

    @property
    def num_tags(self) -> int:
        return len(self._tag_index)

    @property
    def num_leaf_tags(self) -> int:
        return len(self._leaf_tags)

    @property
    def domains(self) -> list[str]:
        return [n.name for n in self._root_nodes]

    @property
    def leaf_tag_ids(self) -> list[str]:
        return [t.id for t in self._leaf_tags]

    @property
    def leaf_tag_names(self) -> list[str]:
        return [t.full_path for t in self._leaf_tags]

    def _load(self) -> None:
        with open(self._config_path) as f:
            self._raw = yaml.safe_load(f)

        tax = self._raw.get("taxonomy", self._raw)
        self._version = tax.get("version", "unknown")

        for domain_name, domain_data in tax.get("domains", {}).items():
            domain_node = TagNode(
                id=domain_name,
                name=domain_name,
                description=domain_data.get("description", ""),
                depth=0,
            )
            self._tag_index[domain_name] = domain_node
            self._parse_categories(domain_data.get("categories", {}), domain_node, depth=1)
            self._root_nodes.append(domain_node)

        self._leaf_tags = [n for n in self._tag_index.values() if n.is_leaf]

    def _parse_categories(
        self, categories: dict, parent: TagNode, depth: int
    ) -> None:
        for cat_name, cat_data in categories.items():
            cat_node = TagNode(
                id=f"{parent.id}.{cat_name}",
                name=cat_name,
                description=cat_data.get("description", ""),
                parent_path=parent.full_path,
                depth=depth,
            )
            self._tag_index[cat_node.id] = cat_node
            parent.children.append(cat_node)

            tags = cat_data.get("tags", {})
            for tag_name, tag_data in tags.items():
                if isinstance(tag_data, dict):
                    tag_node = TagNode(
                        id=f"{cat_node.id}.{tag_name}",
                        name=tag_name,
                        description=tag_data.get("description", ""),
                        guidelines=tag_data.get("guidelines"),
                        sensitivity=tag_data.get("sensitivity", "low"),
                        parent_path=cat_node.full_path,
                        depth=depth + 1,
                    )
                else:
                    tag_node = TagNode(
                        id=f"{cat_node.id}.{tag_name}",
                        name=tag_name,
                        description=str(tag_data),
                        parent_path=cat_node.full_path,
                        depth=depth + 1,
                    )
                self._tag_index[tag_node.id] = tag_node
                cat_node.children.append(tag_node)

    def get_tag(self, tag_id: str) -> TagNode | None:
        return self._tag_index.get(tag_id)

    def get_domain(self, domain_name: str) -> TagNode | None:
        for node in self._root_nodes:
            if node.name == domain_name:
                return node
        return None

    def get_children(self, tag_id: str) -> list[TagNode]:
        node = self._tag_index.get(tag_id)
        if node is None:
            return []
        return node.children

    def get_ancestors(self, tag_id: str) -> list[TagNode]:
        """Return ancestor nodes from root to parent (exclusive of the tag itself)."""
        parts = tag_id.split(".")
        ancestors = []
        for i in range(1, len(parts)):
            ancestor_id = ".".join(parts[:i])
            node = self._tag_index.get(ancestor_id)
            if node:
                ancestors.append(node)
        return ancestors

    def get_sensitive_tags(self, min_sensitivity: str = "medium") -> list[TagNode]:
        levels = {"low": 0, "medium": 1, "high": 2}
        threshold = levels.get(min_sensitivity, 1)
        return [
            t for t in self._leaf_tags
            if levels.get(t.sensitivity, 0) >= threshold
        ]

    def walk(self) -> Iterator[TagNode]:
        """Depth-first traversal of all nodes."""
        def _walk(node: TagNode) -> Iterator[TagNode]:
            yield node
            for child in node.children:
                yield from _walk(child)

        for root in self._root_nodes:
            yield from _walk(root)

    def validate(self) -> list[str]:
        """Return a list of validation issues, empty if taxonomy is valid."""
        issues = []
        seen_ids: set[str] = set()
        for node in self.walk():
            if node.id in seen_ids:
                issues.append(f"Duplicate tag ID: {node.id}")
            seen_ids.add(node.id)

            if not node.description:
                issues.append(f"Missing description for tag: {node.id}")

            if node.is_leaf and node.guidelines is None and node.depth > 1:
                issues.append(f"Leaf tag missing guidelines: {node.id}")

        return issues

    def to_label_map(self) -> dict[int, str]:
        """Return integer-indexed map of leaf tags for model output."""
        return {i: tag.id for i, tag in enumerate(self._leaf_tags)}

    def to_id_map(self) -> dict[str, int]:
        """Return tag_id -> integer index for model training."""
        return {tag.id: i for i, tag in enumerate(self._leaf_tags)}

    def content_hash(self) -> str:
        """Deterministic hash for taxonomy versioning and cache invalidation."""
        serialized = json.dumps(
            {t.id: t.description for t in sorted(self._leaf_tags, key=lambda x: x.id)},
            sort_keys=True,
        )
        return hashlib.sha256(serialized.encode()).hexdigest()[:16]

    def summary(self) -> str:
        lines = [
            f"Taxonomy v{self._version} (hash: {self.content_hash()})",
            f"  Domains: {len(self._root_nodes)}",
            f"  Total nodes: {self.num_tags}",
            f"  Leaf tags: {self.num_leaf_tags}",
            f"  Sensitive tags: {len(self.get_sensitive_tags())}",
        ]
        for domain in self._root_nodes:
            leaf_count = sum(1 for c in domain.children for t in c.children if t.is_leaf)
            lines.append(f"    {domain.name}: {leaf_count} leaf tags")
        return "\n".join(lines)

    def __repr__(self) -> str:
        return f"Taxonomy(version={self._version!r}, domains={len(self._root_nodes)}, leaf_tags={self.num_leaf_tags})"
