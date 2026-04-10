"""Editorial metadata loading and normalization."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

REQUIRED_FIELDS = {"title_id", "genre", "maturity_rating"}
OPTIONAL_FIELDS = {
    "title", "synopsis", "logline", "cast", "director",
    "release_year", "runtime_min", "language", "country",
    "production_company", "episode_number", "season_number",
}


@dataclass
class TitleMetadata:
    """Normalized editorial metadata for a single title."""

    title_id: str
    title: str = ""
    genre: list[str] = field(default_factory=list)
    maturity_rating: str = ""
    synopsis: str = ""
    logline: str = ""
    cast: list[str] = field(default_factory=list)
    director: str = ""
    release_year: int | None = None
    runtime_min: float | None = None
    language: str = ""
    country: str = ""
    production_company: str = ""
    episode_number: int | None = None
    season_number: int | None = None
    extra: dict[str, Any] = field(default_factory=dict)


def load_metadata_json(path: str | Path) -> list[TitleMetadata]:
    """Load metadata from a JSON file (single object or array)."""
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    if isinstance(raw, dict):
        raw = [raw]
    return [_normalize(item) for item in raw]


def load_metadata_csv(path: str | Path) -> list[TitleMetadata]:
    """Load metadata from a CSV file."""
    import csv
    records = []
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            records.append(_normalize(row))
    return records


def _normalize(raw: dict[str, Any]) -> TitleMetadata:
    """Normalize a raw metadata dict into a TitleMetadata object."""
    present = set(raw.keys())
    if "genres" in present:
        present.add("genre")
    missing = REQUIRED_FIELDS - present
    if missing:
        logger.warning("Metadata missing required fields %s for %s", missing, raw.get("title_id"))

    genre = raw.get("genre") or raw.get("genres", [])
    if isinstance(genre, str):
        genre = [g.strip() for g in genre.split(",")]

    cast = raw.get("cast", [])
    if isinstance(cast, str):
        cast = [c.strip() for c in cast.split(",")]

    known_keys = REQUIRED_FIELDS | OPTIONAL_FIELDS
    extra = {k: v for k, v in raw.items() if k not in known_keys}

    return TitleMetadata(
        title_id=str(raw.get("title_id", "")),
        title=str(raw.get("title", "")),
        genre=genre,
        maturity_rating=str(raw.get("maturity_rating", "")),
        synopsis=str(raw.get("synopsis", "")),
        logline=str(raw.get("logline", "")),
        cast=cast,
        director=str(raw.get("director", "")),
        release_year=_safe_int(raw.get("release_year")),
        runtime_min=_safe_float(raw.get("runtime_min") or raw.get("runtime_minutes")),
        language=str(raw.get("language", "")),
        country=str(raw.get("country", "")),
        production_company=str(raw.get("production_company", "")),
        episode_number=_safe_int(raw.get("episode_number")),
        season_number=_safe_int(raw.get("season_number")),
        extra=extra,
    )


def metadata_to_text(meta: TitleMetadata) -> str:
    """Convert metadata to a text string for text encoder input."""
    parts = []
    if meta.title:
        parts.append(f"Title: {meta.title}")
    if meta.genre:
        parts.append(f"Genre: {', '.join(meta.genre)}")
    if meta.maturity_rating:
        parts.append(f"Rating: {meta.maturity_rating}")
    if meta.synopsis:
        parts.append(f"Synopsis: {meta.synopsis}")
    if meta.logline:
        parts.append(f"Logline: {meta.logline}")
    if meta.cast:
        parts.append(f"Cast: {', '.join(meta.cast[:5])}")
    if meta.director:
        parts.append(f"Director: {meta.director}")
    if meta.release_year:
        parts.append(f"Year: {meta.release_year}")
    return " | ".join(parts)


def _safe_int(val: Any) -> int | None:
    if val is None:
        return None
    try:
        return int(val)
    except (ValueError, TypeError):
        return None


def _safe_float(val: Any) -> float | None:
    if val is None:
        return None
    try:
        return float(val)
    except (ValueError, TypeError):
        return None
