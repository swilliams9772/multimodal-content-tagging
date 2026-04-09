"""Evidence snippet extraction for editor-facing explanations."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class EvidenceSnippet:
    """A piece of evidence supporting a tag prediction."""

    modality: str  # "video", "audio", "text", "metadata"
    snippet_type: str  # "frame", "audio_segment", "subtitle", "ocr", "metadata_field"
    content: str  # human-readable description
    timestamp_sec: float | None = None
    end_timestamp_sec: float | None = None
    confidence: float = 0.0
    frame_index: int | None = None


@dataclass
class TagEvidence:
    """Evidence supporting a single tag prediction."""

    tag_id: str
    tag_name: str
    prediction_confidence: float
    snippets: list[EvidenceSnippet] = field(default_factory=list)
    explanation: str = ""


@dataclass
class SceneEvidence:
    """All evidence for a scene's tag predictions."""

    scene_id: str
    tag_evidence: list[TagEvidence] = field(default_factory=list)


class EvidenceExtractor:
    """Extract the most relevant evidence for each tag prediction.

    Combines per-modality attribution with raw inputs to produce
    human-readable explanations for editors.
    """

    def __init__(self, max_snippets_per_tag: int = 5):
        self._max_snippets = max_snippets_per_tag

    def extract(
        self,
        scene_id: str,
        tag_predictions: list[dict],
        modality_attributions: list[dict],
        subtitles: list[dict] | None = None,
        ocr_results: list[dict] | None = None,
        frame_timestamps: list[float] | None = None,
        audio_events: list[dict] | None = None,
        metadata: dict | None = None,
    ) -> SceneEvidence:
        """Extract evidence for each predicted tag.

        Args:
            tag_predictions: [{tag_id, tag_name, probability}]
            modality_attributions: [{tag_id, video, audio, text, metadata}]
            subtitles: [{start_sec, end_sec, text}]
            ocr_results: [{timestamp_sec, text, confidence}]
            frame_timestamps: timestamps of sampled frames
            audio_events: [{start_sec, end_sec, event_type, description}]
            metadata: title metadata dict
        """
        attribution_map = {a["tag_id"]: a for a in modality_attributions}

        scene_evidence = SceneEvidence(scene_id=scene_id)

        for pred in tag_predictions:
            tag_id = pred["tag_id"]
            tag_name = pred.get("tag_name", tag_id)
            prob = pred.get("probability", 0.0)

            attr = attribution_map.get(tag_id, {})
            snippets = []

            dominant = attr.get("dominant_modality", "text")
            modality_scores = {
                "video": attr.get("video", 0.0),
                "audio": attr.get("audio", 0.0),
                "text": attr.get("text", 0.0),
                "metadata": attr.get("metadata", 0.0),
            }

            sorted_modalities = sorted(modality_scores.items(), key=lambda x: -x[1])

            for modality, score in sorted_modalities:
                if score < 0.1 and len(snippets) > 0:
                    continue
                if len(snippets) >= self._max_snippets:
                    break

                if modality == "text" and subtitles:
                    snippets.extend(self._extract_text_evidence(subtitles, tag_name, score))
                elif modality == "text" and ocr_results:
                    snippets.extend(self._extract_ocr_evidence(ocr_results, score))
                elif modality == "video" and frame_timestamps:
                    snippets.extend(self._extract_frame_evidence(frame_timestamps, score))
                elif modality == "audio" and audio_events:
                    snippets.extend(self._extract_audio_evidence(audio_events, score))
                elif modality == "metadata" and metadata:
                    snippets.extend(self._extract_metadata_evidence(metadata, tag_name, score))

            snippets = snippets[: self._max_snippets]

            explanation = self._generate_explanation(tag_name, prob, dominant, snippets)

            scene_evidence.tag_evidence.append(TagEvidence(
                tag_id=tag_id,
                tag_name=tag_name,
                prediction_confidence=prob,
                snippets=snippets,
                explanation=explanation,
            ))

        return scene_evidence

    def _extract_text_evidence(
        self, subtitles: list[dict], tag_name: str, score: float
    ) -> list[EvidenceSnippet]:
        snippets = []
        for sub in subtitles[:3]:
            snippets.append(EvidenceSnippet(
                modality="text",
                snippet_type="subtitle",
                content=sub.get("text", ""),
                timestamp_sec=sub.get("start_sec"),
                end_timestamp_sec=sub.get("end_sec"),
                confidence=score,
            ))
        return snippets

    def _extract_ocr_evidence(
        self, ocr_results: list[dict], score: float
    ) -> list[EvidenceSnippet]:
        snippets = []
        for ocr in ocr_results[:2]:
            snippets.append(EvidenceSnippet(
                modality="text",
                snippet_type="ocr",
                content=ocr.get("text", ""),
                timestamp_sec=ocr.get("timestamp_sec"),
                confidence=score,
            ))
        return snippets

    def _extract_frame_evidence(
        self, frame_timestamps: list[float], score: float
    ) -> list[EvidenceSnippet]:
        if not frame_timestamps:
            return []
        mid = len(frame_timestamps) // 2
        return [EvidenceSnippet(
            modality="video",
            snippet_type="frame",
            content=f"Key frame at {frame_timestamps[mid]:.1f}s",
            timestamp_sec=frame_timestamps[mid],
            confidence=score,
            frame_index=mid,
        )]

    def _extract_audio_evidence(
        self, audio_events: list[dict], score: float
    ) -> list[EvidenceSnippet]:
        snippets = []
        for event in audio_events[:2]:
            snippets.append(EvidenceSnippet(
                modality="audio",
                snippet_type="audio_segment",
                content=event.get("description", event.get("event_type", "")),
                timestamp_sec=event.get("start_sec"),
                end_timestamp_sec=event.get("end_sec"),
                confidence=score,
            ))
        return snippets

    def _extract_metadata_evidence(
        self, metadata: dict, tag_name: str, score: float
    ) -> list[EvidenceSnippet]:
        relevant_fields = []
        for key in ["genre", "maturity_rating", "synopsis", "logline"]:
            if key in metadata and metadata[key]:
                val = metadata[key]
                if isinstance(val, list):
                    val = ", ".join(val)
                relevant_fields.append(f"{key}: {val}")

        if relevant_fields:
            return [EvidenceSnippet(
                modality="metadata",
                snippet_type="metadata_field",
                content="; ".join(relevant_fields[:2]),
                confidence=score,
            )]
        return []

    def _generate_explanation(
        self,
        tag_name: str,
        confidence: float,
        dominant_modality: str,
        snippets: list[EvidenceSnippet],
    ) -> str:
        parts = [f"Tag '{tag_name}' predicted with {confidence:.0%} confidence."]
        parts.append(f"Primary signal from {dominant_modality}.")
        if snippets:
            evidence_parts = []
            for s in snippets[:3]:
                if s.content:
                    loc = f" at {s.timestamp_sec:.1f}s" if s.timestamp_sec else ""
                    evidence_parts.append(f"{s.snippet_type}{loc}: \"{s.content[:100]}\"")
            if evidence_parts:
                parts.append("Evidence: " + "; ".join(evidence_parts))
        return " ".join(parts)
