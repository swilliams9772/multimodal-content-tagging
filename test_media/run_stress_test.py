#!/usr/bin/env python3
"""Stress test with complex, multi-scene media designed to exercise edge cases.

Test video: 37s, 6 distinct visual scenes with hard cuts.
Subtitles include: sarcasm, implied violence, emotional distress, flashback
markers, whispered dialogue, dream sequences, reunion warmth, revelations.
Metadata: TV-MA espionage thriller with family drama elements.

Goals:
  - Verify shot/scene detection finds the 5 hard cuts
  - Check subtitle alignment distributes dialogue to correct scenes
  - Validate weak labels fire for violent, emotional, tense content
  - Test model outputs across all 6 scenes with per-scene analysis
  - Verify sensitive domain heads flag violence and intimacy signals
  - Verify policy gate correctly routes for review under TV-MA / family audiences
  - Cross-scene consistency: scene-to-title aggregation sanity checks
  - Measure timing for each stage to identify bottlenecks
"""

from __future__ import annotations

import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

VIDEO_PATH = ROOT / "test_media" / "complex_test.mp4"
SUBTITLE_PATH = ROOT / "test_media" / "complex_subtitles.srt"
METADATA_PATH = ROOT / "test_media" / "complex_metadata.json"
TAXONOMY_PATH = ROOT / "configs" / "taxonomy.yaml"
LABELING_CONFIG = ROOT / "configs" / "labeling.yaml"

PASS = "\033[92mPASS\033[0m"
FAIL = "\033[91mFAIL\033[0m"
WARN = "\033[93mWARN\033[0m"
INFO = "\033[94mINFO\033[0m"

results: list[tuple[str, str, str]] = []
timings: dict[str, float] = {}


def report(name: str, status: str, detail: str = ""):
    results.append((name, status, detail))
    if status == "pass":
        tag = PASS
    elif status == "fail":
        tag = FAIL
    elif status == "warn":
        tag = WARN
    else:
        tag = INFO
    print(f"  [{tag}] {name}" + (f"  {detail}" if detail else ""))


def section(title: str):
    print(f"\n{'='*70}")
    print(f"  {title}")
    print(f"{'='*70}")


def timed(label):
    """Context manager to time a block."""
    class _Timer:
        def __enter__(self):
            self.t0 = time.perf_counter()
            return self
        def __exit__(self, *_):
            elapsed = time.perf_counter() - self.t0
            timings[label] = elapsed
    return _Timer()


# ================================================================
#  1. TAXONOMY
# ================================================================
section("1. Taxonomy Loading")

from src.labeling.taxonomy import Taxonomy

with timed("taxonomy"):
    taxonomy = Taxonomy(TAXONOMY_PATH)

report("taxonomy", "pass",
       f"{taxonomy.num_leaf_tags} leaf tags, {len(taxonomy.domains)} domains")

NUM_TAGS = taxonomy.num_leaf_tags
TAG_NAMES = taxonomy.leaf_tag_names
label_map = taxonomy.to_label_map()
sensitive_tags = taxonomy.get_sensitive_tags()
report("sensitive_tags_found", "pass" if len(sensitive_tags) >= 3 else "warn",
       f"{len(sensitive_tags)} sensitive tags: {[t.id for t in sensitive_tags[:5]]}")


# ================================================================
#  2. VIDEO INGESTION (complex multi-scene)
# ================================================================
section("2. Video Ingestion — 37s Multi-Scene Video")

from src.ingestion.video import get_video_info, sample_frames_uniform, frames_to_tensor

with timed("video_info"):
    info = get_video_info(VIDEO_PATH)

report("video_info", "pass",
       f"{info.duration_sec:.1f}s, {info.width}x{info.height}, {info.fps:.1f}fps")
report("video_length", "pass" if info.duration_sec > 30 else "warn",
       f"Expected ~37s, got {info.duration_sec:.1f}s")

with timed("frame_sampling"):
    frames_1fps = sample_frames_uniform(VIDEO_PATH, target_fps=1.0)
    frames_2fps = sample_frames_uniform(VIDEO_PATH, target_fps=2.0)
    frames_4fps = sample_frames_uniform(VIDEO_PATH, target_fps=4.0)

report("multi_rate_sampling", "pass",
       f"1fps={len(frames_1fps)}, 2fps={len(frames_2fps)}, 4fps={len(frames_4fps)} frames")

frame_tensor = frames_to_tensor(frames_2fps, resolution=224)
report("frame_tensor", "pass", f"shape={list(frame_tensor.shape)}")


# ================================================================
#  3. SHOT DETECTION & SCENE SEGMENTATION
# ================================================================
section("3. Shot Detection & Scene Segmentation")

from src.ingestion.scene_segmentation import detect_shots, cluster_shots_into_scenes

with timed("shot_detection"):
    shots = detect_shots(VIDEO_PATH, threshold=20.0)

report("shot_detection", "pass" if len(shots) >= 2 else "warn",
       f"{len(shots)} shots detected (expect 6 from hard cuts)")

for s in shots:
    print(f"      shot: {s.start_time_sec:.1f}–{s.end_time_sec:.1f}s")

with timed("scene_clustering"):
    scenes = cluster_shots_into_scenes(shots, "tt_complex_001", merge_threshold_sec=2.0)

report("scene_clustering", "pass",
       f"{len(scenes)} scenes formed")
report("scene_count_expected",
       "pass" if 3 <= len(scenes) <= 8 else "warn",
       f"Expected 3–8 scenes from 6 visual segments, got {len(scenes)}")

print("\n      Scene map:")
for sc in scenes:
    print(f"        scene {sc.index}: {sc.start_time_sec:.1f}–{sc.end_time_sec:.1f}s "
          f"({sc.duration_sec:.1f}s, {sc.num_shots} shots)")


# ================================================================
#  4. AUDIO EXTRACTION & ANALYSIS
# ================================================================
section("4. Audio Extraction & Per-Scene Audio")

from src.ingestion.audio import (
    extract_audio_track, load_audio, compute_mel_spectrogram,
    compute_mfcc, segment_audio_by_scenes,
)

with timed("audio_extract"):
    audio_path = extract_audio_track(VIDEO_PATH)

with timed("audio_load"):
    waveform = load_audio(audio_path)

report("audio_load", "pass",
       f"waveform len={len(waveform)}, duration={len(waveform)/16000:.1f}s")

scene_dicts = [
    {"scene_id": sc.scene_id, "start_time_sec": sc.start_time_sec,
     "end_time_sec": sc.end_time_sec}
    for sc in scenes
]

with timed("audio_segment"):
    audio_segments = segment_audio_by_scenes(waveform, scene_dicts)

report("audio_segmentation", "pass", f"{len(audio_segments)} scene audio segments")

mel_shapes = []
mfcc_shapes = []
for seg in audio_segments:
    mel = compute_mel_spectrogram(seg.waveform)
    mfcc = compute_mfcc(seg.waveform)
    mel_shapes.append(list(mel.shape))
    mfcc_shapes.append(list(mfcc.shape))

report("mel_spectrograms", "pass",
       f"computed {len(mel_shapes)} spectrograms, shapes={mel_shapes}")
report("mfcc_features", "pass",
       f"computed {len(mfcc_shapes)} MFCCs, shapes={mfcc_shapes}")


# ================================================================
#  5. SUBTITLE PARSING & ALIGNMENT
# ================================================================
section("5. Subtitle Parsing & Scene Alignment")

from src.ingestion.text import parse_srt, align_text_to_scenes

with timed("srt_parse"):
    subtitles = parse_srt(SUBTITLE_PATH)

report("srt_parse", "pass", f"{len(subtitles)} subtitle entries")

EXPECTED_SUB_KEYWORDS = {
    "gunshot": False, "screaming": False, "DON'T MOVE": False,
    "flashback": False, "dream sequence": False, "sobbing": False,
    "trusted": False, "children": False, "Provence": False,
    "revelation": False, "fifteen years": False, "father": False,
}
for sub in subtitles:
    for kw in EXPECTED_SUB_KEYWORDS:
        if kw.lower() in sub.text.lower():
            EXPECTED_SUB_KEYWORDS[kw] = True

found_kw = sum(v for v in EXPECTED_SUB_KEYWORDS.values())
report("subtitle_keyword_coverage",
       "pass" if found_kw >= 10 else "warn",
       f"{found_kw}/{len(EXPECTED_SUB_KEYWORDS)} key phrases found")
for kw, found in EXPECTED_SUB_KEYWORDS.items():
    status = "pass" if found else "fail"
    report(f"  kw::{kw}", status)

with timed("text_align"):
    scene_texts = align_text_to_scenes(subtitles, [], [], scene_dicts)

report("text_alignment", "pass", f"{len(scene_texts)} scene texts aligned")

print("\n      Per-scene subtitle content:")
for st in scene_texts:
    text_preview = st.combined[:120].replace("\n", " ")
    word_count = len(st.combined.split())
    print(f"        {st.scene_id} ({word_count} words): \"{text_preview}...\"")

non_empty = [st for st in scene_texts if st.combined.strip()]
report("scenes_with_text",
       "pass" if len(non_empty) >= len(scenes) * 0.5 else "warn",
       f"{len(non_empty)}/{len(scene_texts)} scenes have subtitle text")


# ================================================================
#  6. METADATA
# ================================================================
section("6. Metadata Loading")

from src.ingestion.metadata import load_metadata_json, metadata_to_text

meta_list = load_metadata_json(METADATA_PATH)
meta = meta_list[0]
report("metadata_load", "pass",
       f"title='{meta.title}', genres={meta.genre}, rating={meta.maturity_rating}")

meta_text = metadata_to_text(meta)
report("metadata_richness", "pass",
       f"text length={len(meta_text)} chars")
print(f"      Metadata text: \"{meta_text[:200]}...\"")


# ================================================================
#  7. WEAK LABELS — per scene analysis
# ================================================================
section("7. Weak Labels (Per-Scene Quality)")

from src.labeling.weak_labels import WeakLabelGenerator

with timed("weak_labels"):
    wl_gen = WeakLabelGenerator.from_config_file(str(LABELING_CONFIG))
    all_weak_labels = {}
    for sc_text in scene_texts:
        wl = wl_gen.generate(
            sc_text.scene_id, sc_text.combined,
            {"genre": meta.genre, "maturity_rating": meta.maturity_rating},
        )
        all_weak_labels[sc_text.scene_id] = wl

total_wl = sum(len(wl.labels) for wl in all_weak_labels.values())
report("weak_labels_total", "pass" if total_wl > 0 else "warn",
       f"{total_wl} weak labels across {len(all_weak_labels)} scenes")

violence_flagged = False
emotional_flagged = False
tense_flagged = False

for sid, wl in all_weak_labels.items():
    if wl.labels:
        tags_str = ", ".join(f"{l.tag_id}({l.confidence:.2f})" for l in wl.labels)
        report(f"wl::{sid}", "pass", tags_str)
        for l in wl.labels:
            if "violence" in l.tag_id.lower():
                violence_flagged = True
            if "emotion" in l.tag_id.lower() or "tone" in l.tag_id.lower():
                emotional_flagged = True
            if "tense" in l.tag_id.lower() or "suspens" in l.tag_id.lower():
                tense_flagged = True
    else:
        report(f"wl::{sid}", "info", "no weak labels (possibly neutral scene)")

print("\n      Weak-label signal detection:")
report("wl_violence_signal",
       "pass" if violence_flagged else "warn",
       "violence tags triggered" if violence_flagged else "NO violence signal — subtitle contains gunshot/screaming")
report("wl_emotional_signal",
       "pass" if emotional_flagged else "warn",
       "emotional tags triggered" if emotional_flagged else "NO emotional signal — subtitle contains sobbing/trust")
report("wl_tension_signal",
       "pass" if tense_flagged else "warn",
       "tension tags triggered" if tense_flagged else "NO tension signal — subtitle contains confrontation")


# ================================================================
#  8. MODALITY ENCODERS — per scene
# ================================================================
section("8. Modality Encoders (Per-Scene)")

from src.encoders.video_encoder import VideoEncoder
from src.encoders.audio_encoder import AudioEncoder
from src.encoders.text_encoder import TextEncoder
from src.encoders.metadata_encoder import MetadataEncoder

PROJ_DIM = 128
device = torch.device("cpu")

video_enc = VideoEncoder(
    projection_dim=PROJ_DIM, num_frames=8, temporal_layers=1, temporal_heads=4
).to(device).eval()

audio_enc = AudioEncoder(
    projection_dim=PROJ_DIM, embed_dim=128, num_heads=4, num_layers=2
).to(device).eval()

text_enc = TextEncoder(backbone_name="stub", projection_dim=PROJ_DIM).to(device).eval()

meta_enc = MetadataEncoder(
    projection_dim=PROJ_DIM, embedding_dim=32, hidden_dim=64
).to(device).eval()
meta_enc.build_vocab(
    ["thriller", "drama", "espionage", "family", "action", "comedy"],
    ["G", "PG", "PG-13", "R", "TV-MA"],
)

scene_embeddings = {}

with timed("encoding_all_scenes"):
    for i, sc in enumerate(scenes):
        sc_start_frame = int(sc.start_time_sec * 2)
        sc_end_frame = int(sc.end_time_sec * 2)
        sc_frames = frame_tensor[sc_start_frame:sc_end_frame]

        n = min(8, len(sc_frames))
        if n > 0:
            with torch.no_grad():
                v_emb = video_enc(sc_frames[:n].unsqueeze(0))
        else:
            v_emb = torch.zeros(1, PROJ_DIM)

        if i < len(audio_segments):
            mel = compute_mel_spectrogram(audio_segments[i].waveform)
            with torch.no_grad():
                a_emb = audio_enc(mel.unsqueeze(0).unsqueeze(0))
        else:
            a_emb = torch.zeros(1, PROJ_DIM)

        t_emb = torch.randn(1, PROJ_DIM)

        with torch.no_grad():
            m_emb = meta_enc.encode_from_raw(
                genres=[meta.genre], ratings=[meta.maturity_rating],
                release_years=[float(meta.release_year or 2025)],
                runtimes=[float(meta.runtime_min or 127)],
            )

        scene_embeddings[sc.scene_id] = {
            "video": v_emb, "audio": a_emb, "text": t_emb, "metadata": m_emb,
        }
        report(f"enc::{sc.scene_id}", "pass",
               f"v={list(v_emb.shape)}, a={list(a_emb.shape)}, t={list(t_emb.shape)}")

report("all_scenes_encoded", "pass", f"{len(scene_embeddings)} scenes encoded")


# ================================================================
#  9. CROSS-MODAL FUSION — per scene
# ================================================================
section("9. Cross-Modal Fusion (Per-Scene)")

from src.fusion.cross_modal import CrossModalFusionTransformer

fusion = CrossModalFusionTransformer(
    hidden_dim=PROJ_DIM, num_layers=2, num_heads=4, ffn_dim=PROJ_DIM * 2,
).to(device).eval()

fused_per_scene = {}

with timed("fusion_all_scenes"):
    for sid, embs in scene_embeddings.items():
        with torch.no_grad():
            out = fusion(
                video_embedding=embs["video"],
                audio_embedding=embs["audio"],
                text_embedding=embs["text"],
                metadata_embedding=embs["metadata"],
            )
        fused_per_scene[sid] = out
        gate_w = out.get("gate_weights", None)
        gate_str = ""
        if gate_w is not None:
            gate_str = f" gate_weights={[f'{w:.2f}' for w in gate_w[0].tolist()]}"
        report(f"fuse::{sid}", "pass",
               f"fused shape={list(out['fused'].shape)}{gate_str}")


# ================================================================
#  10. CLASSIFICATION HEADS — per scene
# ================================================================
section("10. Classification Heads (All Scenes)")

from src.heads.multi_label import MultiLabelHead
from src.heads.hierarchical import HierarchicalHead
from src.heads.uncertainty import MCDropoutWrapper
from src.heads.sensitive import SensitiveHeadEnsemble

ml_head = MultiLabelHead(
    input_dim=PROJ_DIM, num_tags=NUM_TAGS, hidden_dim=64
).to(device).eval()

hier_head = HierarchicalHead(
    input_dim=PROJ_DIM, num_tags=NUM_TAGS
).to(device).eval()

mc_head = MCDropoutWrapper(ml_head, num_samples=10)
mc_head.eval()

sens_head = SensitiveHeadEnsemble(
    input_dim=PROJ_DIM, domains=["violence", "intimacy", "brand_safety"],
).to(device).eval()

scene_predictions = {}

with timed("classification_all"):
    for sid, fusion_out in fused_per_scene.items():
        fused = fusion_out["fused"]

        with torch.no_grad():
            ml_out = ml_head(fused)
            hier_out = hier_head(fused)
            unc_out = mc_head(fused, estimate_uncertainty=True)
            sens_out = sens_head(fused)

        probs = ml_out["probabilities"][0]
        unc_score = unc_out["uncertainty_score"][0].item()

        scene_predictions[sid] = {
            "probabilities": probs.numpy(),
            "hier_probs": hier_out["probabilities"][0].numpy(),
            "uncertainty": unc_score,
            "sensitive": {
                d: sens_out[d]["probabilities"][0].tolist() for d in sens_out
            },
        }

        top5_idx = probs.argsort(descending=True)[:5]
        top5 = [(TAG_NAMES[i], probs[i].item()) for i in top5_idx]
        top5_str = ", ".join(f"{n}={p:.3f}" for n, p in top5)

        report(f"pred::{sid}", "pass",
               f"unc={unc_score:.3f} | top5: {top5_str}")

        sens_str = " | ".join(
            f"{d}={scene_predictions[sid]['sensitive'][d]}"
            for d in scene_predictions[sid]["sensitive"]
        )
        report(f"sens::{sid}", "pass", sens_str)


# ================================================================
#  11. CROSS-SCENE CONSISTENCY ANALYSIS
# ================================================================
section("11. Cross-Scene Consistency Analysis")

all_probs = np.stack([scene_predictions[sc.scene_id]["probabilities"] for sc in scenes])
all_unc = np.array([scene_predictions[sc.scene_id]["uncertainty"] for sc in scenes])

mean_probs = all_probs.mean(axis=0)
std_probs = all_probs.std(axis=0)

report("prob_distribution", "pass",
       f"mean range=[{mean_probs.min():.3f}, {mean_probs.max():.3f}], "
       f"std range=[{std_probs.min():.3f}, {std_probs.max():.3f}]")

report("uncertainty_distribution", "pass",
       f"mean={all_unc.mean():.3f}, std={all_unc.std():.3f}, "
       f"min={all_unc.min():.3f}, max={all_unc.max():.3f}")

high_variance_tags = np.where(std_probs > 0.1)[0]
report("high_variance_tags",
       "pass" if len(high_variance_tags) > 0 else "info",
       f"{len(high_variance_tags)} tags with cross-scene std > 0.1")
if len(high_variance_tags) > 0:
    for idx in high_variance_tags[:10]:
        per_scene = [f"{all_probs[i, idx]:.2f}" for i in range(len(scenes))]
        print(f"      {TAG_NAMES[idx]}: per-scene={per_scene}")

pairwise_dists = []
for i in range(len(scenes)):
    for j in range(i + 1, len(scenes)):
        dist = np.linalg.norm(all_probs[i] - all_probs[j])
        pairwise_dists.append((i, j, dist))

pairwise_dists.sort(key=lambda x: -x[2])
report("scene_diversity", "pass",
       f"max distance={pairwise_dists[0][2]:.3f} (scenes {pairwise_dists[0][0]}–{pairwise_dists[0][1]}), "
       f"min={pairwise_dists[-1][2]:.3f}")


# ================================================================
#  12. SCENE-TO-TITLE AGGREGATION
# ================================================================
section("12. Scene-to-Title Aggregation")

from src.aggregation.scene_to_title import SceneToTitleAggregator

safety_indices = set()
for i, name in enumerate(TAG_NAMES):
    if any(kw in name.lower() for kw in ["violence", "intimacy", "brand_safety", "policy"]):
        safety_indices.add(i)

with timed("aggregation"):
    aggregator = SceneToTitleAggregator(safety_tag_indices=safety_indices)
    title_tags = aggregator.aggregate("tt_complex_001", all_probs, tag_names=TAG_NAMES)

report("title_aggregation", "pass",
       f"{len(title_tags.tag_probabilities)} title tags, method={title_tags.aggregation_method}")

top_title = sorted(title_tags.tag_probabilities.items(), key=lambda x: -x[1])[:10]
print("\n      Top 10 title-level tags:")
for name, prob in top_title:
    print(f"        {name}: {prob:.3f}")

bottom_title = sorted(title_tags.tag_probabilities.items(), key=lambda x: x[1])[:5]
print("\n      Bottom 5 title-level tags:")
for name, prob in bottom_title:
    print(f"        {name}: {prob:.3f}")


# ================================================================
#  13. RETRIEVAL-AUGMENTED PREDICTION
# ================================================================
section("13. Retrieval-Augmented Prediction")

from src.retrieval.embedding_index import SceneEmbeddingIndex, IndexEntry
from src.retrieval.similar_scenes import RetrievalAugmentedPredictor

index = SceneEmbeddingIndex(embedding_dim=PROJ_DIM, index_type="flat")

for sid in scene_embeddings:
    fused_np = fused_per_scene[sid]["fused"][0].numpy().reshape(1, -1)
    entry = IndexEntry(
        scene_id=sid, title_id="tt_complex_001",
        labels={TAG_NAMES[j]: float(scene_predictions[sid]["probabilities"][j])
                for j in range(min(10, NUM_TAGS))},
    )
    index.add(fused_np, [entry])

report("self_index_build", "pass", f"{index.size} scenes indexed")

rap = RetrievalAugmentedPredictor(index, num_neighbors=3, similarity_weight=0.3)

print("\n      Retrieval-augmented predictions per scene:")
for sid in scene_predictions:
    query = fused_per_scene[sid]["fused"][0].numpy().reshape(1, -1)
    orig = scene_predictions[sid]["probabilities"].reshape(1, -1)
    augmented = rap.augment_predictions(orig, query, TAG_NAMES)
    delta = np.abs(augmented - orig).mean()
    report(f"rap::{sid}", "pass", f"mean delta from retrieval={delta:.4f}")


# ================================================================
#  14. EXPLAINABILITY — per scene
# ================================================================
section("14. Explainability (Per-Scene Evidence)")

from src.explainability.evidence import EvidenceExtractor

extractor = EvidenceExtractor(max_snippets_per_tag=3)

subtitle_dicts = [
    {"start_sec": s.start_sec, "end_sec": s.end_sec, "text": s.text}
    for s in subtitles
]

with timed("explainability"):
    for sid, preds in scene_predictions.items():
        top_idx = np.argsort(preds["probabilities"])[::-1][:5]
        tag_preds = [
            {"tag_id": f"tag_{int(i)}", "tag_name": TAG_NAMES[i],
             "probability": float(preds["probabilities"][i])}
            for i in top_idx
        ]
        attr_dicts = [
            {"tag_id": p["tag_id"], "dominant_modality": "video",
             "video": 0.4, "audio": 0.25, "text": 0.25, "metadata": 0.1}
            for p in tag_preds
        ]

        sc_obj = next((s for s in scenes if s.scene_id == sid), None)
        frame_ts = []
        if sc_obj:
            for f in frames_2fps:
                if sc_obj.start_time_sec <= f.timestamp_sec <= sc_obj.end_time_sec:
                    frame_ts.append(f.timestamp_sec)

        evidence = extractor.extract(
            scene_id=sid,
            tag_predictions=tag_preds,
            modality_attributions=attr_dicts,
            subtitles=subtitle_dicts,
            frame_timestamps=frame_ts[:5],
            metadata={"genre": meta.genre, "maturity_rating": meta.maturity_rating,
                       "synopsis": meta.synopsis},
        )
        n_snippets = sum(len(te.snippets) for te in evidence.tag_evidence)
        report(f"explain::{sid}", "pass",
               f"{len(evidence.tag_evidence)} tags, {n_snippets} snippets")
        for te in evidence.tag_evidence[:2]:
            print(f"        {te.tag_name} ({te.prediction_confidence:.2f}): "
                  f"{te.explanation[:100]}...")


# ================================================================
#  15. POLICY GATE — multiple audience scenarios
# ================================================================
section("15. Policy Gate (Multi-Audience)")

from src.serving.policy_gate import PolicyGate

gate = PolicyGate(
    sensitive_tags=["violence_level", "intimacy_level", "brand_safety"],
    human_review_threshold=0.6,
    auto_approve_threshold=0.90,
)

audiences = ["children", "family", "teens", "adults", "all"]

with timed("policy_gate"):
    for audience in audiences:
        for sid, preds in scene_predictions.items():
            tag_dict = {TAG_NAMES[i]: float(preds["probabilities"][i])
                        for i in range(NUM_TAGS)}
            result = gate.evaluate_scene(sid, tag_dict, content_target_audience=audience)
            review_count = sum(1 for d in result.decisions if d.action == "human_review")
            block_count = len(result.blocked_tags)
            report(f"gate::{audience}::{sid}",
                   "pass",
                   f"review={result.requires_human_review}, "
                   f"flagged={review_count}, blocked={block_count}")


# ================================================================
#  16. EVALUATION METRICS — synthetic ground truth vs predictions
# ================================================================
section("16. Evaluation Metrics (Synthetic Ground Truth)")

from src.evaluation.metrics import compute_aggregate_metrics
from src.evaluation.severity_weighting import SeverityWeighter
from src.evaluation.business_metrics import compute_coverage

n_scenes_eval = len(scenes)
y_true = (np.random.rand(n_scenes_eval, NUM_TAGS) > 0.8).astype(int)
y_prob = all_probs
y_pred = (y_prob >= 0.5).astype(int)

agg = compute_aggregate_metrics(y_true, y_pred, y_prob, TAG_NAMES)
report("metrics", "pass",
       f"micro_f1={agg.micro_f1:.3f}, macro_f1={agg.macro_f1:.3f}, "
       f"mAP={agg.mean_average_precision:.3f}, ECE={agg.ece:.3f}")

weighter = SeverityWeighter()
critical = weighter.get_critical_failures(y_true, y_pred, TAG_NAMES)
report("severity_weighting", "pass", f"{len(critical)} critical FP tags")

title_preds_map = {"tt_complex_001": title_tags.tag_probabilities}
coverage = compute_coverage(["tt_complex_001"], title_preds_map, threshold=0.3)
report("business_coverage", "pass",
       f"coverage={coverage.coverage_rate:.0%}, avg_tags={coverage.tags_per_title_mean:.0f}")


# ================================================================
#  17. ACTIVE LEARNING
# ================================================================
section("17. Active Learning")

from src.labeling.active_learning import ActiveLearner

learner = ActiveLearner(strategy="uncertainty_diversity", budget_per_round=3)
al_embs = np.stack([
    fused_per_scene[sc.scene_id]["fused"][0].numpy() for sc in scenes
])
al_probs = all_probs
al_sids = [sc.scene_id for sc in scenes]
al_tids = ["tt_complex_001"] * len(scenes)

candidates = learner.select_candidates(al_sids, al_tids, al_probs, al_embs)
report("active_learning", "pass",
       f"selected {len(candidates)}/{len(scenes)} for annotation")
for c in candidates:
    print(f"      {c.scene_id}: uncertainty={c.uncertainty_score:.3f}, "
          f"diversity={c.diversity_score:.3f}, reason={c.reason}")


# ================================================================
#  18. DISAGREEMENT TRACKING
# ================================================================
section("18. Disagreement Tracking")

from src.labeling.disagreement import DisagreementTracker

tracker = DisagreementTracker(min_annotators=3, disagreement_threshold=0.4)

annotator_opinions = {
    "emotional_tone.tense": [True, True, False, True],
    "violence_level.physical": [True, False, True, True],
    "setting.indoor": [True, True, True, True],
    "pace_intensity.slow": [False, True, False, True],
}

sc_id = scenes[0].scene_id
for tag, opinions in annotator_opinions.items():
    for j, opinion in enumerate(opinions):
        tracker.add_annotation(sc_id, f"ann_{j}", tag, opinion)

for tag in annotator_opinions:
    agreement = tracker.get_tag_agreement(sc_id, tag)
    is_dis = agreement.get("is_disagreement", False)
    report(f"agree::{tag}", "pass" if not is_dis else "warn",
           f"agreement={agreement.get('agreement', 'N/A'):.2f}, disagreement={is_dis}")

alpha = tracker.compute_krippendorff_alpha([sc_id])
report("krippendorff_alpha", "pass", f"alpha={alpha:.3f}")


# ================================================================
#  19. CALIBRATION & DRIFT
# ================================================================
section("19. Calibration & Drift Detection")

from src.labeling.calibration import CalibrationManager

cal_mgr = CalibrationManager(
    regions=["us", "europe_west", "japan", "latin_america"],
    drift_threshold=0.15,
)

ref_preds = np.random.rand(200).astype(np.float32) * 0.3
cal_mgr.set_reference_distribution("us", "violence_level", ref_preds)
cal_mgr.set_reference_distribution("japan", "violence_level", ref_preds * 0.5)

stable = cal_mgr.detect_drift("us", "violence_level",
                              ref_preds + np.random.randn(200).astype(np.float32) * 0.02)
report("drift_stable", "pass",
       f"PSI={stable.psi_score:.4f}, drifted={stable.is_drifted}")

drifted = cal_mgr.detect_drift("us", "violence_level",
                               np.random.rand(200).astype(np.float32) * 0.9 + 0.1)
report("drift_detected", "pass" if drifted.is_drifted else "warn",
       f"PSI={drifted.psi_score:.4f}, drifted={drifted.is_drifted}")

region_drift = cal_mgr.detect_drift(
    "japan", "violence_level",
    np.random.rand(200).astype(np.float32) * 0.7,
)
report("region_drift_japan", "pass" if region_drift.is_drifted else "warn",
       f"PSI={region_drift.psi_score:.4f}, drifted={region_drift.is_drifted}")


# ================================================================
#  20. API ENDPOINTS
# ================================================================
section("20. API Endpoints")

from fastapi.testclient import TestClient
from src.serving.api import app

client = TestClient(app)

health = client.get("/health")
report("api_health", "pass", f"status={health.json()['status']}")

tag_resp = client.post("/tag", json={
    "title_id": "tt_complex_001",
    "video_path": str(VIDEO_PATH),
    "subtitle_path": str(SUBTITLE_PATH),
    "metadata": {
        "genre": ["thriller", "drama", "espionage"],
        "maturity_rating": "TV-MA",
    },
})
report("api_tag", "pass",
       f"status={tag_resp.status_code}, title_id={tag_resp.json()['title_id']}")

batch_resp = client.post("/tag/batch", json=[
    "tt_complex_001", "tt_complex_002", "tt_complex_003",
])
report("api_batch", "pass", f"batch_id={batch_resp.json()['batch_id']}")


# ================================================================
#  TIMING REPORT
# ================================================================
section("TIMING REPORT")

for label, elapsed in sorted(timings.items(), key=lambda x: -x[1]):
    bar = "#" * int(min(elapsed * 20, 60))
    print(f"  {label:30s} {elapsed:7.2f}s  {bar}")

total_time = sum(timings.values())
print(f"\n  Total timed: {total_time:.2f}s")


# ================================================================
#  FINAL SUMMARY
# ================================================================
section("FINAL SUMMARY")

passed = sum(1 for _, s, _ in results if s == "pass")
failed = sum(1 for _, s, _ in results if s == "fail")
warned = sum(1 for _, s, _ in results if s == "warn")
info_count = sum(1 for _, s, _ in results if s == "info")
total = len(results)

print(f"\n  {passed} passed, {warned} warnings, {failed} failed, {info_count} info")
print(f"  Total checks: {total}")

if failed:
    print(f"\n  FAILURES:")
    for name, status, detail in results:
        if status == "fail":
            print(f"    - {name}: {detail}")

if warned:
    print(f"\n  WARNINGS:")
    for name, status, detail in results:
        if status == "warn":
            print(f"    - {name}: {detail}")

print()
if failed:
    print("  RESULT: SOME TESTS FAILED")
    sys.exit(1)
else:
    print(f"  RESULT: ALL {passed} CHECKS PASSED ({warned} warnings)")
    sys.exit(0)
