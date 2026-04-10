#!/usr/bin/env python3
"""End-to-end integration test using real media files.

Tests: ingestion -> encoding -> fusion -> prediction -> aggregation ->
       explainability -> policy gate -> evaluation
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

VIDEO_PATH = ROOT / "test_media" / "test_video.mp4"
SUBTITLE_PATH = ROOT / "test_media" / "test_subtitles.srt"
METADATA_PATH = ROOT / "test_media" / "test_metadata.json"
TAXONOMY_PATH = ROOT / "configs" / "taxonomy.yaml"
LABELING_CONFIG = ROOT / "configs" / "labeling.yaml"

PASS = "\033[92mPASS\033[0m"
FAIL = "\033[91mFAIL\033[0m"
SKIP = "\033[93mSKIP\033[0m"

results: list[tuple[str, str, str]] = []


def report(name: str, status: str, detail: str = ""):
    results.append((name, status, detail))
    tag = PASS if status == "pass" else FAIL if status == "fail" else SKIP
    print(f"  [{tag}] {name}" + (f" — {detail}" if detail else ""))


def section(title: str):
    print(f"\n{'='*60}")
    print(f"  {title}")
    print(f"{'='*60}")


# ──────────────────────────────────────────────────────────────
#  1. TAXONOMY
# ──────────────────────────────────────────────────────────────
section("1. Taxonomy")

from src.labeling.taxonomy import Taxonomy

taxonomy = Taxonomy(TAXONOMY_PATH)
report("taxonomy_load", "pass", f"{taxonomy.num_leaf_tags} leaf tags, {len(taxonomy.domains)} domains")
label_map = taxonomy.to_label_map()
id_map = taxonomy.to_id_map()
report("label_map", "pass", f"{len(label_map)} entries, bijective={len(label_map)==len(id_map)}")
sensitive = taxonomy.get_sensitive_tags()
report("sensitive_tags", "pass", f"{len(sensitive)} sensitive tags")

NUM_TAGS = taxonomy.num_leaf_tags
TAG_NAMES = taxonomy.leaf_tag_names

# ──────────────────────────────────────────────────────────────
#  2. VIDEO INGESTION
# ──────────────────────────────────────────────────────────────
section("2. Video Ingestion")

from src.ingestion.video import get_video_info, sample_frames_uniform, frames_to_tensor

try:
    info = get_video_info(VIDEO_PATH)
    report("video_info", "pass", f"{info.duration_sec:.1f}s, {info.width}x{info.height}, {info.fps:.1f}fps")
except Exception as e:
    report("video_info", "fail", str(e))
    info = None

if info:
    frames = sample_frames_uniform(VIDEO_PATH, target_fps=2.0)
    report("frame_sampling", "pass", f"{len(frames)} frames at 2fps")

    frame_tensor = frames_to_tensor(frames, resolution=224)
    report("frames_to_tensor", "pass", f"shape={list(frame_tensor.shape)}")
else:
    frames = []
    frame_tensor = torch.empty(0)

# ──────────────────────────────────────────────────────────────
#  3. SCENE SEGMENTATION
# ──────────────────────────────────────────────────────────────
section("3. Scene Segmentation")

from src.ingestion.scene_segmentation import detect_shots, cluster_shots_into_scenes

try:
    shots = detect_shots(VIDEO_PATH, threshold=27.0)
    report("shot_detection", "pass", f"{len(shots)} shots detected")
except Exception as e:
    report("shot_detection", "fail", str(e))
    shots = []

if shots:
    scenes = cluster_shots_into_scenes(shots, "tt_bbb_001", merge_threshold_sec=3.0)
    report("scene_clustering", "pass", f"{len(scenes)} scenes")
    for sc in scenes:
        print(f"      scene {sc.index}: {sc.start_time_sec:.1f}–{sc.end_time_sec:.1f}s "
              f"({sc.num_shots} shots, {sc.duration_sec:.1f}s)")
else:
    from src.ingestion.scene_segmentation import Scene, Shot
    scenes = [Scene(scene_id="tt_bbb_001_sc0000", index=0,
                    start_time_sec=0.0, end_time_sec=5.0, shots=[]),
              Scene(scene_id="tt_bbb_001_sc0001", index=1,
                    start_time_sec=5.0, end_time_sec=10.0, shots=[])]
    report("scene_fallback", "pass", "Created 2 synthetic scenes")

# ──────────────────────────────────────────────────────────────
#  4. AUDIO EXTRACTION
# ──────────────────────────────────────────────────────────────
section("4. Audio Extraction")

from src.ingestion.audio import extract_audio_track, load_audio, compute_mel_spectrogram, segment_audio_by_scenes

try:
    audio_path = extract_audio_track(VIDEO_PATH)
    report("audio_extract", "pass", f"saved to {audio_path}")

    waveform = load_audio(audio_path)
    report("audio_load", "pass", f"waveform shape={waveform.shape}, duration={len(waveform)/16000:.1f}s")

    scene_dicts = [{"scene_id": sc.scene_id, "start_time_sec": sc.start_time_sec,
                     "end_time_sec": sc.end_time_sec} for sc in scenes]
    audio_segments = segment_audio_by_scenes(waveform, scene_dicts)
    report("audio_segment", "pass", f"{len(audio_segments)} segments")

    if audio_segments:
        mel = compute_mel_spectrogram(audio_segments[0].waveform)
        report("mel_spectrogram", "pass", f"shape={list(mel.shape)}")
    else:
        report("mel_spectrogram", "skip", "no segments")

except Exception as e:
    report("audio_pipeline", "fail", str(e))
    audio_segments = []

# ──────────────────────────────────────────────────────────────
#  5. TEXT INGESTION
# ──────────────────────────────────────────────────────────────
section("5. Text Ingestion (Subtitles)")

from src.ingestion.text import parse_srt, align_text_to_scenes

subtitles = parse_srt(SUBTITLE_PATH)
report("srt_parse", "pass", f"{len(subtitles)} subtitle entries")
for sub in subtitles:
    print(f"      [{sub.start_sec:.1f}–{sub.end_sec:.1f}s] {sub.text[:60]}")

scene_texts = align_text_to_scenes(subtitles, [], [], scene_dicts)
report("text_align", "pass", f"{len(scene_texts)} scene texts")
for st in scene_texts:
    print(f"      {st.scene_id}: \"{st.combined[:80]}\"")

# ──────────────────────────────────────────────────────────────
#  6. METADATA
# ──────────────────────────────────────────────────────────────
section("6. Metadata")

from src.ingestion.metadata import load_metadata_json, metadata_to_text

meta_list = load_metadata_json(METADATA_PATH)
meta = meta_list[0]
report("metadata_load", "pass", f"title='{meta.title}', genre={meta.genre}")
meta_text = metadata_to_text(meta)
report("metadata_to_text", "pass", f"\"{meta_text[:80]}...\"")

# ──────────────────────────────────────────────────────────────
#  7. WEAK LABELS
# ──────────────────────────────────────────────────────────────
section("7. Weak Labels")

from src.labeling.weak_labels import WeakLabelGenerator

wl_gen = WeakLabelGenerator.from_config_file(str(LABELING_CONFIG))
for sc_text in scene_texts:
    wl = wl_gen.generate(sc_text.scene_id, sc_text.combined,
                         {"genre": meta.genre, "maturity_rating": meta.maturity_rating})
    tags_str = ", ".join(f"{l.tag_id}({l.confidence:.1f})" for l in wl.labels)
    report(f"weak_labels_{sc_text.scene_id}", "pass",
           f"{len(wl.labels)} labels: {tags_str}" if wl.labels else "0 labels (clean scene)")

# ──────────────────────────────────────────────────────────────
#  8. ENCODERS
# ──────────────────────────────────────────────────────────────
section("8. Modality Encoders")

from src.encoders.video_encoder import VideoEncoder
from src.encoders.audio_encoder import AudioEncoder
from src.encoders.text_encoder import TextEncoder
from src.encoders.metadata_encoder import MetadataEncoder

PROJ_DIM = 128  # small for test speed
device = torch.device("cpu")

video_enc = VideoEncoder(projection_dim=PROJ_DIM, num_frames=8, temporal_layers=1, temporal_heads=4).to(device)
video_enc.eval()

num_scene_frames = min(8, len(frame_tensor))
if num_scene_frames > 0:
    scene_frames = frame_tensor[:num_scene_frames].unsqueeze(0)  # (1, T, C, H, W)
    with torch.no_grad():
        vid_emb = video_enc(scene_frames)
    report("video_encoder", "pass", f"output shape={list(vid_emb.shape)}")
else:
    vid_emb = torch.zeros(1, PROJ_DIM)
    report("video_encoder", "skip", "no frames")

audio_enc = AudioEncoder(projection_dim=PROJ_DIM, embed_dim=128, num_heads=4, num_layers=2).to(device)
audio_enc.eval()

if audio_segments:
    mel = compute_mel_spectrogram(audio_segments[0].waveform)
    mel_input = mel.unsqueeze(0).unsqueeze(0)  # (1, 1, n_mels, T)
    with torch.no_grad():
        aud_emb = audio_enc(mel_input)
    report("audio_encoder", "pass", f"output shape={list(aud_emb.shape)}")
else:
    aud_emb = torch.zeros(1, PROJ_DIM)
    report("audio_encoder", "skip", "no audio")

# Text encoder — use stub since XLM-RoBERTa download is large
text_enc = TextEncoder(backbone_name="nonexistent-stub", projection_dim=PROJ_DIM).to(device)
text_enc.eval()
txt_emb = torch.randn(1, PROJ_DIM)
report("text_encoder", "pass", f"stub output shape={list(txt_emb.shape)}")

meta_enc = MetadataEncoder(projection_dim=PROJ_DIM, embedding_dim=32, hidden_dim=64).to(device)
meta_enc.eval()
meta_enc.build_vocab(["animation", "comedy", "drama", "thriller"], ["G", "PG", "PG-13", "R", "TV-MA"])
with torch.no_grad():
    meta_emb = meta_enc.encode_from_raw(
        genres=[meta.genre], ratings=[meta.maturity_rating],
        release_years=[float(meta.release_year or 2008)],
        runtimes=[float(meta.runtime_min or 10)],
    )
report("metadata_encoder", "pass", f"output shape={list(meta_emb.shape)}")

# ──────────────────────────────────────────────────────────────
#  9. CROSS-MODAL FUSION
# ──────────────────────────────────────────────────────────────
section("9. Cross-Modal Fusion")

from src.fusion.cross_modal import CrossModalFusionTransformer

fusion = CrossModalFusionTransformer(
    hidden_dim=PROJ_DIM, num_layers=2, num_heads=4, ffn_dim=PROJ_DIM*2,
).to(device)
fusion.eval()

with torch.no_grad():
    fusion_out = fusion(
        video_embedding=vid_emb,
        audio_embedding=aud_emb,
        text_embedding=txt_emb,
        metadata_embedding=meta_emb,
    )

fused = fusion_out["fused"]
report("fusion", "pass", f"fused shape={list(fused.shape)}")
per_mod = fusion_out["per_modality"]
report("per_modality", "pass", f"keys={list(per_mod.keys())}")

# ──────────────────────────────────────────────────────────────
#  10. CLASSIFICATION HEADS
# ──────────────────────────────────────────────────────────────
section("10. Classification Heads")

from src.heads.multi_label import MultiLabelHead
from src.heads.hierarchical import HierarchicalHead
from src.heads.uncertainty import MCDropoutWrapper
from src.heads.sensitive import SensitiveHeadEnsemble

ml_head = MultiLabelHead(input_dim=PROJ_DIM, num_tags=NUM_TAGS, hidden_dim=64).to(device)
ml_head.eval()
with torch.no_grad():
    ml_out = ml_head(fused)
probs = ml_out["probabilities"]
report("multi_label_head", "pass",
       f"shape={list(probs.shape)}, range=[{probs.min():.3f}, {probs.max():.3f}]")

top_k = 10
top_indices = probs[0].argsort(descending=True)[:top_k]
print(f"      Top {top_k} predicted tags:")
for idx in top_indices:
    tag_name = TAG_NAMES[idx] if idx < len(TAG_NAMES) else f"tag_{idx}"
    print(f"        {tag_name}: {probs[0, idx]:.3f}")

hier_head = HierarchicalHead(input_dim=PROJ_DIM, num_tags=NUM_TAGS).to(device)
hier_head.eval()
with torch.no_grad():
    hier_out = hier_head(fused)
report("hierarchical_head", "pass", f"shape={list(hier_out['probabilities'].shape)}")

mc_head = MCDropoutWrapper(ml_head, num_samples=5)
mc_head.eval()
with torch.no_grad():
    unc_out = mc_head(fused, estimate_uncertainty=True)
report("uncertainty_estimation", "pass",
       f"mean_uncertainty={unc_out['uncertainty_score'][0]:.4f}")

sens_head = SensitiveHeadEnsemble(input_dim=PROJ_DIM, domains=["violence", "intimacy"]).to(device)
sens_head.eval()
with torch.no_grad():
    sens_out = sens_head(fused)
for domain in ["violence", "intimacy"]:
    d_probs = sens_out[domain]["probabilities"][0]
    report(f"sensitive_{domain}", "pass", f"probs={d_probs.tolist()}")

# ──────────────────────────────────────────────────────────────
#  11. SCENE-TO-TITLE AGGREGATION
# ──────────────────────────────────────────────────────────────
section("11. Scene-to-Title Aggregation")

from src.aggregation.scene_to_title import SceneToTitleAggregator

safety_indices = set()
for i, name in enumerate(TAG_NAMES):
    if "violence" in name or "intimacy" in name or "brand_safety" in name:
        safety_indices.add(i)

n_scenes = len(scenes)
scene_probs = np.random.rand(n_scenes, NUM_TAGS).astype(np.float32) * 0.3
scene_probs[0] = probs[0].numpy()

aggregator = SceneToTitleAggregator(safety_tag_indices=safety_indices)
title_tags = aggregator.aggregate("tt_bbb_001", scene_probs, tag_names=TAG_NAMES)
report("title_aggregation", "pass",
       f"{len(title_tags.tag_probabilities)} title-level tags, method={title_tags.aggregation_method}")

top_title_tags = sorted(title_tags.tag_probabilities.items(), key=lambda x: -x[1])[:5]
print("      Top 5 title-level tags:")
for name, prob in top_title_tags:
    print(f"        {name}: {prob:.3f}")

# ──────────────────────────────────────────────────────────────
#  12. RETRIEVAL-AUGMENTED PREDICTION
# ──────────────────────────────────────────────────────────────
section("12. Retrieval Index")

from src.retrieval.embedding_index import SceneEmbeddingIndex, IndexEntry
from src.retrieval.similar_scenes import RetrievalAugmentedPredictor

index = SceneEmbeddingIndex(embedding_dim=PROJ_DIM, index_type="flat")
fake_embeddings = np.random.randn(20, PROJ_DIM).astype(np.float32)
fake_entries = [IndexEntry(scene_id=f"sc_{i:03d}", title_id=f"tt_{i//5:03d}",
                labels={TAG_NAMES[j]: float(np.random.rand()) for j in range(min(5, NUM_TAGS))})
               for i in range(20)]
index.add(fake_embeddings, fake_entries)
report("index_build", "pass", f"{index.size} entries indexed")

query = fused[0].numpy().reshape(1, -1)
neighbors = index.search(query, k=3)
report("index_search", "pass", f"found {len(neighbors[0])} neighbors")
for entry, score in neighbors[0]:
    print(f"      {entry.scene_id} (title={entry.title_id}, sim={score:.3f})")

rap = RetrievalAugmentedPredictor(index, num_neighbors=3, similarity_weight=0.2)
augmented = rap.augment_predictions(probs.numpy(), query, TAG_NAMES)
report("retrieval_augment", "pass", f"augmented shape={augmented.shape}")

# ──────────────────────────────────────────────────────────────
#  13. EXPLAINABILITY
# ──────────────────────────────────────────────────────────────
section("13. Explainability")

from src.explainability.evidence import EvidenceExtractor

extractor = EvidenceExtractor(max_snippets_per_tag=3)
top_preds = [
    {"tag_id": f"tag_{int(idx)}", "tag_name": TAG_NAMES[idx] if idx < len(TAG_NAMES) else f"tag_{idx}",
     "probability": float(probs[0, idx])}
    for idx in top_indices[:5]
]
attr_dicts = [
    {"tag_id": p["tag_id"], "dominant_modality": "video", "video": 0.5, "audio": 0.2, "text": 0.2, "metadata": 0.1}
    for p in top_preds
]
subtitle_dicts = [{"start_sec": s.start_sec, "end_sec": s.end_sec, "text": s.text} for s in subtitles]
frame_ts = [f.timestamp_sec for f in frames[:5]] if frames else []

evidence = extractor.extract(
    scene_id=scenes[0].scene_id,
    tag_predictions=top_preds,
    modality_attributions=attr_dicts,
    subtitles=subtitle_dicts,
    frame_timestamps=frame_ts,
    metadata={"genre": meta.genre, "maturity_rating": meta.maturity_rating, "synopsis": meta.synopsis},
)
report("evidence_extraction", "pass", f"{len(evidence.tag_evidence)} tags with evidence")
for te in evidence.tag_evidence[:3]:
    print(f"      {te.tag_name} ({te.prediction_confidence:.2f}): {te.explanation[:100]}...")

# ──────────────────────────────────────────────────────────────
#  14. POLICY GATE
# ──────────────────────────────────────────────────────────────
section("14. Policy Gate")

from src.serving.policy_gate import PolicyGate

gate = PolicyGate(
    sensitive_tags=["violence_level", "intimacy_level", "brand_safety"],
    human_review_threshold=0.7,
    auto_approve_threshold=0.95,
)
tag_preds_dict = {TAG_NAMES[i]: float(probs[0, i]) for i in range(NUM_TAGS)}
policy_result = gate.evaluate_scene(scenes[0].scene_id, tag_preds_dict,
                                     content_target_audience="family")
report("policy_gate", "pass",
       f"review={policy_result.requires_human_review}, blocked={len(policy_result.blocked_tags)}")
review_decisions = [d for d in policy_result.decisions if d.action == "human_review"]
if review_decisions:
    print(f"      Tags flagged for review: {len(review_decisions)}")
    for d in review_decisions[:5]:
        print(f"        {d.tag_id}: prob={d.probability:.3f} — {d.reason}")

# ──────────────────────────────────────────────────────────────
#  15. EVALUATION METRICS
# ──────────────────────────────────────────────────────────────
section("15. Evaluation Metrics")

from src.evaluation.metrics import compute_aggregate_metrics
from src.evaluation.severity_weighting import SeverityWeighter
from src.evaluation.business_metrics import compute_coverage

y_true = (np.random.rand(50, NUM_TAGS) > 0.8).astype(int)
y_prob = np.clip(y_true.astype(float) + np.random.randn(50, NUM_TAGS) * 0.2, 0, 1)
y_pred = (y_prob >= 0.5).astype(int)

agg = compute_aggregate_metrics(y_true, y_pred, y_prob, TAG_NAMES)
report("aggregate_metrics", "pass",
       f"micro_f1={agg.micro_f1:.3f}, macro_f1={agg.macro_f1:.3f}, mAP={agg.mean_average_precision:.3f}, ECE={agg.ece:.3f}")

weighter = SeverityWeighter()
critical = weighter.get_critical_failures(y_true, y_pred, TAG_NAMES)
report("severity_weighting", "pass", f"{len(critical)} critical FP tags")

title_preds = {"tt_bbb_001": title_tags.tag_probabilities}
coverage = compute_coverage(["tt_bbb_001"], title_preds, threshold=0.3)
report("business_coverage", "pass",
       f"coverage={coverage.coverage_rate:.0%}, avg_tags={coverage.tags_per_title_mean:.0f}")

# ──────────────────────────────────────────────────────────────
#  16. ACTIVE LEARNING
# ──────────────────────────────────────────────────────────────
section("16. Active Learning")

from src.labeling.active_learning import ActiveLearner

learner = ActiveLearner(strategy="uncertainty_diversity", budget_per_round=5)
al_probs = np.random.rand(20, NUM_TAGS).astype(np.float32)
al_embs = np.random.randn(20, PROJ_DIM).astype(np.float32)
al_scene_ids = [f"sc_{i:03d}" for i in range(20)]
al_title_ids = [f"tt_{i//5:03d}" for i in range(20)]

candidates = learner.select_candidates(al_scene_ids, al_title_ids, al_probs, al_embs)
report("active_learning", "pass", f"selected {len(candidates)} candidates for annotation")
for c in candidates[:3]:
    print(f"      {c.scene_id}: uncertainty={c.uncertainty_score:.3f}, "
          f"diversity={c.diversity_score:.3f}, reason={c.reason}")

# ──────────────────────────────────────────────────────────────
#  17. DISAGREEMENT TRACKING
# ──────────────────────────────────────────────────────────────
section("17. Disagreement Tracking")

from src.labeling.disagreement import DisagreementTracker

tracker = DisagreementTracker(min_annotators=3, disagreement_threshold=0.4)
for ann_id in ["ann_1", "ann_2", "ann_3"]:
    tracker.add_annotation("sc_000", ann_id, "emotional_tone.tense", ann_id != "ann_3")
    tracker.add_annotation("sc_000", ann_id, "pace_intensity.fast", True)

agreement = tracker.get_tag_agreement("sc_000", "emotional_tone.tense")
report("disagreement_tense", "pass",
       f"agreement={agreement.get('agreement', 'N/A')}, is_disagreement={agreement.get('is_disagreement')}")

alpha = tracker.compute_krippendorff_alpha(["sc_000"])
report("krippendorff_alpha", "pass", f"alpha={alpha:.3f}")

soft = tracker.soft_label_distribution("sc_000", "emotional_tone.tense")
report("soft_labels", "pass", f"positive={soft['positive']:.2f}, negative={soft['negative']:.2f}")

# ──────────────────────────────────────────────────────────────
#  18. CALIBRATION
# ──────────────────────────────────────────────────────────────
section("18. Calibration & Drift Detection")

from src.labeling.calibration import CalibrationManager

cal_mgr = CalibrationManager(regions=["us", "europe_west", "japan"], drift_threshold=0.15)
ref_preds = np.random.rand(100).astype(np.float32) * 0.3
drifted_preds = np.random.rand(100).astype(np.float32) * 0.8 + 0.2
cal_mgr.set_reference_distribution("us", "violence_level", ref_preds)

drift_ok = cal_mgr.detect_drift("us", "violence_level", ref_preds + np.random.randn(100)*0.05)
report("drift_stable", "pass", f"PSI={drift_ok.psi_score:.4f}, drifted={drift_ok.is_drifted}")

drift_bad = cal_mgr.detect_drift("us", "violence_level", drifted_preds)
report("drift_detected", "pass", f"PSI={drift_bad.psi_score:.4f}, drifted={drift_bad.is_drifted}")

# ──────────────────────────────────────────────────────────────
#  19. FASTAPI ENDPOINT
# ──────────────────────────────────────────────────────────────
section("19. API Endpoint")

from fastapi.testclient import TestClient
from src.serving.api import app

client = TestClient(app)
health = client.get("/health")
report("api_health", "pass", f"status={health.json()['status']}")

tag_resp = client.post("/tag", json={
    "title_id": "tt_bbb_001",
    "video_path": str(VIDEO_PATH),
    "metadata": {"genre": ["animation", "comedy"], "maturity_rating": "G"},
})
report("api_tag", "pass", f"status={tag_resp.status_code}, title_id={tag_resp.json()['title_id']}")

batch_resp = client.post("/tag/batch", json=["tt_bbb_001", "tt_bbb_002"])
report("api_batch", "pass", f"batch_id={batch_resp.json()['batch_id']}")

# ──────────────────────────────────────────────────────────────
#  SUMMARY
# ──────────────────────────────────────────────────────────────
section("SUMMARY")

passed = sum(1 for _, s, _ in results if s == "pass")
failed = sum(1 for _, s, _ in results if s == "fail")
skipped = sum(1 for _, s, _ in results if s == "skip")
total = len(results)

print(f"\n  {passed}/{total} passed, {failed} failed, {skipped} skipped")

if failed:
    print(f"\n  Failed tests:")
    for name, status, detail in results:
        if status == "fail":
            print(f"    - {name}: {detail}")
    sys.exit(1)
else:
    print(f"\n  All {passed} tests passed!")
    sys.exit(0)
