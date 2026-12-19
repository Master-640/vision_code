"""Run the frozen CREMA-D face–voice dynamic-fusion exploration.

Preregistration: docs/02_软件与算法/prereg_multimodal_dynamic_fusion_20261218.md
Run with the repository venv:
    .venv/Scripts/python.exe -X utf8 src/scripts/multimodal_dynamic_fusion.py
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import sys
import time
import wave
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from face_demo.aligner import align_face  # noqa: E402
from face_demo.detector import FaceDetector  # noqa: E402
from face_demo.embedder import FaceEmbedder  # noqa: E402
from face_demo.multimodal_fusion import (  # noqa: E402
    accept_threshold,
    det_curve,
    fit_logistic,
    normalized_weights,
    paired_cluster_bootstrap,
    roc_auc,
    standardized_quality,
    top1_scores,
)
from face_demo.protocol_extension import pose_quality  # noqa: E402

OUT = ROOT / "outputs" / "multimodal_dynamic_fusion_20261218"
PAYLOAD = ROOT / "data" / "crema_d_exploratory" / "payload"
META = ROOT / "data" / "crema_d_exploratory" / "repo"
PREREG = ROOT / "docs" / "02_软件与算法" / "prereg_multimodal_dynamic_fusion_20261218.md"
MANIFEST = OUT / "split_manifest.json"
MANIFEST_SHA256 = "ed9257c2d41bafa0573c740967fd70b79310ddaeff1e27866c3d80f4ada6033a"
VOICE_MODEL = ROOT / "assets" / "models" / "wespeaker_en_voxceleb_resnet34_LM.onnx"
VOICE_SHA256 = "ce2c5db3fb2c438f1d58de35577c951bc27ea0d41ef74968de4a480a1a59e39b"
SEED = 20261218
BOOTSTRAPS = 2000
ALPHA = 0.01
SECONDARY_ALPHA = 0.05
WEIGHT_GRID = np.round(np.arange(0.0, 1.0001, 0.05), 2)
FACE_FEATURE_NAMES = ["det_score", "sqrt_area", "pose_score", "log_sharpness"]
VOICE_FEATURE_NAMES = ["log_duration", "rms_db", "clip_fraction", "speech_ratio", "dynamic_range_db"]
METHODS = ["face_only", "voice_only", "equal", "fixed_weight", "dynamic"]
CLIP_COUNT = 7442


def file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def read_csv_rows(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        raise ValueError(f"refusing to write an empty CSV: {path}")
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def make_split_manifest() -> dict:
    """Recreate the frozen identity/clip manifest from metadata only."""
    meta = read_csv_rows(META / "VideoDemographics.csv")
    ids = sorted(int(row["ActorID"]) for row in meta)
    clips = {
        actor: sorted(path.stem for path in (META / "VideoFlash").glob(f"{actor}_*.flv"))
        for actor in ids
    }
    rng = np.random.default_rng(20261229)
    permutation = rng.permutation(ids)
    calibration = set(map(int, permutation[:32]))
    test = set(ids) - calibration
    calibration_perm = rng.permutation(sorted(calibration))
    cal_known = set(map(int, calibration_perm[:16]))
    cal_unknown = calibration - cal_known
    test_perm = rng.permutation(sorted(test))
    test_known = set(map(int, test_perm[:30]))
    test_unknown = test - test_known
    roles = {
        "cal_known": sorted(cal_known),
        "cal_unknown": sorted(cal_unknown),
        "test_known": sorted(test_known),
        "test_unknown": sorted(test_unknown),
    }
    enrollments: dict[str, list[str]] = {}
    probes: dict[str, list[str]] = {}
    for role in ("cal_known", "test_known"):
        for actor in roles[role]:
            names = clips[actor]
            n = len(names)
            indices = [0, n // 3, (2 * n) // 3]
            enrollments[str(actor)] = [names[i] + ".flv" for i in indices]
            probes[str(actor)] = [name + ".flv" for i, name in enumerate(names) if i not in indices]
    for role in ("cal_unknown", "test_unknown"):
        for actor in roles[role]:
            probes[str(actor)] = [name + ".flv" for name in clips[actor]]
    return {
        "dataset": "CREMA-D",
        "seed": 20261229,
        "n_actors": len(ids),
        "roles": roles,
        "enrollment_rule": "sorted clip basenames; indices floor(k*n/3), k=0,1,2",
        "enrollments": enrollments,
        "probes": probes,
    }


def load_manifest() -> dict:
    if not MANIFEST.exists():
        MANIFEST.write_text(json.dumps(make_split_manifest(), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    digest = file_hash(MANIFEST)
    if digest != MANIFEST_SHA256:
        raise AssertionError(f"split manifest changed: {digest}")
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    if sum(len(group) for group in manifest["roles"].values()) != 91 or len(manifest["probes"]) != 91:
        raise AssertionError("unexpected frozen split manifest")
    return manifest


def audio_embedding(samples: np.ndarray, extractor) -> np.ndarray:
    stream = extractor.create_stream()
    stream.accept_waveform(16000, samples)
    stream.input_finished()
    if not extractor.is_ready(stream):
        raise ValueError("speaker extractor is not ready")
    embedding = np.asarray(extractor.compute(stream), dtype=np.float32).reshape(-1)
    norm = float(np.linalg.norm(embedding))
    if not np.isfinite(norm) or norm < 1e-6:
        raise ValueError("voice embedding has invalid norm")
    return (embedding / norm).astype(np.float32)


def audio_features(samples: np.ndarray, sample_rate: int) -> np.ndarray:
    if sample_rate != 16000 or len(samples) < 400:
        raise ValueError("invalid audio format or duration")
    windows = np.lib.stride_tricks.sliding_window_view(samples, 400)[::160]
    frame_rms = np.sqrt(np.mean(windows.astype(np.float64) ** 2, axis=1) + 1e-12)
    q10, q95 = np.quantile(frame_rms, [0.10, 0.95])
    threshold = max(0.005, 3.0 * float(q10))
    speech_ratio = float(np.mean(frame_rms > threshold))
    dynamic_range_db = 20.0 * math.log10((float(q95) + 1e-6) / (float(q10) + 1e-6))
    rms = float(np.sqrt(np.mean(samples.astype(np.float64) ** 2)))
    return np.asarray([
        math.log(len(samples) / sample_rate),
        20.0 * math.log10(rms + 1e-9),
        float(np.mean(np.abs(samples) >= 0.999)),
        speech_ratio,
        dynamic_range_db,
    ], dtype=np.float32)


def empty_features() -> tuple[np.ndarray, np.ndarray]:
    return np.full(len(FACE_FEATURE_NAMES), np.nan, dtype=np.float32), np.full(len(VOICE_FEATURE_NAMES), np.nan, dtype=np.float32)


def extract_all() -> None:
    started = time.time()
    clip_paths = sorted((PAYLOAD / "VideoFlash").glob("*.flv"))
    audio_paths = sorted((PAYLOAD / "AudioWAV").glob("*.wav"))
    if len(clip_paths) != CLIP_COUNT or len(audio_paths) != CLIP_COUNT:
        raise AssertionError(f"payload incomplete: video={len(clip_paths)} audio={len(audio_paths)}")
    if {p.stem for p in clip_paths} != {p.stem for p in audio_paths}:
        raise AssertionError("audio/video clip stems do not match")

    detector = FaceDetector()
    embedder = FaceEmbedder()
    import sherpa_onnx

    extractor = sherpa_onnx.SpeakerEmbeddingExtractor(
        sherpa_onnx.SpeakerEmbeddingExtractorConfig(
            model=str(VOICE_MODEL), num_threads=4, debug=False, provider="cpu"
        )
    )
    clip_ids = [path.stem for path in clip_paths]
    face_embeddings = np.zeros((len(clip_ids), 512), dtype=np.float32)
    voice_embeddings = np.zeros((len(clip_ids), 256), dtype=np.float32)
    face_valid = np.zeros(len(clip_ids), dtype=bool)
    voice_valid = np.zeros(len(clip_ids), dtype=bool)
    face_features = np.full((len(clip_ids), len(FACE_FEATURE_NAMES)), np.nan, dtype=np.float32)
    voice_features = np.full((len(clip_ids), len(VOICE_FEATURE_NAMES)), np.nan, dtype=np.float32)
    rows: list[dict] = []
    errors: list[dict] = []
    for index, video_path in enumerate(clip_paths):
        stem = video_path.stem
        audio_path = PAYLOAD / "AudioWAV" / f"{stem}.wav"
        row = {
            "clip_id": stem, "actor_id": stem.split("_")[0],
            "face_valid": False, "voice_valid": False,
            "det_score": "", "area_fraction": "", "yaw": "", "roll": "",
            "laplacian_variance": "", "pose_score": "",
            "duration_s": "", "rms_db": "", "clip_fraction": "", "speech_ratio": "",
            "dynamic_range_db": "", "frame_index": "",
            **{name: "" for name in FACE_FEATURE_NAMES},
            **{name: "" for name in VOICE_FEATURE_NAMES},
            "face_error": "", "voice_error": "",
        }
        # Face: deterministic middle frame; if seeking fails, read to the same index.
        try:
            capture = cv2.VideoCapture(str(video_path))
            if not capture.isOpened():
                raise ValueError("cannot open video")
            n_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
            frame_index = n_frames // 2 if n_frames > 0 else 0
            ok, frame = capture.read() if n_frames <= 0 else (False, None)
            if n_frames > 0:
                if capture.set(cv2.CAP_PROP_POS_FRAMES, frame_index):
                    ok, frame = capture.read()
                if not ok and frame is None:
                    capture.release()
                    capture = cv2.VideoCapture(str(video_path))
                    for _ in range(frame_index + 1):
                        ok, frame = capture.read()
                        if not ok:
                            break
            capture.release()
            if not ok or frame is None:
                raise ValueError("cannot read middle frame")
            faces = detector.detect(frame)
            if not faces:
                raise ValueError("no face detected in middle frame")
            face = max(faces, key=lambda item: int(item["bbox"][2]) * int(item["bbox"][3]))
            aligned = align_face(frame, face["landmarks"])
            embedding = embedder.embed(aligned)
            yaw, roll = pose_quality(face["landmarks"])
            height, width = frame.shape[:2]
            x, y, bw, bh = [float(value) for value in face["bbox"]]
            area = bw * bh / float(height * width)
            gray = cv2.cvtColor(aligned, cv2.COLOR_BGR2GRAY).astype(np.float32)
            lap = float(cv2.Laplacian(gray, cv2.CV_32F).var())
            pose_score = math.exp(-0.5 * (yaw / 0.20) ** 2 - 0.5 * (roll / 0.20) ** 2)
            features = np.asarray([face["score"], math.sqrt(area), pose_score, math.log1p(lap)], dtype=np.float32)
            if not np.all(np.isfinite(features)) or not np.all(np.isfinite(embedding)):
                raise ValueError("non-finite face feature")
            face_embeddings[index] = embedding
            face_features[index] = features
            face_valid[index] = True
            row.update({
                "face_valid": True, "det_score": face["score"], "area_fraction": area,
                "yaw": yaw, "roll": roll, "laplacian_variance": lap, "pose_score": pose_score,
                "frame_index": frame_index,
            })
            for name, value in zip(FACE_FEATURE_NAMES, features):
                row[name] = float(value)
        except Exception as exc:
            row["face_error"] = str(exc)
            errors.append({"clip_id": stem, "modality": "face", "error": str(exc)})

        # Voice from the paired 16 kHz mono WAV.
        try:
            with wave.open(str(audio_path), "rb") as handle:
                if (handle.getnchannels(), handle.getframerate(), handle.getsampwidth()) != (1, 16000, 2):
                    raise ValueError("unexpected WAV format")
                frames = handle.readframes(handle.getnframes())
            samples = np.frombuffer(frames, dtype="<i2").astype(np.float32) / 32768.0
            features = audio_features(samples, 16000)
            embedding = audio_embedding(samples, extractor)
            if not np.all(np.isfinite(features)) or not np.all(np.isfinite(embedding)):
                raise ValueError("non-finite voice feature")
            voice_embeddings[index] = embedding
            voice_features[index] = features
            voice_valid[index] = True
            row.update({
                "voice_valid": True, "duration_s": len(samples) / 16000.0,
            })
            for name, value in zip(VOICE_FEATURE_NAMES, features):
                row[name] = float(value)
        except Exception as exc:
            row["voice_error"] = str(exc)
            errors.append({"clip_id": stem, "modality": "voice", "error": str(exc)})
        rows.append(row)
        if (index + 1) % 200 == 0 or index + 1 == len(clip_paths):
            print(f"extracted {index + 1}/{len(clip_paths)} face_ok={int(face_valid.sum())} voice_ok={int(voice_valid.sum())}", flush=True)

    np.savez_compressed(
        OUT / "embeddings.npz",
        clip_ids=np.asarray(clip_ids),
        face_embeddings=face_embeddings,
        voice_embeddings=voice_embeddings,
        face_valid=face_valid,
        voice_valid=voice_valid,
        face_features=face_features,
        voice_features=voice_features,
    )
    write_csv(OUT / "observations.csv", rows)
    metadata = {
        "dataset": "CREMA-D", "dataset_commit": "1658cd342dff90010aa843eaeebd53610a08b1dc",
        "split_manifest_sha256": MANIFEST_SHA256,
        "skipped": errors, "n_clips": len(clip_ids), "n_face_valid": int(face_valid.sum()),
        "n_voice_valid": int(voice_valid.sum()), "n_both_valid": int((face_valid & voice_valid).sum()),
        "face_model_sha256": file_hash(ROOT / "assets" / "models" / "mobilefacenet.onnx"),
        "voice_model_sha256": file_hash(VOICE_MODEL), "prereg_sha256": file_hash(PREREG),
        "extraction_seconds": time.time() - started,
        "finished_at": datetime.now().astimezone().isoformat(timespec="seconds"),
    }
    (OUT / "extraction_metadata.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def load_cache() -> tuple[list[str], np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    data = np.load(OUT / "embeddings.npz", allow_pickle=False)
    clip_ids = data["clip_ids"].tolist()
    if len(clip_ids) != CLIP_COUNT or len(set(clip_ids)) != CLIP_COUNT:
        raise AssertionError("invalid embedding cache")
    return (
        clip_ids,
        data["face_embeddings"].astype(np.float32),
        data["voice_embeddings"].astype(np.float32),
        data["face_valid"].astype(bool),
        data["voice_valid"].astype(bool),
    )


def standardize_features(features: np.ndarray, valid: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    selected = features[valid]
    mean = selected.mean(axis=0)
    std = selected.std(axis=0)
    if np.any(std <= 0):
        raise ValueError("a quality feature is constant")
    return mean, std, np.clip((features - mean) / std, -5.0, 5.0)


def build_gallery(manifest: dict, prefix: str, face_embeddings: np.ndarray, voice_embeddings: np.ndarray,
                  face_valid: np.ndarray, voice_valid: np.ndarray, index: dict[str, int]) -> dict:
    actors = manifest["roles"][f"{prefix}_known"]
    valid_actors, f_protos, v_protos, f_enroll_q_clips, v_enroll_q_clips = [], [], [], [], []
    for actor in actors:
        enrollments = manifest["enrollments"][str(actor)]
        f_clips = [clip for clip in enrollments if face_valid[index[Path(clip).stem]]]
        v_clips = [clip for clip in enrollments if voice_valid[index[Path(clip).stem]]]
        if not f_clips or not v_clips:
            continue
        valid_actors.append(actor)
        f_matrix = np.asarray([face_embeddings[index[Path(clip).stem]] for clip in f_clips])
        v_matrix = np.asarray([voice_embeddings[index[Path(clip).stem]] for clip in v_clips])
        f_proto = f_matrix.mean(axis=0)
        v_proto = v_matrix.mean(axis=0)
        f_protos.append(f_proto / np.linalg.norm(f_proto))
        v_protos.append(v_proto / np.linalg.norm(v_proto))
        f_enroll_q_clips.append([Path(clip).stem for clip in f_clips])
        v_enroll_q_clips.append([Path(clip).stem for clip in v_clips])
    if not valid_actors:
        raise AssertionError(f"no valid gallery for {prefix}")
    return {
        "actors": valid_actors, "face_protos": np.asarray(f_protos, dtype=np.float32),
        "voice_protos": np.asarray(v_protos, dtype=np.float32),
        "face_enroll_clips": f_enroll_q_clips, "voice_enroll_clips": v_enroll_q_clips,
        "excluded": sorted(set(actors) - set(valid_actors)),
    }


def build_queries(manifest: dict, prefix: str, gallery: dict, embeddings: tuple,
                  valid_face: np.ndarray, valid_voice: np.ndarray, index: dict[str, int]) -> dict:
    face_embeddings, voice_embeddings, face_protos, voice_protos = embeddings
    actors = manifest["roles"][f"{prefix}_known"]
    # Only gallery identities with both prototypes are eligible known queries.
    eligible = set(gallery["actors"])
    clips, actor_ids, is_known, y_index = [], [], [], []
    for actor in actors:
        if actor not in eligible:
            continue
        for clip in manifest["probes"][str(actor)]:
            clips.append(Path(clip).stem)
            actor_ids.append(actor)
            is_known.append(True)
            y_index.append(gallery["actors"].index(actor))
    for actor in manifest["roles"][f"{prefix}_unknown"]:
        for clip in manifest["probes"][str(actor)]:
            clips.append(Path(clip).stem)
            actor_ids.append(actor)
            is_known.append(False)
            y_index.append(-1)
    idx = np.asarray([index[clip] for clip in clips])
    f_valid = valid_face[idx]
    v_valid = valid_voice[idx]
    sf = np.full((len(clips), len(gallery["actors"])), np.nan, dtype=np.float32)
    sv = np.full((len(clips), len(gallery["actors"])), np.nan, dtype=np.float32)
    if np.any(f_valid):
        sf[f_valid] = face_embeddings[idx[f_valid]] @ face_protos.T
    if np.any(v_valid):
        sv[v_valid] = voice_embeddings[idx[v_valid]] @ voice_protos.T
    return {
        "clip_ids": clips, "actors": np.asarray(actor_ids), "known": np.asarray(is_known, dtype=bool),
        "y_index": np.asarray(y_index, dtype=int), "face_valid": f_valid, "voice_valid": v_valid,
        "sf": sf, "sv": sv, "prefix": prefix,
    }


def impostor_stats(data: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Per-modality mean/std over all valid nonmatching calibration pairs."""
    outputs = []
    for key, validity_key in (("sf", "face_valid"), ("sv", "voice_valid")):
        scores = data[key]
        valid = data[validity_key]
        values = scores.copy()
        # Remove only the genuine column on known rows; all other calibration pairs stay.
        for row in np.flatnonzero(valid & data["known"]):
            values[row, data["y_index"][row]] = np.nan
        imp = values[valid]
        imp = np.asarray(imp[np.isfinite(imp)], dtype=np.float64)
        if len(imp) < 2 or np.std(imp) <= 0:
            raise AssertionError("cannot standardize scores")
        outputs.append((float(np.mean(imp)), float(np.std(imp))))
    return outputs[0][0], outputs[0][1], outputs[1][0], outputs[1][1]


def method_scores(zf: np.ndarray, zv: np.ndarray, qf: np.ndarray, qv: np.ndarray,
                  q_face_enroll: np.ndarray, q_voice_enroll: np.ndarray, fixed_weight: float | None = None) -> dict[str, np.ndarray]:
    """Return candidate-score matrices for the specified methods."""
    result: dict[str, np.ndarray] = {}
    result["face_only"] = zf
    result["voice_only"] = zv
    result["equal"] = 0.5 * zf + 0.5 * zv
    if fixed_weight is not None:
        result["fixed_weight"] = fixed_weight * zf + (1.0 - fixed_weight) * zv
    af = np.minimum(qf[:, None], q_face_enroll[None, :])
    av = np.minimum(qv[:, None], q_voice_enroll[None, :])
    result["dynamic"] = af * zf + av * zv
    return result


def calibrate_threshold(scores: np.ndarray, known: np.ndarray, alpha: float) -> tuple[float | None, float | None]:
    unknown = np.flatnonzero(~known)
    # Threshold calibration operates on one fused top-1 score per query, not
    # on every gallery-candidate score. The latter flattened matrix was the
    # implementation bug recorded in the 2026-12-18 addendum.
    unknown_top1_scores = np.max(scores[unknown], axis=1)
    return accept_threshold(unknown_top1_scores, alpha)


def main(write_only_smoke: bool = False) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    manifest = load_manifest()
    if write_only_smoke:
        print("smoke: manifest and preregistration readable", flush=True)
        return
    if not (OUT / "embeddings.npz").exists():
        extract_all()
    clip_ids, face_embeddings, voice_embeddings, face_valid, voice_valid = load_cache()
    index = {clip: i for i, clip in enumerate(clip_ids)}
    observations = {row["clip_id"].rstrip(): row for row in read_csv_rows(OUT / "observations.csv")}
    # Normalize the actor IDs from CREMA-D filenames. The CSV row keys are stem IDs.
    cal_gallery = build_gallery(manifest, "cal", face_embeddings, voice_embeddings, face_valid, voice_valid, index)
    test_gallery = build_gallery(manifest, "test", face_embeddings, voice_embeddings, face_valid, voice_valid, index)
    print(f"gallery cal={len(cal_gallery['actors'])} test={len(test_gallery['actors'])}", flush=True)
    # Build the raw score matrices.
    cal_embeddings = (face_embeddings, voice_embeddings, cal_gallery["face_protos"], cal_gallery["voice_protos"])
    test_embeddings = (face_embeddings, voice_embeddings, test_gallery["face_protos"], test_gallery["voice_protos"])
    cal = build_queries(manifest, "cal", cal_gallery, cal_embeddings, face_valid, voice_valid, index)
    test = build_queries(manifest, "test", test_gallery, test_embeddings, face_valid, voice_valid, index)
    # Fit quality models on calibration known queries only, by modality.
    qmodels = {}
    for modality, zkey in (("face", "sf"), ("voice", "sv")):
        fvalid = cal["face_valid"] if modality == "face" else cal["voice_valid"]
        known_rows = np.flatnonzero(cal["known"] & fvalid)
        q_clips = [cal["clip_ids"][i] for i in known_rows]
        names = FACE_FEATURE_NAMES if modality == "face" else VOICE_FEATURE_NAMES
        X = np.asarray([[float(observations[c][name]) for name in names] for c in q_clips], dtype=np.float64)
        if not len(X) or len(set(X[:, 0])) == 1:
            raise ValueError(f"no usable calibration rows for {modality}")
        mean = X.mean(axis=0); std = X.std(axis=0)
        if np.any(std <= 0):
            raise ValueError(f"constant quality feature: {modality}")
        y = (np.argmax(cal[zkey][known_rows], axis=1) == cal["y_index"][known_rows]).astype(np.float64)
        design = np.column_stack([np.ones(len(X)), np.clip((X - mean) / std, -5.0, 5.0)])
        beta = fit_logistic(design, y, l2=1.0)
        qmodels[modality] = {"mean": mean, "std": std, "coefficients": beta, "n_train": len(X), "n_positive": int(y.sum())}
        for dataset, validity in ((cal, cal["face_valid"] if modality == "face" else cal["voice_valid"]),
                                  (test, test["face_valid"] if modality == "face" else test["voice_valid"])):
            q = np.zeros(len(dataset["clip_ids"]), dtype=np.float64)
            rows = np.flatnonzero(validity)
            values = np.asarray([[float(observations[dataset["clip_ids"][i]][name]) for name in names] for i in rows], dtype=np.float64)
            q[rows] = standardized_quality(values, mean, std, beta)
            dataset[f"q_{modality}"] = q
    # Quality of each valid enrollment clip and the per-identity enrollment reliability.
    q_enroll = {}
    for prefix, gallery in (("cal", cal_gallery), ("test", test_gallery)):
        vals = []
        for modality in ("face", "voice"):
            enroll_clips = gallery[f"{modality}_enroll_clips"]
            per_actor = []
            for clips in enroll_clips:
                names = FACE_FEATURE_NAMES if modality == "face" else VOICE_FEATURE_NAMES
                values = np.asarray([[float(observations[c][name]) for name in names] for c in clips], dtype=np.float64)
                q = standardized_quality(values, qmodels[modality]["mean"], qmodels[modality]["std"], qmodels[modality]["coefficients"])
                per_actor.append(float(np.mean(q)))
            vals.append(np.asarray(per_actor))
        q_enroll[prefix] = vals
    for data in (cal, test):
        data["both_valid"] = data["face_valid"] & data["voice_valid"]
    # z-score statistics from calibration impostor pairs.
    mu_f, sd_f, mu_v, sd_v = impostor_stats(cal)
    for data in (cal, test):
        data["zf"] = (data["sf"] - mu_f) / sd_f
        data["zv"] = (data["sv"] - mu_v) / sd_v
        # Mask invalid rows for later analysis; all primary calculations use both_valid.
        data["analysis"] = data["both_valid"]
        data["primary_known"] = data["known"] & data["analysis"]
        data["primary_unknown"] = (~data["known"]) & data["analysis"]
    # Calibration choices. Every selection uses calibration known/unknown only.
    cal_scores = {}
    for w in WEIGHT_GRID:
        s = method_scores(cal["zf"], cal["zv"], cal["q_face"], cal["q_voice"],
                          q_enroll["cal"][0], q_enroll["cal"][1], float(w))
        cal_scores[f"{float(w):.2f}"] = s
    # Select the static weight by calibration correct accepts at its own CRC threshold.
    best_w = None; best_w_key = None
    for w in WEIGHT_GRID:
        s = cal_scores[f"{float(w):.2f}"]["fixed_weight"]
        t, _ = calibrate_threshold(s[cal["analysis"]], cal["known"][cal["analysis"]], ALPHA)
        if t is None:
            correct_accepts = -1
        else:
            k = cal["primary_known"]
            correct_accepts = int(np.sum((np.argmax(s[k], axis=1) == cal["y_index"][k]) & (np.max(s[k], axis=1) >= t)))
        key = (correct_accepts, -abs(float(w) - 0.5), float(w))
        if best_w_key is None or key > best_w_key:
            best_w_key, best_w = key, float(w)
    cal_methods = method_scores(cal["zf"], cal["zv"], cal["q_face"], cal["q_voice"],
                                q_enroll["cal"][0], q_enroll["cal"][1], best_w)
    # Best single modality from calibration correct accepts at their alpha thresholds.
    single_choice = {}
    for method in ("face_only", "voice_only"):
        s = cal_methods[method]
        t, _ = calibrate_threshold(s[cal["analysis"]], cal["known"][cal["analysis"]], ALPHA)
        k = cal["primary_known"]
        correct_accepts = -1 if t is None else int(np.sum((np.argmax(s[k], axis=1) == cal["y_index"][k]) & (np.max(s[k], axis=1) >= t)))
        single_choice[method] = {"threshold": t, "correct_accepts": correct_accepts}
    best_single = "face_only" if single_choice["face_only"]["correct_accepts"] >= single_choice["voice_only"]["correct_accepts"] else "voice_only"
    # Thresholds for every method; calibrate on both-valid calibration unknowns.
    thresholds = {}
    thresholds_secondary = {}
    calibration_metrics = {}
    for method in METHODS:
        s = cal_methods[method]
        t, bound = calibrate_threshold(s[cal["analysis"]], cal["known"][cal["analysis"]], ALPHA)
        thresholds[method] = {"threshold": None if t is None else float(t), "risk_bound": None if bound is None else float(bound)}
        t2, bound2 = calibrate_threshold(s[cal["analysis"]], cal["known"][cal["analysis"]], SECONDARY_ALPHA)
        thresholds_secondary[method] = {"threshold": None if t2 is None else float(t2), "risk_bound": None if bound2 is None else float(bound2)}
        k = cal["primary_known"]
        cal_correct = np.argmax(s[k], axis=1) == cal["y_index"][k]
        accepted = np.max(s[k], axis=1) >= t if t is not None else np.zeros(int(k.sum()), dtype=bool)
        accepted_unknown = np.max(s[cal["analysis"] & ~cal["known"]], axis=1) >= t if t is not None else np.zeros(int((cal["analysis"] & ~cal["known"]).sum()), dtype=bool)
        calibration_metrics[method] = {
            "top1": float(cal_correct.mean()), "tar": float((cal_correct & accepted).mean()),
            "far": float(accepted_unknown.mean()), "n_known": int(k.sum()),
            "n_unknown": int((cal["analysis"] & ~cal["known"]).sum()),
        }
    frozen = {
        "alpha": ALPHA, "secondary_alpha": SECONDARY_ALPHA, "bootstraps": BOOTSTRAPS, "bootstrap_seed": SEED,
        "split_manifest_sha256": MANIFEST_SHA256, "prereg_sha256": file_hash(PREREG),
        "calibration_gallery_actors": cal_gallery["actors"], "test_gallery_actors": test_gallery["actors"],
        "calibration_excluded": cal_gallery["excluded"], "test_excluded": test_gallery["excluded"],
        "quality_models": {m: {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in d.items()} for m, d in qmodels.items()},
        "score_center_scale": {"face_mean": mu_f, "face_std": sd_f, "voice_mean": mu_v, "voice_std": sd_v},
        "fixed_weight": best_w, "best_single": best_single,
        "thresholds": thresholds, "thresholds_secondary": thresholds_secondary,
        "calibration_metrics": calibration_metrics, "calibration_counts": {
            "cal_known_total": len(cal["clip_ids"]), "cal_known_both_valid": int(cal["primary_known"].sum()),
            "cal_unknown_total": int((~cal["known"]).sum()), "cal_unknown_both_valid": int(cal["primary_unknown"].sum()),
        },
        "prereg_file": str(PREREG.relative_to(ROOT)),
    }
    (OUT / "frozen_parameters.json").write_text(json.dumps(frozen, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    # Evaluate the test set only after all frozen parameters have been saved.
    test_methods = method_scores(test["zf"], test["zv"], test["q_face"], test["q_voice"],
                                 q_enroll["test"][0], q_enroll["test"][1], best_w)
    k = test["primary_known"]; u = test["primary_unknown"]
    summary = {"methods": {}, "secondary_alpha_0.05": {}, "comparisons": {}, "verdict": {}, "quality_diagnostics": {}}
    per_query_rows = []
    det_rows = []
    for method in METHODS:
        s = test_methods[method]
        sk, su = s[k], s[u]
        top_idx_k, top_score_k = top1_scores(sk); top_idx_u, top_score_u = top1_scores(su)
        correct = top_idx_k == test["y_index"][k]
        tau = thresholds[method]["threshold"]
        accepted_k = top_score_k >= tau if tau is not None else np.zeros(len(top_score_k), dtype=bool)
        correct_accept_k = correct & accepted_k
        accepted_u = top_score_u >= tau if tau is not None else np.zeros(len(top_score_u), dtype=bool)
        # DET curve uses the unthresholded top-1 score and global known correctness.
        far_curve, tar_curve = det_curve(top_score_k, correct, top_score_u)
        for idx in range(1, len(far_curve)):  # skip the artificial above-max point only if desired is not needed
            det_rows.append({"method": method, "far": float(far_curve[idx]), "tar": float(tar_curve[idx])})
        # Paired cluster bootstrap for C2 is computed after all methods are available.
        summary["methods"][method] = {
            "n_known": int(k.sum()), "n_unknown": int(u.sum()),
            "top1_correct": int(correct.sum()), "top1": float(correct.mean()),
            "correct_accepts": int(correct_accept_k.sum()), "tar": float(correct_accept_k.mean()),
            "false_accepts": int(accepted_u.sum()), "far": float(accepted_u.mean()),
            "accepted_known": int(accepted_k.sum()), "coverage": float((accepted_k.sum() + accepted_u.sum()) / (k.sum() + u.sum())),
            "threshold": tau,
        }
        tau2 = thresholds_secondary[method]["threshold"]
        accepted_k2 = top_score_k >= tau2 if tau2 is not None else np.zeros(len(top_score_k), dtype=bool)
        accepted_u2 = top_score_u >= tau2 if tau2 is not None else np.zeros(len(top_score_u), dtype=bool)
        summary["secondary_alpha_0.05"][method] = {
            "threshold": tau2, "tar": float((correct & accepted_k2).mean()),
            "far": float(accepted_u2.mean()), "correct_accepts": int((correct & accepted_k2).sum()),
            "false_accepts": int(accepted_u2.sum()),
        }
        for i, clip_index in enumerate(np.flatnonzero(k)):
            per_query_rows.append({
                "method": method, "clip_id": test["clip_ids"][clip_index], "actor_id": int(test["actors"][clip_index]),
                "role": "known", "top1_actor": int(test_gallery["actors"][top_idx_k[i]]), "top1_correct": bool(correct[i]),
                "score": float(top_score_k[i]), "threshold": "" if tau is None else float(tau),
                "accepted": bool(accepted_k[i]), "correct_accept": bool(correct_accept_k[i]),
            })
        for i, clip_index in enumerate(np.flatnonzero(u)):
            per_query_rows.append({
                "method": method, "clip_id": test["clip_ids"][clip_index], "actor_id": int(test["actors"][clip_index]),
                "role": "unknown", "top1_actor": int(test_gallery["actors"][top_idx_u[i]]), "top1_correct": "",
                "score": float(top_score_u[i]), "threshold": "" if tau is None else float(tau),
                "accepted": bool(accepted_u[i]), "correct_accept": "",
            })
        if method == "dynamic":
            # Per-query dynamic weights for the chosen top-1 candidate.
            all_idx = np.flatnonzero(test["analysis"])
            s_all = s[all_idx]
            top_all, _ = top1_scores(s_all)
            af = np.minimum(test["q_face"][all_idx][:, None], q_enroll["test"][0][None, :])
            av = np.minimum(test["q_voice"][all_idx][:, None], q_enroll["test"][1][None, :])
            chosen_af = af[np.arange(len(all_idx)), top_all]
            chosen_av = av[np.arange(len(all_idx)), top_all]
            wf, wv, validw = normalized_weights(chosen_af, chosen_av)
            weight_rows = []
            for row_i, clip_index in enumerate(all_idx):
                weight_rows.append({
                    "clip_id": test["clip_ids"][clip_index], "actor_id": int(test["actors"][clip_index]),
                    "role": "known" if test["known"][clip_index] else "unknown",
                    "q_face": float(test["q_face"][clip_index]), "q_voice": float(test["q_voice"][clip_index]),
                    "dyn_top1_actor": int(test_gallery["actors"][top_all[row_i]]),
                    "face_weight_top1": float(wf[row_i]), "voice_weight_top1": float(wv[row_i]),
                })
            write_csv(OUT / "test_quality_weights.csv", weight_rows)
            summary["quality_diagnostics"]["dynamic_face_weight"] = {
                "min": float(np.nanmin(wf)), "q10": float(np.nanpercentile(wf, 10)),
                "median": float(np.nanmedian(wf)), "q90": float(np.nanpercentile(wf, 90)),
                "max": float(np.nanmax(wf)), "std": float(np.nanstd(wf)),
            }
            summary["quality_diagnostics"]["valid_dynamic_weights"] = int(validw.sum())
            # Quality AUCs on test known queries (evaluated, not used to choose anything).
            for modality, qkey in (("face", "q_face"), ("voice", "q_voice")):
                valid = test["face_valid" if modality == "face" else "voice_valid"] & test["known"]
                rows = np.flatnonzero(valid)
                top_mod = np.argmax(test["sf" if modality == "face" else "sv"][rows], axis=1)
                control = top_mod == test["y_index"][rows]
                summary["quality_diagnostics"][f"{modality}_quality_auc"] = roc_auc(control, test[qkey][rows])
                summary["quality_diagnostics"][f"{modality}_quality_positive_rate"] = float(control.mean())
    # Paired cluster bootstrap comparisons on test-known items (C2).
    dynamic_success = np.asarray([row["correct_accept"] for row in per_query_rows if row["method"] == "dynamic" and row["role"] == "known"], dtype=bool)
    def success(method: str) -> np.ndarray:
        return np.asarray([row["correct_accept"] for row in per_query_rows if row["method"] == method and row["role"] == "known"], dtype=bool)
    clusters = np.asarray([row["actor_id"] for row in per_query_rows if row["method"] == "dynamic" and row["role"] == "known"])
    for method in ("face_only", "voice_only", "equal", "fixed_weight", best_single):
        if method == "fixed_weight" or method == best_single or method in ("face_only", "voice_only", "equal"):
            result = paired_cluster_bootstrap(dynamic_success, success(method), clusters, BOOTSTRAPS, SEED)
            summary["comparisons"][f"dynamic_vs_{method}"] = result
    # Verdict by the predeclared rules.
    c1 = summary["methods"]["dynamic"]["top1"] >= max(summary["methods"][m]["top1"] for m in METHODS if m != "dynamic")
    fixed_diff = summary["comparisons"].get("dynamic_vs_fixed_weight")
    best_diff = summary["comparisons"].get(f"dynamic_vs_{best_single}")
    c2 = bool(fixed_diff and fixed_diff["ci95"][0] > 0 and best_diff and best_diff["ci95"][0] > 0)
    c3 = summary["quality_diagnostics"]["dynamic_face_weight"]["std"] > 1e-6
    if c1 and c2 and c3:
        verdict = "DYNAMIC_SUPPORTED"
    elif any(summary["methods"][m]["tar"] > summary["methods"][best_single]["tar"] for m in ("equal", "fixed_weight", "dynamic")):
        verdict = "FUSION_ONLY"
    else:
        verdict = "NOT_SUPPORTED"
    summary["verdict"] = {"C1_top1_guardrail": bool(c1), "C2_tar_superiority": c2, "C3_weights_vary": bool(c3), "label": verdict}
    summary["quality_diagnostics"]["test_known_all"] = int(k.sum()); summary["quality_diagnostics"]["test_unknown_all"] = int(u.sum())
    summary["test_counts"] = {
        "known_total": int(test["known"].sum()), "unknown_total": int((~test["known"]).sum()),
        "both_valid_known": int(k.sum()), "both_valid_unknown": int(u.sum()),
        "face_invalid_total": int((~test["face_valid"]).sum()), "voice_invalid_total": int((~test["voice_valid"]).sum()),
    }
    write_csv(OUT / "per_query_test.csv", per_query_rows)
    write_csv(OUT / "det_curves.csv", det_rows)
    results = {
        "status": "finished", "finished_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "dataset": "CREMA-D (exploratory audio-visual fallback; MOBIO not obtained)",
        "prereg_sha256": file_hash(PREREG), "split_manifest_sha256": MANIFEST_SHA256,
        "frozen_parameters_sha256": file_hash(OUT / "frozen_parameters.json"),
        "summary": summary,
        "extraction": json.loads((OUT / "extraction_metadata.json").read_text(encoding="utf-8")),
    }
    (OUT / "results.json").write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (OUT / "summary.json").write_text(json.dumps({"summary": summary, "frozen": frozen}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"verdict": verdict, "methods": {m: {kk: summary["methods"][m][kk] for kk in ("top1", "tar", "far")} for m in METHODS}}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true", help="only check frozen manifest/preregistration readability")
    args = parser.parse_args()
    main(write_only_smoke=args.smoke)
