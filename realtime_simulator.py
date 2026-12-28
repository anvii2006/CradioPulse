"""
realtime_simulator.py
Module 5 Backend: Real-Time ECG Stream Simulator & Beat Classifier

Streams actual MIT-BIH ECG recordings in small chunks, detects R-peaks,
classifies each heartbeat in real time using the trained ML model, tracks
processing latency (in milliseconds), and emits structured alerts whenever
abnormal heartbeat patterns are detected.

Optimized for Streamlit Community Cloud:
- Model & scaler cached with @st.cache_resource (loaded once per server process).
- MIT-BIH records & annotations cached with @st.cache_data (bounded max_entries).
- Vectorized batch feature scaling & prediction avoids redundant per-beat
  tree/kernel overhead while preserving exact beat predictions and latency metrics.
"""

import time
from pathlib import Path

import joblib
import numpy as np
import streamlit as st

from preprocessing import (
    AAMI_FULL_NAMES,
    FS_DEFAULT,
    SAMPLES_BEFORE_R,
    SAMPLES_AFTER_R,
    load_mitdb_record,
    load_mitdb_annotations,
    preprocess_ecg,
    detect_r_peaks,
    segment_heartbeats,
)
from feature_extraction import extract_single_beat_features

PROJECT_ROOT = Path(__file__).resolve().parent
MODELS_DIR = PROJECT_ROOT / "models"


@st.cache_resource(show_spinner=False)
def load_inference_bundle(model_name: str = "Random Forest"):
    """Load and cache trained ML model and fitted StandardScaler across sessions."""
    scaler = joblib.load(MODELS_DIR / "scaler.joblib")
    if model_name == "Random Forest":
        model = joblib.load(MODELS_DIR / "random_forest_model.joblib")
    else:
        model = joblib.load(MODELS_DIR / "svm_model.joblib")
    return model, scaler


@st.cache_data(show_spinner=False, max_entries=16)
def load_cached_mitdb_record(record_id: str) -> tuple[np.ndarray, int, str, dict]:
    """Load and cache a MIT-BIH ECG record so repeated streams/experiments skip disk I/O."""
    return load_mitdb_record(record_id)


@st.cache_data(show_spinner=False, max_entries=16)
def load_cached_mitdb_annotations(record_id: str) -> tuple[np.ndarray, tuple[str, ...]]:
    """Load and cache MIT-BIH beat annotation positions and symbols as pickle-safe types."""
    ann = load_mitdb_annotations(record_id)
    return np.asarray(ann.sample, dtype=int), tuple(str(s) for s in ann.symbol)


def analyze_ecg_signal(
    raw_ecg: np.ndarray,
    fs: int = FS_DEFAULT,
    model=None,
    scaler=None,
    notch_freq: float = 60.0,
    record_label: str = "Uploaded ECG",
) -> dict:
    """
    End-to-end analysis pipeline for any ECG signal array (MIT-BIH record or uploaded file).
    Returns preprocessed signal, detected R-peaks, beat classifications, probabilities,
    latencies, and generated abnormal alerts.
    """
    t_start = time.perf_counter()

    if model is None or scaler is None:
        model, scaler = load_inference_bundle("Random Forest")

    processed = preprocess_ecg(raw_ecg, fs=fs, notch_freq=notch_freq, smooth=True, normalize=True)
    r_peaks = detect_r_peaks(processed, fs=fs, already_filtered=True)
    beats, valid_peaks = segment_heartbeats(processed, r_peaks, SAMPLES_BEFORE_R, SAMPLES_AFTER_R)

    predictions = []
    alerts = []
    classes = [str(c) for c in model.classes_]

    if len(beats) > 0:
        if len(valid_peaks) >= 2:
            rr_diffs = np.clip(np.diff(valid_peaks).astype(np.float64) / fs, 0.20, 3.0)
        else:
            rr_diffs = np.array([0.8])

        # Extract features for all detected beats
        feat_t0 = time.perf_counter()
        n_beats = len(beats)
        rr_prev_arr = np.empty(n_beats, dtype=np.float64)
        rr_next_arr = np.empty(n_beats, dtype=np.float64)
        feats = []

        for i, beat in enumerate(beats):
            rr_prev = float(rr_diffs[i - 1]) if i > 0 else float(rr_diffs[0])
            rr_next = float(rr_diffs[i]) if i < len(rr_diffs) else float(rr_diffs[-1])
            lo = max(0, i - 5)
            hi = min(len(rr_diffs), i + 5)
            rr_local = float(np.median(rr_diffs[lo:hi])) if hi > lo else rr_prev
            rr_prev_arr[i] = rr_prev
            rr_next_arr[i] = rr_next
            feats.append(
                extract_single_beat_features(beat, rr_prev, rr_next, rr_local, fs=fs, r_idx=SAMPLES_BEFORE_R)
            )

        feat_matrix = np.vstack(feats)
        feat_matrix = np.nan_to_num(feat_matrix, nan=0.0, posinf=0.0, neginf=0.0)
        feat_sc = scaler.transform(feat_matrix)

        # Single batched inference pass (much lower CPU overhead than per-beat joblib calls)
        if hasattr(model, "predict_proba"):
            probs_all = model.predict_proba(feat_sc)
            # Random Forest predict() is exact argmax of predict_proba(); for SVM keep native predict()
            if type(model).__name__ == "RandomForestClassifier":
                pred_indices = np.argmax(probs_all, axis=1)
                preds_all = [classes[int(idx)] for idx in pred_indices]
            else:
                preds_all = [str(c) for c in model.predict(feat_sc)]
        else:
            probs_all = None
            preds_all = [str(c) for c in model.predict(feat_sc)]

        batch_infer_ms = (time.perf_counter() - feat_t0) * 1000.0
        per_beat_latency_ms = round(batch_infer_ms / max(n_beats, 1), 2)

        for i, peak_idx in enumerate(valid_peaks):
            pred_cls = preds_all[i]
            if probs_all is not None:
                probs = probs_all[i]
                conf = float(np.max(probs))
                prob_map = {classes[j]: round(float(probs[j]), 4) for j in range(len(classes))}
            else:
                conf = 1.0
                prob_map = {pred_cls: 1.0}

            rr_prev = float(rr_prev_arr[i])
            hr_bpm = float(np.clip(60.0 / rr_prev, 25.0, 260.0))

            entry = {
                "beat_index": i + 1,
                "sample_index": int(peak_idx),
                "time_sec": round(float(peak_idx / fs), 3),
                "pred_class": pred_cls,
                "pred_name": AAMI_FULL_NAMES.get(pred_cls, pred_cls),
                "is_abnormal": pred_cls != "N",
                "confidence": round(conf, 4),
                "probabilities": prob_map,
                "heart_rate_bpm": round(hr_bpm, 1),
                "rr_prev_sec": round(rr_prev, 3),
                "latency_ms": per_beat_latency_ms,
            }
            predictions.append(entry)

            if pred_cls != "N":
                seg_lo = max(0, int(peak_idx) - SAMPLES_BEFORE_R)
                seg_hi = min(len(processed), int(peak_idx) + SAMPLES_AFTER_R)
                alerts.append({
                    "source": record_label,
                    "beat_index": i + 1,
                    "time_sec": entry["time_sec"],
                    "category": pred_cls,
                    "category_name": entry["pred_name"],
                    "confidence": entry["confidence"],
                    "heart_rate_bpm": entry["heart_rate_bpm"],
                    "severity": "HIGH" if pred_cls == "V" else "MEDIUM",
                    "segment": processed[seg_lo:seg_hi].tolist(),
                    "disclaimer": "Algorithmic ML prediction for educational demonstration — NOT a medical diagnosis.",
                })

    total_latency_ms = (time.perf_counter() - t_start) * 1000.0
    normal_count = sum(1 for p in predictions if not p["is_abnormal"])
    abnormal_count = sum(1 for p in predictions if p["is_abnormal"])
    avg_hr = float(np.mean([p["heart_rate_bpm"] for p in predictions])) if predictions else 0.0

    return {
        "record_label": record_label,
        "fs": fs,
        "raw_ecg": raw_ecg,
        "processed_ecg": processed,
        "r_peaks": valid_peaks,
        "predictions": predictions,
        "alerts": alerts,
        "total_samples": int(len(raw_ecg)),
        "total_beats": len(predictions),
        "normal_beats": normal_count,
        "abnormal_beats": abnormal_count,
        "avg_hr_bpm": round(avg_hr, 1),
        "total_latency_ms": round(total_latency_ms, 2),
        "avg_beat_latency_ms": round(
            float(np.mean([p["latency_ms"] for p in predictions])), 2
        ) if predictions else 0.0,
    }


def prepare_realtime_stream(
    record_id: str,
    start_sec: float = 0.0,
    duration_sec: float = 30.0,
    model_name: str = "Random Forest",
) -> dict:
    """Load a cached MIT-BIH record slice and run beat-by-beat real-time classification."""
    ecg, fs, lead, _ = load_cached_mitdb_record(record_id)
    s0 = max(0, int(start_sec * fs))
    s1 = min(len(ecg), int((start_sec + duration_sec) * fs))
    model, scaler = load_inference_bundle(model_name)
    res = analyze_ecg_signal(
        ecg[s0:s1],
        fs=fs,
        model=model,
        scaler=scaler,
        notch_freq=60.0,
        record_label=f"MIT-BIH {record_id} ({lead})",
    )
    res["record_id"] = record_id
    res["lead"] = lead
    res["start_sec"] = start_sec
    res["duration_sec"] = round((s1 - s0) / fs, 2)
    return res
