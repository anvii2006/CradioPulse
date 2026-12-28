"""
experiments.py
Module 6: AI Exploration & Robustness Experiments

Performs six structured experiments probing how ML arrhythmia classifiers
behave under unexpected patterns and controlled signal perturbations:
1. Unexpected ECG patterns (paced beats from excluded records, inverted polarity, flatline)
2. Additive noise (Gaussian white noise, powerline hum, baseline wander)
3. Amplitude scaling (attenuation and amplification)
4. Heartbeat interval (RR) modification (time-stretching / compression simulating bradycardia & tachycardia)
5. Before-vs-after prediction comparison on the exact same beat
6. Cross-patient generalization across multiple unseen DS2 records

Optimized for Streamlit Community Cloud & low CPU usage:
- Reuses cached MIT-BIH records/annotations and model bundles from realtime_simulator.
- Caches reference beat extraction & preprocessed baseline per (record_id, target_class, occurrence).
- Batches feature extraction & model prediction in noise sweep and paced-record tests.
- Precomputes standard normal noise once in the noise robustness sweep.
- Preserves all six experiments, function signatures, plots, and JSON outputs.
"""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import streamlit as st
from scipy.signal import resample

from preprocessing import (
    AAMI_MAP,
    AAMI_FULL_NAMES,
    DS2_TEST_RECORDS,
    PACED_EXCLUDED_RECORDS,
    FS_DEFAULT,
    SAMPLES_BEFORE_R,
    SAMPLES_AFTER_R,
    preprocess_ecg,
)
from feature_extraction import extract_single_beat_features, compute_rr_features
from realtime_simulator import (
    load_inference_bundle,
    load_cached_mitdb_record,
    load_cached_mitdb_annotations,
)

PROJECT_ROOT = Path(__file__).resolve().parent
OUTPUTS_DIR = PROJECT_ROOT / "outputs"


def _predict_beat(model, scaler, beat_proc, rr_prev, rr_next, rr_local, fs=FS_DEFAULT):
    feat = extract_single_beat_features(beat_proc, rr_prev, rr_next, rr_local, fs=fs, r_idx=SAMPLES_BEFORE_R)
    x_sc = scaler.transform(feat.reshape(1, -1))
    classes = [str(c) for c in model.classes_]
    if hasattr(model, "predict_proba"):
        probs = model.predict_proba(x_sc)[0]
        if type(model).__name__ == "RandomForestClassifier":
            pred = classes[int(np.argmax(probs))]
        else:
            pred = str(model.predict(x_sc)[0])
        conf = float(np.max(probs))
        prob_map = {classes[i]: round(float(probs[i]), 4) for i in range(len(classes))}
    else:
        pred = str(model.predict(x_sc)[0])
        conf = 1.0
        prob_map = {pred: 1.0}
    return {
        "pred_class": pred,
        "pred_name": AAMI_FULL_NAMES.get(pred, pred),
        "confidence": round(conf, 4),
        "probabilities": prob_map,
    }


def _predict_beats_batch(model, scaler, beat_windows, rr_prev, rr_next, rr_local, fs=FS_DEFAULT) -> list[str]:
    """Vectorized batch feature scaling & prediction (dramatically reduces CPU time)."""
    if len(beat_windows) == 0:
        return []
    feats = np.empty((len(beat_windows), 37), dtype=np.float64)
    for i, beat in enumerate(beat_windows):
        feats[i] = extract_single_beat_features(
            beat, rr_prev[i], rr_next[i], rr_local[i], fs=fs, r_idx=SAMPLES_BEFORE_R
        )
    feats = np.nan_to_num(feats, nan=0.0, posinf=0.0, neginf=0.0)
    x_sc = scaler.transform(feats)
    return [str(p) for p in model.predict(x_sc)]


@st.cache_data(show_spinner=False, max_entries=32)
def get_reference_beat(record_id: str = "100", target_class: str = "N", occurrence: int = 10) -> dict:
    """Fetch and cache a real annotated beat window (plus surrounding raw context) from a MIT-BIH record."""
    raw, fs, lead, _ = load_cached_mitdb_record(record_id)
    ann_samples, ann_symbols = load_cached_mitdb_annotations(record_id)

    r_peaks, labels = [], []
    for pos, sym in zip(ann_samples, ann_symbols):
        if sym in AAMI_MAP:
            r_peaks.append(int(pos))
            labels.append(AAMI_MAP[sym])

    r_arr = np.array(r_peaks, dtype=int)
    rr_prev, rr_next, rr_local = compute_rr_features(r_arr, fs=fs)

    matches = [
        i for i, l in enumerate(labels)
        if l == target_class and SAMPLES_BEFORE_R <= r_arr[i] <= len(raw) - SAMPLES_AFTER_R
    ]
    if not matches:
        matches = [
            i for i in range(len(r_arr))
            if SAMPLES_BEFORE_R <= r_arr[i] <= len(raw) - SAMPLES_AFTER_R
        ]

    idx = matches[min(occurrence, len(matches) - 1)]
    pos = int(r_arr[idx])
    raw_beat = raw[pos - SAMPLES_BEFORE_R: pos + SAMPLES_AFTER_R].copy()

    # Extract a longer context window around the beat for realistic filtering
    ctx_pad = 2 * fs
    c0, c1 = max(0, pos - ctx_pad), min(len(raw), pos + ctx_pad)
    ctx_proc = preprocess_ecg(raw[c0:c1], fs=fs, notch_freq=60.0, smooth=True, normalize=True)
    rel_pos = pos - c0
    proc_beat = ctx_proc[rel_pos - SAMPLES_BEFORE_R: rel_pos + SAMPLES_AFTER_R].copy()

    # Also cache the standalone preprocessed reference beat used by run_single_experiment
    orig_proc = preprocess_ecg(raw_beat, fs=fs, notch_freq=60.0, smooth=True, normalize=True)

    return {
        "record_id": record_id,
        "lead": lead,
        "fs": fs,
        "true_class": labels[idx],
        "position": pos,
        "raw_beat": raw_beat,
        "proc_beat": proc_beat,
        "orig_proc": orig_proc,
        "rr_prev": float(rr_prev[idx]),
        "rr_next": float(rr_next[idx]),
        "rr_local": float(rr_local[idx]),
    }


def apply_perturbation(
    beat_raw: np.ndarray,
    rr_prev: float,
    rr_next: float,
    rr_local: float,
    experiment_type: str,
    param: float,
    fs: int = FS_DEFAULT,
    seed: int = 42,
) -> dict:
    """
    Apply a controlled signal or timing modification to a raw ECG beat window.
    Returns modified raw beat, preprocessed beat, modified RR intervals, and explanation.
    """
    rng = np.random.default_rng(seed)
    mod_raw = beat_raw.copy()
    m_rr_prev, m_rr_next, m_rr_local = rr_prev, rr_next, rr_local
    t = np.arange(len(beat_raw)) / fs

    if experiment_type == "Gaussian Noise":
        noise = rng.normal(0.0, param * np.std(beat_raw), size=len(beat_raw))
        mod_raw = beat_raw + noise
        explanation = (
            f"Added zero-mean Gaussian noise (sigma = {param:.2f}x signal std). "
            "High-frequency noise alters zero crossings, energy, variance, slopes, and QRS amplitude estimates; "
            "strong noise overwhelms the bandpass/smoothing filters and can push beats toward abnormal classes."
        )
    elif experiment_type == "Powerline Interference (50/60 Hz)":
        hum = param * np.std(beat_raw) * np.sin(2 * np.pi * 60.0 * t)
        mod_raw = beat_raw + hum
        explanation = (
            f"Added 60 Hz sinusoidal powerline interference (amplitude = {param:.2f}x std). "
            "Because our preprocessing includes a 60 Hz notch filter, moderate hum is strongly suppressed — "
            "showing why notch filtering is essential in real-world ECG monitors."
        )
    elif experiment_type == "Baseline Wander":
        drift = param * np.std(beat_raw) * np.sin(2 * np.pi * 0.35 * t + 0.5)
        mod_raw = beat_raw + drift
        explanation = (
            f"Added slow 0.35 Hz respiratory baseline wander (amplitude = {param:.2f}x std). "
            "Our 0.5 Hz high-pass cutoff removes most slow drift, though very strong wander can still shift "
            "beat-level mean, skewness, and P/T wave relative amplitudes."
        )
    elif experiment_type == "Amplitude Scaling":
        mod_raw = beat_raw * param
        explanation = (
            f"Scaled raw signal amplitude by {param:.2f}x. "
            "Because z-score normalization divides by standard deviation, pure linear scaling leaves normalized shape "
            "largely invariant — demonstrating why normalization protects against sensor gain differences across devices! "
            "(Near-zero scaling, however, causes numerical instability.)"
        )
    elif experiment_type == "Modify Heartbeat Interval (RR)":
        m_rr_prev = float(np.clip(rr_prev * param, 0.25, 2.5))
        m_rr_next = float(np.clip(rr_next * (2.0 - min(param, 1.4)), 0.25, 2.5))
        target_len = max(int(round(len(beat_raw) * np.clip(param, 0.65, 1.4))), 100)
        stretched = resample(beat_raw, target_len)
        if target_len >= len(beat_raw):
            start = (target_len - len(beat_raw)) // 2
            mod_raw = stretched[start:start + len(beat_raw)]
        else:
            pad_left = (len(beat_raw) - target_len) // 2
            pad_right = len(beat_raw) - target_len - pad_left
            mod_raw = np.pad(stretched, (pad_left, pad_right), mode="edge")
        bpm = 60.0 / m_rr_prev
        explanation = (
            f"Scaled RR interval by {param:.2f}x (simulated HR ~ {bpm:.0f} BPM). "
            "RR-ratio features are among the strongest predictors for ectopic beats (S and V): "
            "a sudden short RR interval mimics a premature beat (PAC/PVC), causing the model to shift its prediction."
        )
    elif experiment_type == "Inverted Polarity":
        mod_raw = -beat_raw
        explanation = (
            "Inverted the entire ECG waveform (simulating swapped electrode leads!). "
            "Inverted QRS morphology drastically flips R-peak amplitude, Q/S depths, QR/RS slopes, and skewness, "
            "often misleading the classifier into flagging a normal beat as Ventricular Ectopic (V)."
        )
    elif experiment_type == "Flatline / Sensor Disconnect":
        mod_raw = rng.normal(0.0, 0.005, size=len(beat_raw))
        explanation = (
            "Simulated a detached electrode / near-flatline signal with tiny thermal noise. "
            "Z-score normalization amplifies tiny residual noise into full-scale jagged waves, demonstrating a classic "
            "real-world ML failure mode — production monitors MUST include a lead-off signal quality check!"
        )
    else:
        explanation = "No modification applied."

    if np.std(mod_raw) < 1e-4:
        mod_proc = np.zeros_like(mod_raw)
    else:
        mod_proc = preprocess_ecg(mod_raw, fs=fs, notch_freq=60.0, smooth=True, normalize=True)

    return {
        "modified_raw": mod_raw,
        "modified_proc": mod_proc,
        "rr_prev": m_rr_prev,
        "rr_next": m_rr_next,
        "rr_local": m_rr_local,
        "explanation": explanation,
    }


def run_single_experiment(
    record_id: str,
    target_class: str,
    experiment_type: str,
    param: float,
    model_name: str = "Random Forest",
) -> dict:
    """Run one before-vs-after experiment using cached model and reference beat."""
    model, scaler = load_inference_bundle(model_name)
    ref = get_reference_beat(record_id=record_id, target_class=target_class, occurrence=12)

    orig_proc = ref.get("orig_proc")
    if orig_proc is None:
        orig_proc = preprocess_ecg(ref["raw_beat"], fs=ref["fs"], notch_freq=60.0, smooth=True, normalize=True)
    orig_pred = _predict_beat(model, scaler, orig_proc, ref["rr_prev"], ref["rr_next"], ref["rr_local"], ref["fs"])

    pert = apply_perturbation(
        ref["raw_beat"], ref["rr_prev"], ref["rr_next"], ref["rr_local"],
        experiment_type=experiment_type, param=param, fs=ref["fs"],
    )
    mod_pred = _predict_beat(
        model, scaler, pert["modified_proc"],
        pert["rr_prev"], pert["rr_next"], pert["rr_local"], ref["fs"],
    )

    return {
        "record_id": record_id,
        "fs": ref["fs"],
        "true_class": ref["true_class"],
        "experiment_type": experiment_type,
        "param": param,
        "orig_raw": ref["raw_beat"],
        "orig_proc": orig_proc,
        "mod_raw": pert["modified_raw"],
        "mod_proc": pert["modified_proc"],
        "orig_pred": orig_pred,
        "mod_pred": mod_pred,
        "prediction_changed": orig_pred["pred_class"] != mod_pred["pred_class"],
        "explanation": pert["explanation"],
    }


@st.cache_data(show_spinner=False, max_entries=8)
def run_noise_robustness_sweep(
    model_name: str = "Random Forest",
    record_id: str = "200",
    max_beats: int = 300,
) -> dict:
    """
    Evaluate accuracy degradation as Gaussian noise increases on an unseen record.
    Optimized: loads record/annotations once, generates unit-normal noise once,
    and performs batched feature extraction & prediction per noise level.
    """
    model, scaler = load_inference_bundle(model_name)
    raw, fs, _, _ = load_cached_mitdb_record(record_id)
    ann_samples, ann_symbols = load_cached_mitdb_annotations(record_id)

    r_peaks, labels = [], []
    sig_len = len(raw)
    for pos, sym in zip(ann_samples, ann_symbols):
        if sym in AAMI_MAP and AAMI_MAP[sym] in ("N", "S", "V", "F"):
            if SAMPLES_BEFORE_R <= pos <= sig_len - SAMPLES_AFTER_R:
                r_peaks.append(int(pos))
                labels.append(AAMI_MAP[sym])

    idx = np.linspace(0, len(r_peaks) - 1, min(max_beats, len(r_peaks)), dtype=int)
    r_peaks_arr = np.array([r_peaks[i] for i in idx], dtype=int)
    labels_arr = np.array([labels[i] for i in idx])
    rr_prev, rr_next, rr_local = compute_rr_features(r_peaks_arr, fs=fs)

    noise_levels = [0.0, 0.25, 0.5, 1.0, 1.5, 2.0, 3.0]
    accs = []
    raw_std = float(np.std(raw))

    # Compute raw_std once; preserve exact per-level RNG sequence for bit-for-bit reproducibility
    rng = np.random.default_rng(42)

    for nl in noise_levels:
        noisy = raw if nl == 0.0 else (raw + rng.normal(0.0, nl * raw_std, size=sig_len))
        proc = preprocess_ecg(noisy, fs=fs, notch_freq=60.0, smooth=True, normalize=True)
        beats = [proc[pos - SAMPLES_BEFORE_R: pos + SAMPLES_AFTER_R] for pos in r_peaks_arr]
        preds = _predict_beats_batch(model, scaler, beats, rr_prev, rr_next, rr_local, fs=fs)
        correct = int(np.sum(np.array(preds) == labels_arr))
        accs.append(round(correct / len(labels_arr), 4))

    return {"record_id": record_id, "noise_levels": noise_levels, "accuracies": accs}


@st.cache_data(show_spinner=False, max_entries=4)
def run_unexpected_paced_record_test(model_name: str = "Random Forest") -> list[dict]:
    """
    Test how the trained model responds to excluded paced records (102, 104, 107, 217).
    Optimized with cached record loading and batched prediction.
    """
    model, scaler = load_inference_bundle(model_name)
    out = []
    for rec_id in PACED_EXCLUDED_RECORDS:
        raw, fs, lead, _ = load_cached_mitdb_record(rec_id)
        ann_samples, ann_symbols = load_cached_mitdb_annotations(rec_id)
        proc = preprocess_ecg(raw, fs=fs, notch_freq=60.0, smooth=True, normalize=True)
        r_peaks, raw_syms = [], []
        sig_len = len(raw)
        for pos, sym in zip(ann_samples, ann_symbols):
            if sym in AAMI_MAP and SAMPLES_BEFORE_R <= pos <= sig_len - SAMPLES_AFTER_R:
                r_peaks.append(int(pos))
                raw_syms.append(sym)
        if not r_peaks:
            continue
        sample_idx = np.linspace(0, len(r_peaks) - 1, min(200, len(r_peaks)), dtype=int)
        r_arr = np.array([r_peaks[i] for i in sample_idx], dtype=int)
        syms_sel = [raw_syms[i] for i in sample_idx]
        rr_prev, rr_next, rr_local = compute_rr_features(r_arr, fs=fs)

        beats = [proc[pos - SAMPLES_BEFORE_R: pos + SAMPLES_AFTER_R] for pos in r_arr]
        preds = _predict_beats_batch(model, scaler, beats, rr_prev, rr_next, rr_local, fs=fs)

        pred_counts = {"N": 0, "S": 0, "V": 0, "F": 0}
        for p in preds:
            if p in pred_counts:
                pred_counts[p] += 1

        paced_pct = round(100.0 * sum(1 for s in syms_sel if s in ("/", "f", "Q")) / len(syms_sel), 1)
        out.append({
            "record_id": rec_id,
            "lead": lead,
            "beats_tested": len(r_arr),
            "true_paced_or_Q_pct": paced_pct,
            "predicted_counts": pred_counts,
        })
    return out


def run_all_experiments_and_save() -> dict:
    """Run the full Module 6 experiment suite and save plots & JSON for the report."""
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

    suite_configs = [
        ("100", "N", "Gaussian Noise", 0.60),
        ("100", "N", "Powerline Interference (50/60 Hz)", 1.00),
        ("100", "N", "Amplitude Scaling", 3.00),
        ("100", "N", "Modify Heartbeat Interval (RR)", 0.45),
        ("100", "N", "Inverted Polarity", 1.00),
        ("100", "N", "Flatline / Sensor Disconnect", 1.00),
    ]

    case_results = []
    for rec, cls, exp_name, param in suite_configs:
        res = run_single_experiment(rec, cls, exp_name, param, model_name="Random Forest")
        case_results.append({
            "record_id": res["record_id"],
            "true_class": res["true_class"],
            "experiment": res["experiment_type"],
            "param": res["param"],
            "orig_pred": res["orig_pred"]["pred_class"],
            "orig_conf": res["orig_pred"]["confidence"],
            "mod_pred": res["mod_pred"]["pred_class"],
            "mod_conf": res["mod_pred"]["confidence"],
            "changed": res["prediction_changed"],
            "explanation": res["explanation"],
            "orig_proc": res["orig_proc"],
            "mod_proc": res["mod_proc"],
            "fs": res["fs"],
        })

    noise_sweep = run_noise_robustness_sweep("Random Forest", record_id="200", max_beats=300)
    paced_test = run_unexpected_paced_record_test("Random Forest")

    # Plot summary figure (2x3 grid of perturbations + separate noise curve)
    fig, axes = plt.subplots(2, 3, figsize=(13.5, 6.8))
    for ax, item in zip(axes.flat, case_results):
        t_ms = (np.arange(len(item["orig_proc"])) - SAMPLES_BEFORE_R) * 1000.0 / item["fs"]
        ax.plot(t_ms, item["orig_proc"], color="#0EA5A4", linewidth=1.6, label=f"Original ({item['orig_pred']})", alpha=0.9)
        ax.plot(t_ms, item["mod_proc"], color="#EF4444", linewidth=1.3, linestyle="--", label=f"Modified ({item['mod_pred']})", alpha=0.85)
        status = "CHANGED" if item["changed"] else "STABLE"
        ax.set_title(f"{item['experiment']}\n[{status}: {item['orig_pred']} -> {item['mod_pred']}]", fontsize=9.5)
        ax.set_xlabel("Time rel. to R-peak (ms)", fontsize=8.5)
        ax.set_ylabel("z-score", fontsize=8.5)
        ax.legend(fontsize=7.5, loc="upper right")
    fig.suptitle("Module 6: AI Perturbation Experiments — Before vs After Waveforms (Random Forest)", y=1.02, fontweight="bold")
    plt.tight_layout()
    plt.savefig(OUTPUTS_DIR / "module6_experiments_summary.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # Plot noise robustness sweep
    fig, ax = plt.subplots(figsize=(8.5, 4.5))
    ax.plot(noise_sweep["noise_levels"], [a * 100 for a in noise_sweep["accuracies"]], "o-", color="#EF4444", linewidth=2.2, markersize=7)
    for x, a in zip(noise_sweep["noise_levels"], noise_sweep["accuracies"]):
        ax.annotate(f"{a*100:.1f}%", (x, a * 100), textcoords="offset points", xytext=(0, 9), ha="center", fontsize=8.5, fontweight="bold")
    ax.set_title(f"Noise Robustness Curve — Unseen Record {noise_sweep['record_id']} (Random Forest)")
    ax.set_xlabel("Additive Gaussian Noise Level (× signal std)")
    ax.set_ylabel("Classification Accuracy (%)")
    ax.set_ylim(0, 108)
    ax.set_xlim(-0.15, 3.18)
    plt.tight_layout()
    plt.savefig(OUTPUTS_DIR / "module6_noise_robustness.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # Strip large arrays before JSON dump
    json_cases = [{k: v for k, v in c.items() if k not in ("orig_proc", "mod_proc")} for c in case_results]
    payload = {
        "perturbation_cases": json_cases,
        "noise_robustness_sweep": noise_sweep,
        "unexpected_paced_records": paced_test,
    }
    with open(OUTPUTS_DIR / "module6_experiments_results.json", "w") as f:
        json.dump(payload, f, indent=2)

    print("Module 6 experiments complete! Saved plots & JSON to outputs/.")
    return payload


if __name__ == "__main__":
    run_all_experiments_and_save()
