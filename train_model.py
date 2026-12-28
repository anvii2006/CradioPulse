"""
train_model.py
Module 3: Feature Extraction and Machine Learning Model Building

Implements leak-free inter-patient training using the standard de Chazal et al.
(2004) DS1 / DS2 record-wise split of the MIT-BIH Arrhythmia Database:
- DS1 (22 records) -> Training & record-wise GroupKFold validation
- DS2 (22 records) -> Completely unseen test set
- Paced records (102, 104, 107, 217) -> Excluded from training (used in Module 6)

Trains and compares:
1. Random Forest Classifier (balanced_subsample class weights)
2. Support Vector Machine with RBF kernel (balanced class weights)

Saves trained models, fitted StandardScaler, and experiment metadata to models/.
"""

import json
import time
from collections import Counter
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, f1_score

from preprocessing import (
    AAMI_MAP,
    MODEL_CLASSES,
    DS1_TRAIN_RECORDS,
    DS2_TEST_RECORDS,
    SAMPLES_BEFORE_R,
    SAMPLES_AFTER_R,
    load_mitdb_record,
    load_mitdb_annotations,
    preprocess_ecg,
    segment_heartbeats,
)
from feature_extraction import FEATURE_NAMES, extract_features_batch

PROJECT_ROOT = Path(__file__).resolve().parent
MODELS_DIR = PROJECT_ROOT / "models"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"


def build_dataset_from_records(
    record_ids: list[str],
    include_classes: set[str] | None = None,
    max_beats_per_record: int | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[int]]:
    """
    Load records, preprocess each full record, segment annotated heartbeats,
    and extract the 37-element feature vector per beat.

    Returns:
        X: features (N, 37)
        y: class labels ('N','S','V','F')
        groups: record_id per beat (for leak-free GroupKFold)
        beats: raw-length preprocessed beat waveforms (N, 252)
        positions: sample index of each beat's R-peak inside its record
    """
    target_classes = include_classes or set(MODEL_CLASSES)
    all_X, all_y, all_groups, all_beats, all_pos = [], [], [], [], []

    for rec_id in record_ids:
        ecg, fs, lead_name, _ = load_mitdb_record(rec_id)
        ann = load_mitdb_annotations(rec_id)

        # Full-record preprocessing (zero-phase bandpass + 60 Hz notch + smoothing + z-score)
        proc = preprocess_ecg(ecg, fs=fs, notch_freq=60.0, smooth=True, normalize=True)

        # Collect valid beat annotations
        r_peaks, labels = [], []
        for pos, sym in zip(ann.sample, ann.symbol):
            if sym in AAMI_MAP:
                cls = AAMI_MAP[sym]
                if cls in target_classes:
                    r_peaks.append(int(pos))
                    labels.append(cls)

        if not r_peaks:
            continue

        r_peaks_arr = np.array(r_peaks, dtype=int)
        beats, valid_peaks = segment_heartbeats(proc, r_peaks_arr, SAMPLES_BEFORE_R, SAMPLES_AFTER_R)

        # Match labels to valid peaks (those not clipped at record boundaries)
        pos_to_label = dict(zip(r_peaks, labels))
        valid_labels = np.array([pos_to_label[int(p)] for p in valid_peaks])

        feats = extract_features_batch(beats, valid_peaks, fs=fs, r_idx=SAMPLES_BEFORE_R)

        if max_beats_per_record is not None and len(feats) > max_beats_per_record:
            # Keep every beat up to cap evenly spaced
            idx = np.linspace(0, len(feats) - 1, max_beats_per_record, dtype=int)
            feats = feats[idx]
            valid_labels = valid_labels[idx]
            beats = beats[idx]
            valid_peaks = valid_peaks[idx]

        all_X.append(feats)
        all_y.append(valid_labels)
        all_groups.append(np.array([rec_id] * len(feats)))
        all_beats.append(beats)
        all_pos.extend(valid_peaks.tolist())

    X = np.vstack(all_X)
    y = np.concatenate(all_y)
    groups = np.concatenate(all_groups)
    beats_arr = np.vstack(all_beats)
    return X, y, groups, beats_arr, all_pos


def balanced_subsample_for_svm(
    X: np.ndarray,
    y: np.ndarray,
    max_majority: int = 7500,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Create a class-aware training subset for RBF SVM so training finishes quickly
    while retaining ALL minority arrhythmia beats (S, V, F).
    """
    rng = np.random.default_rng(seed)
    chosen = []
    for cls in MODEL_CLASSES:
        idx = np.where(y == cls)[0]
        if cls == "N" and len(idx) > max_majority:
            idx = rng.choice(idx, size=max_majority, replace=False)
        chosen.append(idx)
    merged = np.concatenate(chosen)
    rng.shuffle(merged)
    return X[merged], y[merged]


def compute_group_cv_metrics(model, X: np.ndarray, y: np.ndarray, groups: np.ndarray, n_splits: int = 5):
    """Run record-wise GroupKFold cross-validation inside DS1 to inspect generalization & overfitting."""
    gkf = GroupKFold(n_splits=n_splits)
    train_accs, val_accs, train_f1s, val_f1s = [], [], [], []

    for fold, (tr_idx, va_idx) in enumerate(gkf.split(X, y, groups), start=1):
        scaler_fold = StandardScaler()
        X_tr = scaler_fold.fit_transform(X[tr_idx])
        X_va = scaler_fold.transform(X[va_idx])
        y_tr, y_va = y[tr_idx], y[va_idx]

        # Clone-style fresh fit
        from sklearn.base import clone
        clf = clone(model)
        if isinstance(clf, SVC):
            X_tr_fit, y_tr_fit = balanced_subsample_for_svm(X_tr, y_tr, max_majority=4500, seed=42 + fold)
            clf.fit(X_tr_fit, y_tr_fit)
        else:
            clf.fit(X_tr, y_tr)

        tr_pred = clf.predict(X_tr)
        va_pred = clf.predict(X_va)

        train_accs.append(float(accuracy_score(y_tr, tr_pred)))
        val_accs.append(float(accuracy_score(y_va, va_pred)))
        train_f1s.append(float(f1_score(y_tr, tr_pred, average="macro", zero_division=0)))
        val_f1s.append(float(f1_score(y_va, va_pred, average="macro", zero_division=0)))

    return {
        "n_splits": n_splits,
        "train_acc_folds": train_accs,
        "val_acc_folds": val_accs,
        "train_f1_folds": train_f1s,
        "val_f1_folds": val_f1s,
        "train_acc_mean": float(np.mean(train_accs)),
        "val_acc_mean": float(np.mean(val_accs)),
        "train_f1_mean": float(np.mean(train_f1s)),
        "val_f1_mean": float(np.mean(val_f1s)),
    }


def train_and_save_models():
    """Main training entry point: extracts DS1/DS2 features, trains RF & SVM, saves artifacts."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    print("Step 1/4: Extracting features from DS1 (22 training records)...")
    X_train, y_train, groups_train, _, _ = build_dataset_from_records(DS1_TRAIN_RECORDS)
    print(f"  DS1 shape: {X_train.shape} | Distribution: {dict(Counter(y_train))}")

    print("Step 2/4: Extracting features from DS2 (22 unseen test records)...")
    X_test, y_test, groups_test, _, _ = build_dataset_from_records(DS2_TEST_RECORDS)
    print(f"  DS2 shape: {X_test.shape} | Distribution: {dict(Counter(y_test))}")

    # Save cached test/train arrays for fast reproducible evaluation without re-reading raw records
    np.savez_compressed(
        MODELS_DIR / "feature_cache.npz",
        X_train=X_train,
        y_train=y_train,
        groups_train=groups_train,
        X_test=X_test,
        y_test=y_test,
        groups_test=groups_test,
    )

    # Fit scaler ONLY on DS1 (prevents data leakage!)
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # Define models with sensible regularization and imbalance handling
    rf_model = RandomForestClassifier(
        n_estimators=220,
        max_depth=16,
        min_samples_leaf=4,
        min_samples_split=8,
        max_features="sqrt",
        class_weight="balanced_subsample",
        n_jobs=-1,
        random_state=42,
    )

    svm_model = SVC(
        C=2.5,
        kernel="rbf",
        gamma="scale",
        class_weight="balanced",
        probability=True,
        random_state=42,
    )

    print("Step 3/4: Running 5-fold record-wise GroupKFold CV inside DS1...")
    rf_cv = compute_group_cv_metrics(rf_model, X_train, y_train, groups_train, n_splits=5)
    print(f"  RF  CV Train Acc: {rf_cv['train_acc_mean']:.4f} | Val Acc: {rf_cv['val_acc_mean']:.4f} | Val Macro F1: {rf_cv['val_f1_mean']:.4f}")

    svm_cv = compute_group_cv_metrics(svm_model, X_train, y_train, groups_train, n_splits=5)
    print(f"  SVM CV Train Acc: {svm_cv['train_acc_mean']:.4f} | Val Acc: {svm_cv['val_acc_mean']:.4f} | Val Macro F1: {svm_cv['val_f1_mean']:.4f}")

    print("Step 4/4: Fitting final Random Forest and SVM models on full DS1...")
    rf_t0 = time.time()
    rf_model.fit(X_train_scaled, y_train)
    rf_train_time = round(time.time() - rf_t0, 2)

    X_svm_sub, y_svm_sub = balanced_subsample_for_svm(X_train_scaled, y_train, max_majority=7500, seed=42)
    print(f"  SVM training subset: {X_svm_sub.shape} | Distribution: {dict(Counter(y_svm_sub))}")
    svm_t0 = time.time()
    svm_model.fit(X_svm_sub, y_svm_sub)
    svm_train_time = round(time.time() - svm_t0, 2)

    # Quick sanity check on unseen DS2
    rf_test_acc = float(accuracy_score(y_test, rf_model.predict(X_test_scaled)))
    svm_test_acc = float(accuracy_score(y_test, svm_model.predict(X_test_scaled)))
    print(f"\nQuick unseen DS2 accuracy check:")
    print(f"  Random Forest: {rf_test_acc:.4f} (trained in {rf_train_time}s)")
    print(f"  SVM (RBF):     {svm_test_acc:.4f} (trained in {svm_train_time}s)")

    # Save artifacts
    joblib.dump(rf_model, MODELS_DIR / "random_forest_model.joblib", compress=3)
    joblib.dump(svm_model, MODELS_DIR / "svm_model.joblib", compress=3)
    joblib.dump(scaler, MODELS_DIR / "scaler.joblib")

    metadata = {
        "project": "Real-Time ECG Arrhythmia Detection and Heart Monitoring System",
        "dataset": "MIT-BIH Arrhythmia Database (PhysioNet mitdb 1.0.0)",
        "split_protocol": "Inter-patient de Chazal et al. (2004) DS1/DS2 record-wise split",
        "classes": MODEL_CLASSES,
        "feature_names": FEATURE_NAMES,
        "num_features": len(FEATURE_NAMES),
        "sampling_rate_hz": 360,
        "samples_before_r": SAMPLES_BEFORE_R,
        "samples_after_r": SAMPLES_AFTER_R,
        "ds1_train_records": DS1_TRAIN_RECORDS,
        "ds2_test_records": DS2_TEST_RECORDS,
        "train_samples": int(len(X_train)),
        "test_samples": int(len(X_test)),
        "train_distribution": {k: int(v) for k, v in Counter(y_train).items()},
        "test_distribution": {k: int(v) for k, v in Counter(y_test).items()},
        "svm_subsample_distribution": {k: int(v) for k, v in Counter(y_svm_sub).items()},
        "svm_subsample_size": int(len(X_svm_sub)),
        "train_times_sec": {
            "Random Forest": rf_train_time,
            "SVM (RBF)": svm_train_time,
        },
        "cv_metrics": {
            "Random Forest": rf_cv,
            "SVM (RBF)": svm_cv,
        },
        "total_pipeline_time_sec": round(time.time() - t0, 2),
    }

    with open(MODELS_DIR / "metadata.json", "w") as f:
        json.dump(metadata, f, indent=2)

    print(f"\nSaved models and metadata to {MODELS_DIR} (total time: {metadata['total_pipeline_time_sec']}s).")
    return metadata


if __name__ == "__main__":
    train_and_save_models()
