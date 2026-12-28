"""
evaluation.py
Module 4: Comprehensive Model Evaluation

Evaluates trained Random Forest and SVM models strictly on the unseen DS2
test records (22 disjoint patients), saving all metrics and figures:
- Accuracy, Precision, Recall, F1-score (weighted & macro)
- Binary Normal vs Abnormal detection performance
- Confusion matrices (4-class AAMI & binary)
- Full classification reports
- Training vs Validation (GroupKFold) comparison & overfitting diagnosis
- Random Forest vs SVM comparison chart
- Random Forest feature importance chart
- Examples of correctly and incorrectly classified heartbeats from unseen records
"""

import json
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
)

from preprocessing import (
    AAMI_MAP,
    AAMI_FULL_NAMES,
    MODEL_CLASSES,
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


def _compute_metrics(y_true: np.ndarray, y_pred: np.ndarray, labels: list[str]) -> dict:
    report_dict = classification_report(
        y_true, y_pred, labels=labels, output_dict=True, zero_division=0
    )
    cm = confusion_matrix(y_true, y_pred, labels=labels)

    # Also compute binary Normal (N) vs Abnormal (S/V/F) view
    y_true_bin = np.where(y_true == "N", 0, 1)
    y_pred_bin = np.where(y_pred == "N", 0, 1)
    cm_bin = confusion_matrix(y_true_bin, y_pred_bin, labels=[0, 1])

    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision_weighted": float(precision_score(y_true, y_pred, average="weighted", zero_division=0)),
        "recall_weighted": float(recall_score(y_true, y_pred, average="weighted", zero_division=0)),
        "f1_weighted": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
        "precision_macro": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "recall_macro": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "confusion_matrix": cm.tolist(),
        "classification_report": report_dict,
        "classification_report_text": classification_report(y_true, y_pred, labels=labels, zero_division=0),
        "binary": {
            "accuracy": float(accuracy_score(y_true_bin, y_pred_bin)),
            "precision_abnormal": float(precision_score(y_true_bin, y_pred_bin, zero_division=0)),
            "recall_abnormal": float(recall_score(y_true_bin, y_pred_bin, zero_division=0)),
            "f1_abnormal": float(f1_score(y_true_bin, y_pred_bin, zero_division=0)),
            "confusion_matrix": cm_bin.tolist(),
        },
    }


def _diagnose_fit(train_acc: float, val_acc: float, test_acc: float) -> str:
    gap = train_acc - val_acc
    if val_acc < 0.70:
        return f"Signs of underfitting (validation accuracy {val_acc:.2%})."
    elif gap > 0.12:
        return f"Moderate-to-high overfitting risk (train-val gap {gap:.2%}; train {train_acc:.2%} vs val {val_acc:.2%}, unseen test {test_acc:.2%})."
    elif gap > 0.06:
        return f"Mild overfitting (train-val gap {gap:.2%}; typical for inter-patient ECG generalization)."
    else:
        return f"Well-generalized fit (train-val gap only {gap:.2%}; test accuracy {test_acc:.2%})."


def evaluate_models() -> dict:
    """Evaluate saved Random Forest and SVM models on unseen DS2 records."""
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

    rf_model = joblib.load(MODELS_DIR / "random_forest_model.joblib")
    svm_model = joblib.load(MODELS_DIR / "svm_model.joblib")
    scaler = joblib.load(MODELS_DIR / "scaler.joblib")
    with open(MODELS_DIR / "metadata.json") as f:
        metadata = json.load(f)

    cache = np.load(MODELS_DIR / "feature_cache.npz", allow_pickle=True)
    X_train, y_train = cache["X_train"], cache["y_train"]
    X_test, y_test, groups_test = cache["X_test"], cache["y_test"], cache["groups_test"]

    X_train_sc = scaler.transform(X_train)
    X_test_sc = scaler.transform(X_test)

    models = {"Random Forest": rf_model, "SVM (RBF)": svm_model}
    results = {}

    for name, clf in models.items():
        y_train_pred = clf.predict(X_train_sc)
        y_test_pred = clf.predict(X_test_sc)

        tr_acc = float(accuracy_score(y_train, y_train_pred))
        test_m = _compute_metrics(y_test, y_test_pred, MODEL_CLASSES)
        cv = metadata["cv_metrics"][name]
        fit_note = _diagnose_fit(tr_acc, cv["val_acc_mean"], test_m["accuracy"])

        results[name] = {
            "train_accuracy": tr_acc,
            "cv_train_accuracy": cv["train_acc_mean"],
            "cv_val_accuracy": cv["val_acc_mean"],
            "cv_val_macro_f1": cv["val_f1_mean"],
            "test_metrics": test_m,
            "fit_diagnosis": fit_note,
        }

        print(f"\n=== {name} (Unseen DS2: {len(y_test):,} beats across 22 patients) ===")
        print(f"Train Acc: {tr_acc:.4f} | CV Val Acc: {cv['val_acc_mean']:.4f} | Unseen Test Acc: {test_m['accuracy']:.4f}")
        print(f"Weighted  P/R/F1: {test_m['precision_weighted']:.4f} / {test_m['recall_weighted']:.4f} / {test_m['f1_weighted']:.4f}")
        print(f"Macro     P/R/F1: {test_m['precision_macro']:.4f} / {test_m['recall_macro']:.4f} / {test_m['f1_macro']:.4f}")
        print(f"Binary Abnormal Detection — Acc: {test_m['binary']['accuracy']:.4f} | Rec: {test_m['binary']['recall_abnormal']:.4f} | Prec: {test_m['binary']['precision_abnormal']:.4f} | F1: {test_m['binary']['f1_abnormal']:.4f}")
        print(f"Fit Diagnosis: {fit_note}")
        print(test_m["classification_report_text"])

    # Determine best model by binary abnormal F1 + weighted F1 balanced score
    best_model_name = max(
        results.keys(),
        key=lambda n: 0.5 * results[n]["test_metrics"]["f1_weighted"] + 0.5 * results[n]["test_metrics"]["f1_macro"],
    )

    # Save per-record accuracy summary on unseen DS2
    best_clf = models[best_model_name]
    y_test_pred_best = best_clf.predict(X_test_sc)
    rec_rows = []
    for rec in sorted(np.unique(groups_test)):
        mask = groups_test == rec
        yt, yp = y_test[mask], y_test_pred_best[mask]
        rec_rows.append({
            "record_id": str(rec),
            "beats": int(mask.sum()),
            "accuracy": round(float(accuracy_score(yt, yp)), 4),
            "abnormal_true": int(np.sum(yt != "N")),
            "abnormal_pred": int(np.sum(yp != "N")),
        })
    df_rec = pd.DataFrame(rec_rows)
    df_rec.to_csv(OUTPUTS_DIR / "module4_unseen_record_results.csv", index=False)

    # Generate all required plots
    _plot_confusion_matrices(results)
    _plot_model_comparison(results)
    _plot_train_vs_val_cv(metadata["cv_metrics"], results)
    _plot_feature_importance(rf_model)
    _plot_correct_and_incorrect_examples(best_clf, scaler, best_model_name)

    payload = {
        "best_model": best_model_name,
        "models": results,
        "per_record_results": rec_rows,
    }
    with open(OUTPUTS_DIR / "evaluation_results.json", "w") as f:
        json.dump(payload, f, indent=2)

    print(f"\nEvaluation complete! Best balanced model: {best_model_name}")
    print(f"All graphs and JSON results saved to {OUTPUTS_DIR}.")
    return payload


def _plot_confusion_matrices(results: dict):
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    for col, name in enumerate(["Random Forest", "SVM (RBF)"]):
        cm_4 = np.array(results[name]["test_metrics"]["confusion_matrix"])
        cm_4_norm = cm_4.astype(float) / np.maximum(cm_4.sum(axis=1, keepdims=True), 1)
        annot_4 = np.array([[f"{cm_4[i,j]:,}\n({cm_4_norm[i,j]*100:.1f}%)" for j in range(len(MODEL_CLASSES))] for i in range(len(MODEL_CLASSES))])
        sns.heatmap(
            cm_4_norm,
            annot=annot_4,
            fmt="",
            cmap="YlGnBu" if col == 0 else "Blues",
            xticklabels=MODEL_CLASSES,
            yticklabels=MODEL_CLASSES,
            vmin=0, vmax=1,
            ax=axes[0, col],
            cbar=False,
        )
        axes[0, col].set_title(f"{name} — 4-Class AAMI Confusion Matrix")
        axes[0, col].set_xlabel("Predicted Class")
        axes[0, col].set_ylabel("True Class")

        cm_2 = np.array(results[name]["test_metrics"]["binary"]["confusion_matrix"])
        cm_2_norm = cm_2.astype(float) / np.maximum(cm_2.sum(axis=1, keepdims=True), 1)
        annot_2 = np.array([[f"{cm_2[i,j]:,}\n({cm_2_norm[i,j]*100:.1f}%)" for j in range(2)] for i in range(2)])
        sns.heatmap(
            cm_2_norm,
            annot=annot_2,
            fmt="",
            cmap="Greens" if col == 0 else "Purples",
            xticklabels=["Normal (N)", "Abnormal (S/V/F)"],
            yticklabels=["Normal (N)", "Abnormal (S/V/F)"],
            vmin=0, vmax=1,
            ax=axes[1, col],
            cbar=False,
        )
        axes[1, col].set_title(f"{name} — Binary Normal vs Abnormal")
        axes[1, col].set_xlabel("Predicted")
        axes[1, col].set_ylabel("True")

    plt.tight_layout()
    plt.savefig(OUTPUTS_DIR / "module4_confusion_matrices.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def _plot_model_comparison(results: dict):
    metrics_labels = [
        "Accuracy\n(4-class)",
        "Precision\n(weighted)",
        "Recall\n(weighted)",
        "F1-Score\n(weighted)",
        "F1-Score\n(macro)",
        "Abnormal F1\n(binary)",
    ]
    rf_m = results["Random Forest"]["test_metrics"]
    svm_m = results["SVM (RBF)"]["test_metrics"]
    rf_vals = [
        rf_m["accuracy"], rf_m["precision_weighted"], rf_m["recall_weighted"],
        rf_m["f1_weighted"], rf_m["f1_macro"], rf_m["binary"]["f1_abnormal"],
    ]
    svm_vals = [
        svm_m["accuracy"], svm_m["precision_weighted"], svm_m["recall_weighted"],
        svm_m["f1_weighted"], svm_m["f1_macro"], svm_m["binary"]["f1_abnormal"],
    ]

    x = np.arange(len(metrics_labels))
    w = 0.36
    fig, ax = plt.subplots(figsize=(11.5, 5))
    b1 = ax.bar(x - w / 2, rf_vals, w, label="Random Forest", color="#0EA5A4", edgecolor="#0F172A", linewidth=0.6)
    b2 = ax.bar(x + w / 2, svm_vals, w, label="SVM (RBF)", color="#3B82F6", edgecolor="#0F172A", linewidth=0.6)
    ax.set_xticks(x)
    ax.set_xticklabels(metrics_labels)
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("Score")
    ax.set_title("Model Comparison on Unseen DS2 Patients (Inter-Patient Evaluation)")
    ax.legend()

    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.015, f"{h:.3f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")

    plt.tight_layout()
    plt.savefig(OUTPUTS_DIR / "module4_model_comparison.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def _plot_train_vs_val_cv(cv_metrics: dict, results: dict):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), sharey=True)
    for ax, name in zip(axes, ["Random Forest", "SVM (RBF)"]):
        cv = cv_metrics[name]
        folds = np.arange(1, cv["n_splits"] + 1)
        ax.plot(folds, cv["train_acc_folds"], "o-", color="#0F766E", linewidth=2, label="Train Accuracy (DS1 fold)")
        ax.plot(folds, cv["val_acc_folds"], "s-", color="#F59E0B", linewidth=2, label="Val Accuracy (held-out patients)")
        ax.axhline(results[name]["test_metrics"]["accuracy"], color="#EF4444", linestyle="--", linewidth=1.8, label=f"Unseen DS2 Test ({results[name]['test_metrics']['accuracy']:.3f})")
        ax.set_title(f"{name}: Train vs Validation vs Unseen Test")
        ax.set_xlabel("Record-Wise GroupKFold Split")
        ax.set_ylabel("Accuracy")
        ax.set_xticks(folds)
        ax.set_ylim(0.5, 1.03)
        ax.legend(fontsize=8.5, loc="lower left")

    plt.tight_layout()
    plt.savefig(OUTPUTS_DIR / "module4_train_vs_val.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def _plot_feature_importance(rf_model):
    importances = rf_model.feature_importances_
    order = np.argsort(importances)[-15:]
    fig, ax = plt.subplots(figsize=(9.5, 5.5))
    ax.barh([FEATURE_NAMES[i] for i in order], importances[order], color="#0EA5A4", edgecolor="#0F172A", linewidth=0.5)
    ax.set_title("Top 15 Most Important ECG Features (Random Forest)")
    ax.set_xlabel("Gini Importance Score")
    plt.tight_layout()
    plt.savefig(OUTPUTS_DIR / "module4_feature_importance.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def _plot_correct_and_incorrect_examples(clf, scaler, model_name: str):
    """Collect real correct & misclassified heartbeat examples from unseen DS2 records."""
    probe_records = ["200", "213", "221", "233"]
    correct_examples, wrong_examples = [], []

    for rec_id in probe_records:
        ecg, fs, _, _ = load_mitdb_record(rec_id)
        ann = load_mitdb_annotations(rec_id)
        proc = preprocess_ecg(ecg, fs=fs, notch_freq=60.0, smooth=True, normalize=True)

        r_peaks, labels = [], []
        for pos, sym in zip(ann.sample, ann.symbol):
            if sym in AAMI_MAP and AAMI_MAP[sym] in MODEL_CLASSES:
                r_peaks.append(int(pos))
                labels.append(AAMI_MAP[sym])
        beats, valid_peaks = segment_heartbeats(proc, np.array(r_peaks, dtype=int), SAMPLES_BEFORE_R, SAMPLES_AFTER_R)
        pos_map = dict(zip(r_peaks, labels))
        y_true = np.array([pos_map[int(p)] for p in valid_peaks])
        feats = extract_features_batch(beats, valid_peaks, fs=fs, r_idx=SAMPLES_BEFORE_R)
        y_pred = clf.predict(scaler.transform(feats))

        for i in range(len(y_true)):
            t_cls, p_cls = y_true[i], y_pred[i]
            if t_cls == p_cls and len(correct_examples) < 3:
                if t_cls not in [e["true"] for e in correct_examples]:
                    correct_examples.append({
                        "record": rec_id, "true": str(t_cls), "pred": str(p_cls),
                        "beat": beats[i], "fs": fs,
                    })
            elif t_cls != p_cls and len(wrong_examples) < 3:
                pair = (str(t_cls), str(p_cls))
                if pair not in [(e["true"], e["pred"]) for e in wrong_examples]:
                    wrong_examples.append({
                        "record": rec_id, "true": str(t_cls), "pred": str(p_cls),
                        "beat": beats[i], "fs": fs,
                    })

    fig, axes = plt.subplots(2, 3, figsize=(12.5, 6.2))
    for col in range(3):
        if col < len(correct_examples):
            ex = correct_examples[col]
            t_ms = (np.arange(len(ex["beat"])) - SAMPLES_BEFORE_R) * 1000.0 / ex["fs"]
            axes[0, col].plot(t_ms, ex["beat"], color="#10B981", linewidth=2)
            axes[0, col].axvline(0, color="#334155", linestyle=":", linewidth=1)
            axes[0, col].set_title(f"CORRECT | Rec {ex['record']}\nTrue: {ex['true']} | Pred: {ex['pred']}", color="#065F46", fontsize=9.5)
        axes[0, col].set_ylabel("z-score" if col == 0 else "")

        if col < len(wrong_examples):
            ex = wrong_examples[col]
            t_ms = (np.arange(len(ex["beat"])) - SAMPLES_BEFORE_R) * 1000.0 / ex["fs"]
            axes[1, col].plot(t_ms, ex["beat"], color="#EF4444", linewidth=2)
            axes[1, col].axvline(0, color="#334155", linestyle=":", linewidth=1)
            axes[1, col].set_title(f"MISCLASSIFIED | Rec {ex['record']}\nTrue: {ex['true']} | Pred: {ex['pred']}", color="#991B1B", fontsize=9.5)
        axes[1, col].set_xlabel("Time rel. to R-peak (ms)")
        axes[1, col].set_ylabel("z-score" if col == 0 else "")

    fig.suptitle(f"Correctly vs Incorrectly Classified Beats on Unseen Records ({model_name})", y=1.02, fontweight="bold")
    plt.tight_layout()
    plt.savefig(OUTPUTS_DIR / "module4_correct_vs_incorrect.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    evaluate_models()
