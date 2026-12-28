"""
eda.py
Module 1: Data Exploration & Module 2: Signal Preprocessing Visualization

Inspects the actual MIT-BIH Arrhythmia Database records, computes summary
statistics, visualizes raw & preprocessed ECG signals, heartbeat category
distributions, and normal vs abnormal heartbeat waveforms.
Saves all graphs and JSON summaries to outputs/.
"""

import json
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from download_dataset import MITDB_RECORDS
from preprocessing import (
    AAMI_MAP,
    AAMI_FULL_NAMES,
    DATASET_DIR,
    SAMPLES_BEFORE_R,
    SAMPLES_AFTER_R,
    load_mitdb_record,
    load_mitdb_annotations,
    preprocess_ecg,
    preprocess_ecg_steps,
    detect_r_peaks,
    compute_signal_stats,
)

PROJECT_ROOT = Path(__file__).resolve().parent
OUTPUTS_DIR = PROJECT_ROOT / "outputs"

# Clean modern medical-theme palette
PALETTE = {
    "N": "#0EA5A4",  # Teal
    "S": "#F59E0B",  # Amber
    "V": "#EF4444",  # Red
    "F": "#8B5CF6",  # Purple
    "Q": "#64748B",  # Slate
}


def setup_plot_style():
    plt.rcParams.update({
        "figure.facecolor": "white",
        "axes.facecolor": "#F8FAFC",
        "axes.edgecolor": "#CBD5E1",
        "axes.grid": True,
        "grid.color": "#E2E8F0",
        "grid.linestyle": "--",
        "grid.alpha": 0.8,
        "font.size": 10,
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
        "axes.labelsize": 10,
    })


def run_eda(save_outputs: bool = True) -> dict:
    """Run full Module 1 EDA and Module 2 preprocessing visual analysis."""
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    setup_plot_style()

    record_rows = []
    raw_symbol_counts = Counter()
    aami_counts = Counter()
    sample_beats = {cls: None for cls in ["N", "S", "V", "F", "Q"]}

    available_records = [
        r for r in MITDB_RECORDS
        if (DATASET_DIR / f"{r}.hea").exists() and (DATASET_DIR / f"{r}.dat").exists()
    ]
    if not available_records:
        raise FileNotFoundError(
            f"No MIT-BIH records found in {DATASET_DIR}. Run download_dataset.py first."
        )

    print(f"Exploring {len(available_records)} MIT-BIH records...")

    for rec_id in available_records:
        ecg, fs, lead_name, info = load_mitdb_record(rec_id)
        ann = load_mitdb_annotations(rec_id)
        stats = compute_signal_stats(ecg)

        rec_aami = Counter()
        for sym, pos in zip(ann.symbol, ann.sample):
            raw_symbol_counts[sym] += 1
            if sym in AAMI_MAP:
                cls = AAMI_MAP[sym]
                aami_counts[cls] += 1
                rec_aami[cls] += 1

                # Collect one clean representative waveform per AAMI class
                if sample_beats[cls] is None:
                    start = int(pos) - SAMPLES_BEFORE_R
                    end = int(pos) + SAMPLES_AFTER_R
                    if start >= 0 and end <= len(ecg):
                        seg = ecg[start:end]
                        sample_beats[cls] = {
                            "record": rec_id,
                            "symbol": sym,
                            "position": int(pos),
                            "raw_beat": seg,
                            "fs": fs,
                        }

        record_rows.append({
            "record_id": rec_id,
            "lead": lead_name,
            "all_leads": "/".join(info["leads"]),
            "fs_hz": fs,
            "samples": stats["num_samples"],
            "duration_min": round(info["duration_sec"] / 60.0, 2),
            "mean_mv": round(stats["mean"], 4),
            "variance_mv2": round(stats["variance"], 4),
            "std_mv": round(stats["std"], 4),
            "min_mv": round(stats["min"], 4),
            "max_mv": round(stats["max"], 4),
            "total_aami_beats": sum(rec_aami.values()),
            "N": rec_aami["N"],
            "S": rec_aami["S"],
            "V": rec_aami["V"],
            "F": rec_aami["F"],
            "Q": rec_aami["Q"],
        })

    df_records = pd.DataFrame(record_rows)
    if save_outputs:
        df_records.to_csv(OUTPUTS_DIR / "mitdb_record_summary.csv", index=False)

    total_samples = int(df_records["samples"].sum())
    total_aami_beats = sum(aami_counts.values())
    normal_beats = int(aami_counts["N"])
    abnormal_beats = int(total_aami_beats - normal_beats)

    summary = {
        "num_records": len(df_records),
        "sampling_frequency_hz": int(df_records["fs_hz"].mode().iloc[0]),
        "total_samples_per_channel": total_samples,
        "total_duration_hours": round(float(df_records["duration_min"].sum() / 60.0), 2),
        "total_annotations": int(sum(raw_symbol_counts.values())),
        "total_aami_beats": int(total_aami_beats),
        "normal_beats": normal_beats,
        "abnormal_beats": abnormal_beats,
        "normal_pct": round(100.0 * normal_beats / max(total_aami_beats, 1), 2),
        "abnormal_pct": round(100.0 * abnormal_beats / max(total_aami_beats, 1), 2),
        "aami_counts": {k: int(aami_counts[k]) for k in ["N", "S", "V", "F", "Q"]},
        "top_raw_symbols": {k: int(v) for k, v in raw_symbol_counts.most_common(15)},
        "aggregate_signal_stats": {
            "mean_of_record_means_mv": round(float(df_records["mean_mv"].mean()), 4),
            "mean_variance_mv2": round(float(df_records["variance_mv2"].mean()), 4),
            "global_min_mv": round(float(df_records["min_mv"].min()), 4),
            "global_max_mv": round(float(df_records["max_mv"].max()), 4),
        },
    }

    if save_outputs:
        with open(OUTPUTS_DIR / "eda_summary.json", "w") as f:
            json.dump(summary, f, indent=2)

        _plot_class_distribution(aami_counts, raw_symbol_counts)
        _plot_sample_waveforms(sample_beats)
        _plot_raw_ecg_overview("100", duration_sec=10)
        _plot_preprocessing_comparison("108", start_sec=5, duration_sec=8)
        _plot_r_peak_detection("200", start_sec=2, duration_sec=10)
        _plot_signal_statistics_across_records(df_records)

    print("EDA complete!")
    print(f"Records: {summary['num_records']} | Total samples/ch: {summary['total_samples_per_channel']:,}")
    print(f"AAMI Beats: {summary['total_aami_beats']:,} | Counts: {summary['aami_counts']}")
    return summary


def _plot_class_distribution(aami_counts: Counter, raw_symbol_counts: Counter):
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    classes = ["N", "S", "V", "F", "Q"]
    counts = [aami_counts[c] for c in classes]
    colors = [PALETTE[c] for c in classes]
    bars = axes[0].bar(classes, counts, color=colors, edgecolor="#1E293B", linewidth=0.7)
    axes[0].set_title("AAMI EC57 Heartbeat Class Distribution")
    axes[0].set_xlabel("AAMI Class")
    axes[0].set_ylabel("Number of Heartbeats (log scale)")
    axes[0].set_yscale("log")
    for bar, c in zip(bars, counts):
        axes[0].text(
            bar.get_x() + bar.get_width() / 2,
            c * 1.15,
            f"{c:,}",
            ha="center",
            va="bottom",
            fontsize=9,
            fontweight="bold",
        )

    # Normal vs Abnormal pie chart
    normal = aami_counts["N"]
    abnormal = sum(aami_counts[c] for c in ["S", "V", "F", "Q"])
    axes[1].pie(
        [normal, abnormal],
        labels=[f"Normal (N)\n{normal:,}", f"Abnormal (S/V/F/Q)\n{abnormal:,}"],
        autopct="%1.1f%%",
        startangle=140,
        colors=["#0EA5A4", "#EF4444"],
        explode=(0, 0.06),
        wedgeprops={"edgecolor": "white", "linewidth": 2},
        textprops={"fontsize": 10, "fontweight": "bold"},
    )
    axes[1].set_title("Normal vs Abnormal Heartbeat Proportion")

    plt.tight_layout()
    plt.savefig(OUTPUTS_DIR / "eda_class_distribution.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # Top raw MIT-BIH beat symbols
    fig, ax = plt.subplots(figsize=(10, 4.5))
    beat_syms = [(s, n) for s, n in raw_symbol_counts.most_common(12) if s in AAMI_MAP]
    labels = [f"{s} ({AAMI_MAP[s]})" for s, _ in beat_syms]
    vals = [n for _, n in beat_syms]
    cols = [PALETTE[AAMI_MAP[s]] for s, _ in beat_syms]
    ax.barh(labels[::-1], vals[::-1], color=cols[::-1], edgecolor="#1E293B", linewidth=0.5)
    ax.set_xscale("log")
    ax.set_title("Top MIT-BIH Beat Annotation Symbols (Mapped to AAMI Classes)")
    ax.set_xlabel("Beat Count (log scale)")
    plt.tight_layout()
    plt.savefig(OUTPUTS_DIR / "eda_raw_symbol_distribution.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def _plot_sample_waveforms(sample_beats: dict):
    classes = [c for c in ["N", "S", "V", "F", "Q"] if sample_beats[c] is not None]
    fig, axes = plt.subplots(1, len(classes), figsize=(3.2 * len(classes), 3.6), sharey=False)
    if len(classes) == 1:
        axes = [axes]

    for ax, cls in zip(axes, classes):
        item = sample_beats[cls]
        beat = item["raw_beat"]
        fs = item["fs"]
        t_ms = (np.arange(len(beat)) - SAMPLES_BEFORE_R) * 1000.0 / fs
        ax.plot(t_ms, beat, color=PALETTE[cls], linewidth=2.0)
        ax.axvline(0, color="#334155", linestyle=":", linewidth=1.0, label="R-peak")
        ax.set_title(f"{cls}: {AAMI_FULL_NAMES[cls]}\n(Rec {item['record']}, sym '{item['symbol']}')", fontsize=9.5)
        ax.set_xlabel("Time rel. to R-peak (ms)")
        ax.set_ylabel("Amplitude (mV)" if cls == classes[0] else "")

    fig.suptitle("Representative Heartbeat Waveforms by AAMI Category (Raw MIT-BIH)", y=1.03, fontweight="bold")
    plt.tight_layout()
    plt.savefig(OUTPUTS_DIR / "eda_heartbeat_categories.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def _plot_raw_ecg_overview(record_id: str = "100", duration_sec: int = 10):
    ecg, fs, lead, _ = load_mitdb_record(record_id)
    ann = load_mitdb_annotations(record_id)
    n = duration_sec * fs
    t = np.arange(n) / fs

    fig, ax = plt.subplots(figsize=(13, 4))
    ax.plot(t, ecg[:n], color="#0F766E", linewidth=1.2, label=f"Raw ECG ({lead})")
    for pos, sym in zip(ann.sample, ann.symbol):
        if pos < n and sym in AAMI_MAP:
            cls = AAMI_MAP[sym]
            ax.scatter(pos / fs, ecg[pos], color=PALETTE[cls], s=36, zorder=5)
            ax.text(pos / fs, ecg[pos] + 0.08, sym, ha="center", fontsize=8, fontweight="bold", color=PALETTE[cls])
    ax.set_title(f"MIT-BIH Record {record_id} — First {duration_sec} Seconds ({lead}, {fs} Hz)")
    ax.set_xlabel("Time (seconds)")
    ax.set_ylabel("Amplitude (mV)")
    ax.legend(loc="upper right")
    plt.tight_layout()
    plt.savefig(OUTPUTS_DIR / "eda_sample_ecg_waveform.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def _plot_preprocessing_comparison(record_id: str = "108", start_sec: int = 5, duration_sec: int = 8):
    """Module 2 graph: step-by-step comparison of raw vs filtered/smoothed/normalized ECG."""
    ecg, fs, lead, _ = load_mitdb_record(record_id)
    s0 = start_sec * fs
    s1 = (start_sec + duration_sec) * fs
    # Process with padding so edge transients don't skew the plot
    pad = 2 * fs
    p0, p1 = max(0, s0 - pad), min(len(ecg), s1 + pad)
    steps = preprocess_ecg_steps(ecg[p0:p1], fs=fs, notch_freq=60.0)
    sl = slice(s0 - p0, s1 - p0)
    t = np.arange(s1 - s0) / fs

    fig, axes = plt.subplots(4, 1, figsize=(13, 9), sharex=True)
    configs = [
        ("raw", "1. Raw ECG Signal (with baseline wander & noise)", "#64748B", "mV"),
        ("bandpass", "2. After Butterworth Bandpass Filter (0.5 - 40 Hz)", "#0284C7", "mV"),
        ("notched", "3. After 60 Hz Notch Filter (powerline removal)", "#7C3AED", "mV"),
        ("normalized", "4. After Savitzky-Golay Smoothing + Z-Score Normalization", "#0EA5A4", "z-score"),
    ]
    for ax, (key, title, color, unit) in zip(axes, configs):
        ax.plot(t, steps[key][sl], color=color, linewidth=1.3)
        ax.set_title(title, fontsize=10.5)
        ax.set_ylabel(unit)
    axes[-1].set_xlabel("Time (seconds)")
    fig.suptitle(f"Module 2: Signal Preprocessing Pipeline — Record {record_id} ({lead})", y=1.01, fontweight="bold")
    plt.tight_layout()
    plt.savefig(OUTPUTS_DIR / "module2_preprocessing_comparison.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def _plot_r_peak_detection(record_id: str = "200", start_sec: int = 2, duration_sec: int = 10):
    ecg, fs, lead, _ = load_mitdb_record(record_id)
    s0 = start_sec * fs
    s1 = (start_sec + duration_sec) * fs
    seg_raw = ecg[s0:s1]
    seg_proc = preprocess_ecg(seg_raw, fs=fs, notch_freq=60.0, smooth=True, normalize=True)
    detected = detect_r_peaks(seg_proc, fs=fs, already_filtered=True)

    ann = load_mitdb_annotations(record_id)
    true_peaks = [p - s0 for p, sym in zip(ann.sample, ann.symbol) if s0 <= p < s1 and sym in AAMI_MAP]
    t = np.arange(len(seg_proc)) / fs

    fig, ax = plt.subplots(figsize=(13, 4.2))
    ax.plot(t, seg_proc, color="#0F766E", linewidth=1.3, label="Preprocessed ECG")
    if len(detected) > 0:
        ax.scatter(detected / fs, seg_proc[detected], color="#EF4444", s=60, zorder=5, label=f"Detected R-peaks ({len(detected)})")
    if true_peaks:
        ax.scatter(np.array(true_peaks) / fs, seg_proc[true_peaks] + 0.18, color="#2563EB", marker="v", s=38, zorder=4, label=f"PhysioNet Annotations ({len(true_peaks)})")
    ax.set_title(f"Module 2: Pan-Tompkins-Inspired R-Peak Detection — Record {record_id} ({lead})")
    ax.set_xlabel("Time (seconds)")
    ax.set_ylabel("Normalized Amplitude (z-score)")
    ax.legend(loc="upper right")
    plt.tight_layout()
    plt.savefig(OUTPUTS_DIR / "module2_r_peak_detection.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def _plot_signal_statistics_across_records(df: pd.DataFrame):
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    axes[0].bar(df["record_id"], df["std_mv"], color="#0EA5A4", width=0.8)
    axes[0].set_title("Signal Standard Deviation Across All 48 Records")
    axes[0].set_xlabel("MIT-BIH Record ID")
    axes[0].set_ylabel("Std. Dev. (mV)")
    axes[0].tick_params(axis="x", rotation=90, labelsize=7)

    axes[1].plot(df["record_id"], df["max_mv"], "o-", color="#EF4444", markersize=3.5, label="Max (mV)")
    axes[1].plot(df["record_id"], df["min_mv"], "o-", color="#2563EB", markersize=3.5, label="Min (mV)")
    axes[1].plot(df["record_id"], df["mean_mv"], "o-", color="#0F766E", markersize=3.0, label="Mean (mV)")
    axes[1].set_title("Signal Min / Mean / Max Amplitude Across Records")
    axes[1].set_xlabel("MIT-BIH Record ID")
    axes[1].set_ylabel("Amplitude (mV)")
    axes[1].tick_params(axis="x", rotation=90, labelsize=7)
    axes[1].legend()

    plt.tight_layout()
    plt.savefig(OUTPUTS_DIR / "eda_record_statistics.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    run_eda(save_outputs=True)
