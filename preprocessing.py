"""
preprocessing.py
Module 2: ECG Signal Preprocessing

Provides:
- Butterworth bandpass filtering (baseline wander & high-frequency noise removal)
- IIR notch filtering (50/60 Hz powerline interference removal)
- Savitzky-Golay smoothing
- Z-score / min-max signal normalization
- Pan-Tompkins-inspired R-peak detection
- Fixed-length heartbeat window segmentation
- Lead selection and MIT-BIH record loading utilities
"""

from pathlib import Path
import numpy as np
from scipy import signal
import wfdb

# Standard MIT-BIH sampling frequency and beat segmentation constants
FS_DEFAULT = 360
SAMPLES_BEFORE_R = 90   # 250 ms before R-peak (captures P wave & Q wave)
SAMPLES_AFTER_R = 162   # 450 ms after R-peak (captures S wave & T wave)
BEAT_WINDOW_LEN = SAMPLES_BEFORE_R + SAMPLES_AFTER_R  # 252 samples (~0.70 s)

# AAMI EC57 beat annotation mapping
# Non-beat annotations (rhythm changes, noise markers, etc.) are excluded.
AAMI_MAP = {
    # N: Normal and bundle branch block / escape beats
    "N": "N", "L": "N", "R": "N", "e": "N", "j": "N",
    # S: Supraventricular ectopic beats
    "A": "S", "a": "S", "J": "S", "S": "S",
    # V: Ventricular ectopic beats
    "V": "V", "E": "V",
    # F: Fusion beats
    "F": "F",
    # Q: Unknown / paced / unclassifiable beats
    "/": "Q", "f": "Q", "Q": "Q",
}

AAMI_FULL_NAMES = {
    "N": "Normal Beat",
    "S": "Supraventricular Ectopic",
    "V": "Ventricular Ectopic",
    "F": "Fusion Beat",
    "Q": "Unknown / Paced",
}

MODEL_CLASSES = ["N", "S", "V", "F"]

# Standard de Chazal et al. (2004) inter-patient record split
# Zero patient/record overlap between training (DS1) and testing (DS2)
DS1_TRAIN_RECORDS = [
    "101", "106", "108", "109", "112", "114", "115", "116",
    "118", "119", "122", "124", "201", "203", "205", "207",
    "208", "209", "215", "220", "223", "230",
]

DS2_TEST_RECORDS = [
    "100", "103", "105", "111", "113", "117", "121", "123",
    "200", "202", "210", "212", "213", "214", "219", "221",
    "222", "228", "231", "232", "233", "234",
]

PACED_EXCLUDED_RECORDS = ["102", "104", "107", "217"]

PROJECT_ROOT = Path(__file__).resolve().parent
DATASET_DIR = PROJECT_ROOT / "dataset"


def load_mitdb_record(
    record_id: str,
    data_dir: Path = DATASET_DIR,
    preferred_lead: str = "MLII",
) -> tuple[np.ndarray, int, str, dict]:
    """
    Load a single MIT-BIH record signal, selecting MLII when available.

    Returns:
        (ecg_signal, fs, lead_name, info_dict)
    """
    record_path = str(data_dir / record_id)
    rec = wfdb.rdrecord(record_path)
    leads = list(rec.sig_name)

    if preferred_lead in leads:
        ch_idx = leads.index(preferred_lead)
    else:
        ch_idx = 0

    ecg = rec.p_signal[:, ch_idx].astype(np.float64)
    # Replace any NaNs cleanly via linear interpolation
    if np.isnan(ecg).any():
        idx = np.arange(len(ecg))
        valid = ~np.isnan(ecg)
        ecg = np.interp(idx, idx[valid], ecg[valid])

    info = {
        "record_id": record_id,
        "fs": int(rec.fs),
        "leads": leads,
        "selected_lead": leads[ch_idx],
        "sig_len": int(rec.sig_len),
        "duration_sec": float(rec.sig_len / rec.fs),
        "units": rec.units[ch_idx] if rec.units else "mV",
        "comments": rec.comments,
    }
    return ecg, int(rec.fs), leads[ch_idx], info


def load_mitdb_annotations(record_id: str, data_dir: Path = DATASET_DIR):
    """Load beat annotations for a MIT-BIH record."""
    return wfdb.rdann(str(data_dir / record_id), "atr")


def bandpass_filter(
    ecg: np.ndarray,
    fs: int = FS_DEFAULT,
    lowcut: float = 0.5,
    highcut: float = 40.0,
    order: int = 4,
) -> np.ndarray:
    """Zero-phase Butterworth bandpass filter to remove baseline wander & EMG noise."""
    nyq = 0.5 * fs
    low = max(lowcut / nyq, 1e-4)
    high = min(highcut / nyq, 0.99)
    b, a = signal.butter(order, [low, high], btype="band")
    return signal.filtfilt(b, a, ecg)


def notch_filter(
    ecg: np.ndarray,
    fs: int = FS_DEFAULT,
    freq: float = 60.0,
    quality_factor: float = 30.0,
) -> np.ndarray:
    """Zero-phase IIR notch filter to attenuate powerline interference (50 or 60 Hz)."""
    if freq <= 0 or freq >= 0.5 * fs:
        return ecg.copy()
    b, a = signal.iirnotch(freq, quality_factor, fs)
    return signal.filtfilt(b, a, ecg)


def smooth_signal(
    ecg: np.ndarray,
    window_length: int = 11,
    polyorder: int = 3,
) -> np.ndarray:
    """Savitzky-Golay filter to smooth residual ripple while preserving QRS sharpness."""
    n = len(ecg)
    if n < 5:
        return ecg.copy()
    if window_length % 2 == 0:
        window_length += 1
    window_length = min(window_length, n if n % 2 == 1 else n - 1)
    if window_length <= polyorder:
        return ecg.copy()
    return signal.savgol_filter(ecg, window_length=window_length, polyorder=polyorder)


def normalize_signal(ecg: np.ndarray, method: str = "zscore") -> np.ndarray:
    """Normalize ECG signal using z-score or min-max scaling."""
    if method == "zscore":
        std = float(np.std(ecg))
        if std < 1e-8:
            return np.zeros_like(ecg, dtype=np.float64)
        return (ecg - np.mean(ecg)) / std
    elif method == "minmax":
        lo, hi = float(np.min(ecg)), float(np.max(ecg))
        if hi - lo < 1e-8:
            return np.zeros_like(ecg, dtype=np.float64)
        return (ecg - lo) / (hi - lo)
    else:
        raise ValueError(f"Unknown normalization method: {method}")


def preprocess_ecg(
    ecg: np.ndarray,
    fs: int = FS_DEFAULT,
    lowcut: float = 0.5,
    highcut: float = 40.0,
    notch_freq: float | None = 60.0,
    smooth: bool = True,
    normalize: bool = True,
    norm_method: str = "zscore",
) -> np.ndarray:
    """
    Full ECG preprocessing pipeline:
      1. Bandpass filter (0.5 - 40 Hz)
      2. Optional powerline notch filter (60 Hz for MIT-BIH / 50 Hz for India & Europe)
      3. Optional Savitzky-Golay smoothing
      4. Optional z-score normalization
    """
    arr = np.asarray(ecg, dtype=np.float64)
    if len(arr) < 18:
        return arr.copy()

    filtered = bandpass_filter(arr, fs=fs, lowcut=lowcut, highcut=highcut, order=4)
    if notch_freq is not None and notch_freq > 0:
        filtered = notch_filter(filtered, fs=fs, freq=notch_freq, quality_factor=30.0)
    if smooth:
        filtered = smooth_signal(filtered, window_length=11, polyorder=3)
    if normalize:
        filtered = normalize_signal(filtered, method=norm_method)
    return filtered


def preprocess_ecg_steps(
    ecg: np.ndarray,
    fs: int = FS_DEFAULT,
    notch_freq: float = 60.0,
) -> dict[str, np.ndarray]:
    """Return intermediate signals for every preprocessing stage (for EDA/plots)."""
    raw = np.asarray(ecg, dtype=np.float64)
    bp = bandpass_filter(raw, fs=fs, lowcut=0.5, highcut=40.0, order=4)
    nt = notch_filter(bp, fs=fs, freq=notch_freq, quality_factor=30.0)
    sm = smooth_signal(nt, window_length=11, polyorder=3)
    nm = normalize_signal(sm, method="zscore")
    return {
        "raw": raw,
        "bandpass": bp,
        "notched": nt,
        "smoothed": sm,
        "normalized": nm,
    }


def detect_r_peaks(
    ecg: np.ndarray,
    fs: int = FS_DEFAULT,
    already_filtered: bool = False,
) -> np.ndarray:
    """
    Pan-Tompkins-inspired R-peak detector.

    Steps:
      1. Bandpass filter (5 - 15 Hz) to isolate QRS energy.
      2. First-order derivative to emphasize steep QRS slopes.
      3. Squaring to make all values positive and amplify large peaks.
      4. Moving-window integration (~150 ms window).
      5. Adaptive thresholding via scipy.signal.find_peaks with 200 ms refractory period.
      6. Refine each candidate peak to the maximum absolute deflection in the ECG.
    """
    sig = np.asarray(ecg, dtype=np.float64)
    if len(sig) < max(int(0.5 * fs), 30):
        return np.array([], dtype=int)

    # Step 1: QRS-specific bandpass (5-15 Hz)
    qrs_sig = bandpass_filter(sig, fs=fs, lowcut=5.0, highcut=15.0, order=2)

    # Step 2: Derivative (slope emphasis)
    diff_sig = np.diff(qrs_sig, prepend=qrs_sig[0])

    # Step 3: Squaring
    sq_sig = diff_sig ** 2

    # Step 4: Moving-window integration (150 ms)
    win_size = max(int(0.150 * fs), 1)
    kernel = np.ones(win_size) / win_size
    mwi = np.convolve(sq_sig, kernel, mode="same")

    # Step 5: Adaptive peak detection
    min_distance = max(int(0.200 * fs), 1)  # 200 ms refractory period (max 300 BPM)
    height_thr = max(0.35 * np.mean(mwi), 0.12 * np.percentile(mwi, 98), 1e-6)
    prom_thr = max(0.25 * np.mean(mwi), 1e-6)

    candidates, _ = signal.find_peaks(
        mwi,
        distance=min_distance,
        height=height_thr,
        prominence=prom_thr,
    )

    if len(candidates) == 0:
        return np.array([], dtype=int)

    # Step 6: Refine candidate index to actual R-peak in the input/filtered ECG
    ref_sig = sig if already_filtered else bandpass_filter(sig, fs=fs, lowcut=0.5, highcut=40.0, order=3)
    search_rad = max(int(0.080 * fs), 1)  # +/- 80 ms refinement window
    refined = []
    for c in candidates:
        lo = max(0, c - search_rad)
        hi = min(len(ref_sig), c + search_rad + 1)
        segment = ref_sig[lo:hi]
        # Prefer positive R-peak when prominent; handle inverted QRS beats gracefully
        local_idx = int(np.argmax(segment))
        if abs(np.min(segment)) > 1.5 * abs(np.max(segment)):
            local_idx = int(np.argmin(segment))
        peak = lo + local_idx
        if not refined or (peak - refined[-1]) >= min_distance:
            refined.append(peak)
        else:
            # Keep the stronger deflection if two candidates merged close together
            if abs(ref_sig[peak]) > abs(ref_sig[refined[-1]]):
                refined[-1] = peak

    return np.array(refined, dtype=int)


def segment_heartbeats(
    ecg: np.ndarray,
    r_peaks: np.ndarray,
    before: int = SAMPLES_BEFORE_R,
    after: int = SAMPLES_AFTER_R,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Slice fixed-length heartbeat windows centered around each R-peak.

    Returns:
        beats: shape (num_valid_beats, before + after)
        valid_peaks: indices of R-peaks whose full window lies inside the signal
    """
    beats = []
    valid_peaks = []
    sig_len = len(ecg)

    for p in r_peaks:
        start = int(p) - before
        end = int(p) + after
        if start >= 0 and end <= sig_len:
            beats.append(ecg[start:end])
            valid_peaks.append(int(p))

    if not beats:
        return np.empty((0, before + after), dtype=np.float64), np.array([], dtype=int)

    return np.vstack(beats), np.array(valid_peaks, dtype=int)


def resample_ecg(ecg: np.ndarray, orig_fs: int, target_fs: int = FS_DEFAULT) -> np.ndarray:
    """Resample an ECG signal from orig_fs to target_fs."""
    if orig_fs == target_fs or len(ecg) < 2:
        return np.asarray(ecg, dtype=np.float64)
    new_len = max(int(round(len(ecg) * target_fs / orig_fs)), 2)
    return signal.resample(np.asarray(ecg, dtype=np.float64), new_len)


def compute_signal_stats(ecg: np.ndarray) -> dict[str, float]:
    """Compute basic descriptive statistics of an ECG signal."""
    arr = np.asarray(ecg, dtype=np.float64)
    return {
        "num_samples": int(len(arr)),
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr)),
        "variance": float(np.var(arr)),
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
        "peak_to_peak": float(np.ptp(arr)),
        "rms": float(np.sqrt(np.mean(arr ** 2))),
    }
