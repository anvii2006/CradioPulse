"""
feature_extraction.py
Module 3: Meaningful ECG Heartbeat Feature Extraction

Extracts interpretable clinical, morphological, rhythm (RR interval),
statistical, and spectral/energy features from segmented heartbeat windows.
Designed for fast batch extraction (training/evaluation) and low-latency
single-beat extraction (real-time streaming).
"""

import numpy as np
from scipy.stats import skew, kurtosis

from preprocessing import FS_DEFAULT, SAMPLES_BEFORE_R, BEAT_WINDOW_LEN

# Fixed ordered list of extracted feature names
FEATURE_NAMES = [
    # 1. RR-interval & rhythm features (7)
    "rr_prev_sec",
    "rr_next_sec",
    "rr_local_mean_sec",
    "rr_ratio_prev",
    "rr_ratio_next",
    "rr_diff_sec",
    "heart_rate_bpm",
    # 2. Fiducial amplitude & QRS characteristics (8)
    "r_amp",
    "p_amp",
    "q_amp",
    "s_amp",
    "t_amp",
    "qrs_amplitude",
    "p_to_r_ratio",
    "t_to_r_ratio",
    # 3. Morphological timing & slopes (5)
    "qrs_width_ms",
    "p_offset_ms",
    "t_offset_ms",
    "qr_slope",
    "rs_slope",
    # 4. Statistical features (8)
    "beat_mean",
    "beat_std",
    "beat_var",
    "beat_min",
    "beat_max",
    "beat_ptp",
    "beat_skew",
    "beat_kurtosis",
    # 5. Energy & complexity features (4)
    "beat_energy",
    "beat_rms",
    "beat_abs_mean",
    "zero_crossings",
    # 6. Five physiological sub-window means (5)
    "seg_p_mean",
    "seg_q_mean",
    "seg_r_mean",
    "seg_st_mean",
    "seg_t_mean",
]


def _safe_skew(x: np.ndarray) -> float:
    if np.std(x) < 1e-8:
        return 0.0
    val = float(skew(x))
    return val if np.isfinite(val) else 0.0


def _safe_kurtosis(x: np.ndarray) -> float:
    if np.std(x) < 1e-8:
        return 0.0
    val = float(kurtosis(x))
    return val if np.isfinite(val) else 0.0


def _estimate_qrs_width_ms(beat: np.ndarray, r_idx: int, fs: int) -> float:
    """Estimate QRS complex width using half-height crossing around the R-peak."""
    r_val = beat[r_idx]
    baseline = float(np.median(beat[: max(r_idx - 25, 1)]))
    half_level = baseline + 0.35 * (r_val - baseline)

    # Walk left from R-peak
    left = r_idx
    search_left = max(0, r_idx - int(0.10 * fs))
    if r_val >= baseline:
        while left > search_left and beat[left] > half_level:
            left -= 1
    else:
        while left > search_left and beat[left] < half_level:
            left -= 1

    # Walk right from R-peak
    right = r_idx
    search_right = min(len(beat) - 1, r_idx + int(0.10 * fs))
    if r_val >= baseline:
        while right < search_right and beat[right] > half_level:
            right += 1
    else:
        while right < search_right and beat[right] < half_level:
            right += 1

    return float((right - left) * 1000.0 / fs)


def extract_single_beat_features(
    beat: np.ndarray,
    rr_prev: float,
    rr_next: float,
    rr_local_mean: float,
    fs: int = FS_DEFAULT,
    r_idx: int = SAMPLES_BEFORE_R,
) -> np.ndarray:
    """Extract the 37-element feature vector for a single heartbeat window."""
    w = np.asarray(beat, dtype=np.float64)
    n = len(w)
    r_idx = min(max(r_idx, 1), n - 2)

    # Ensure sensible RR bounds (avoid divide-by-zero / extreme outliers)
    rr_prev = float(np.clip(rr_prev, 0.20, 3.0))
    rr_next = float(np.clip(rr_next, 0.20, 3.0))
    rr_local_mean = float(np.clip(rr_local_mean, 0.20, 3.0))

    rr_ratio_prev = rr_prev / rr_local_mean
    rr_ratio_next = rr_next / rr_local_mean
    rr_diff = rr_next - rr_prev
    hr_bpm = 60.0 / rr_prev

    # Fiducial search regions relative to R-peak
    p_start = max(0, r_idx - int(0.22 * fs))
    p_end = max(p_start + 1, r_idx - int(0.06 * fs))
    q_start = max(0, r_idx - int(0.06 * fs))
    q_end = max(q_start + 1, r_idx)
    s_start = r_idx
    s_end = min(n, r_idx + int(0.06 * fs) + 1)
    t_start = min(n - 1, r_idx + int(0.08 * fs))
    t_end = min(n, r_idx + int(0.40 * fs))
    if t_end <= t_start:
        t_end = t_start + 1

    r_amp = float(w[r_idx])
    p_seg = w[p_start:p_end]
    q_seg = w[q_start:q_end]
    s_seg = w[s_start:s_end]
    t_seg = w[t_start:t_end]

    p_local = int(np.argmax(p_seg))
    q_local = int(np.argmin(q_seg))
    s_local = int(np.argmin(s_seg))
    t_local = int(np.argmax(t_seg))

    p_amp = float(p_seg[p_local])
    q_amp = float(q_seg[q_local])
    s_amp = float(s_seg[s_local])
    t_amp = float(t_seg[t_local])

    qrs_amp = r_amp - min(q_amp, s_amp)
    denom_r = abs(r_amp) if abs(r_amp) > 1e-4 else 1e-4
    p_to_r = p_amp / denom_r
    t_to_r = t_amp / denom_r

    # Morphological widths & slopes
    qrs_width_ms = _estimate_qrs_width_ms(w, r_idx, fs)
    p_idx = p_start + p_local
    t_idx = t_start + t_local
    p_offset_ms = float((r_idx - p_idx) * 1000.0 / fs)
    t_offset_ms = float((t_idx - r_idx) * 1000.0 / fs)

    slope_step = max(int(0.025 * fs), 1)
    qr_slope = float((w[r_idx] - w[max(0, r_idx - slope_step)]) / (slope_step / fs))
    rs_slope = float((w[min(n - 1, r_idx + slope_step)] - w[r_idx]) / (slope_step / fs))

    # Statistical descriptors
    b_mean = float(np.mean(w))
    b_std = float(np.std(w))
    b_var = float(np.var(w))
    b_min = float(np.min(w))
    b_max = float(np.max(w))
    b_ptp = b_max - b_min
    b_skew = _safe_skew(w)
    b_kurt = _safe_kurtosis(w)

    # Energy & zero crossings
    b_energy = float(np.mean(w ** 2))
    b_rms = float(np.sqrt(b_energy))
    b_abs_mean = float(np.mean(np.abs(w)))
    centered = w - b_mean
    zc = float(np.sum(np.diff(np.signbit(centered))))

    # 5 physiological sub-window means (captures P, Q, R, ST, T shape)
    edges = np.linspace(0, n, 6, dtype=int)
    seg_means = [float(np.mean(w[edges[i]:edges[i + 1]])) for i in range(5)]

    return np.array([
        rr_prev, rr_next, rr_local_mean, rr_ratio_prev, rr_ratio_next, rr_diff, hr_bpm,
        r_amp, p_amp, q_amp, s_amp, t_amp, qrs_amp, p_to_r, t_to_r,
        qrs_width_ms, p_offset_ms, t_offset_ms, qr_slope, rs_slope,
        b_mean, b_std, b_var, b_min, b_max, b_ptp, b_skew, b_kurt,
        b_energy, b_rms, b_abs_mean, zc,
        *seg_means,
    ], dtype=np.float64)


def compute_rr_features(r_peaks: np.ndarray, fs: int = FS_DEFAULT, local_window: int = 10):
    """
    Compute previous RR, next RR, and causal/local mean RR for every R-peak.
    """
    n = len(r_peaks)
    if n == 0:
        return np.array([]), np.array([]), np.array([])
    if n == 1:
        default_rr = np.array([0.8])
        return default_rr, default_rr, default_rr

    diffs = np.diff(r_peaks).astype(np.float64) / fs
    diffs = np.clip(diffs, 0.20, 3.0)

    rr_prev = np.empty(n, dtype=np.float64)
    rr_next = np.empty(n, dtype=np.float64)

    rr_prev[0] = diffs[0]
    rr_prev[1:] = diffs
    rr_next[:-1] = diffs
    rr_next[-1] = diffs[-1]

    rr_local_mean = np.empty(n, dtype=np.float64)
    half = local_window // 2
    for i in range(n):
        lo = max(0, i - half)
        hi = min(n, i + half + 1)
        rr_local_mean[i] = float(np.median(rr_prev[lo:hi]))

    return rr_prev, rr_next, rr_local_mean


def extract_features_batch(
    beats: np.ndarray,
    r_peaks: np.ndarray,
    fs: int = FS_DEFAULT,
    r_idx: int = SAMPLES_BEFORE_R,
) -> np.ndarray:
    """
    Extract feature matrix (num_beats, num_features) for a record's segmented beats.
    """
    num_beats = len(beats)
    if num_beats == 0:
        return np.empty((0, len(FEATURE_NAMES)), dtype=np.float64)

    rr_prev, rr_next, rr_local = compute_rr_features(r_peaks, fs=fs)
    features = np.empty((num_beats, len(FEATURE_NAMES)), dtype=np.float64)

    for i in range(num_beats):
        features[i] = extract_single_beat_features(
            beat=beats[i],
            rr_prev=rr_prev[i],
            rr_next=rr_next[i],
            rr_local_mean=rr_local[i],
            fs=fs,
            r_idx=r_idx,
        )

    # Replace any unexpected NaN/Inf safely
    return np.nan_to_num(features, nan=0.0, posinf=0.0, neginf=0.0)


def extract_features_dict(
    beat: np.ndarray,
    rr_prev: float,
    rr_next: float,
    rr_local_mean: float,
    fs: int = FS_DEFAULT,
    r_idx: int = SAMPLES_BEFORE_R,
) -> dict[str, float]:
    """Convenience helper returning feature_name -> value mapping."""
    vec = extract_single_beat_features(beat, rr_prev, rr_next, rr_local_mean, fs=fs, r_idx=r_idx)
    return dict(zip(FEATURE_NAMES, vec.tolist()))
