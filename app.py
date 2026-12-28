"""
app.py
Module 5 & 6: Real-Time ECG Arrhythmia Detection and Heart Monitoring System
Streamlit Medical Monitoring Dashboard

Run with:
    streamlit run app.py
"""

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
import streamlit as st

from preprocessing import (
    AAMI_FULL_NAMES,
    DS2_TEST_RECORDS,
    SAMPLES_BEFORE_R,
    compute_signal_stats,
)
from realtime_simulator import (
    load_inference_bundle,
    load_cached_mitdb_record,
    analyze_ecg_signal,
    prepare_realtime_stream,
)
from experiments import (
    run_single_experiment,
    run_noise_robustness_sweep,
    run_unexpected_paced_record_test,
)

# Paths
PROJECT_ROOT = Path(__file__).resolve().parent
DATASET_DIR = PROJECT_ROOT / "dataset"
MODELS_DIR = PROJECT_ROOT / "models"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"

# Color theme
COLORS = {
    "N": "#0EA5A4",
    "S": "#D97706",
    "V": "#DC2626",
    "F": "#7C3AED",
    "Q": "#64748B",
}

st.set_page_config(
    page_title="CardioPulse AI — ECG Arrhythmia Monitor",
    page_icon="🫀",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom medical dashboard CSS
st.markdown(
    """
    <style>
    .stApp {
        background-color: #F4F7FB;
    }
    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0B1F3A 0%, #102A43 100%);
    }
    section[data-testid="stSidebar"] * {
        color: #E2E8F0 !important;
    }
    section[data-testid="stSidebar"] div[data-baseweb="select"] * {
        color: #0F172A !important;
    }
    .metric-card {
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 14px;
        padding: 18px 20px;
        box-shadow: 0 2px 10px rgba(15, 23, 42, 0.04);
        margin-bottom: 12px;
    }
    .metric-label {
        font-size: 0.78rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        color: #64748B;
        margin-bottom: 4px;
    }
    .metric-value {
        font-size: 1.75rem;
        font-weight: 800;
        color: #0F172A;
        line-height: 1.15;
    }
    .metric-sub {
        font-size: 0.8rem;
        color: #0EA5A4;
        margin-top: 4px;
        font-weight: 600;
    }
    .hero-banner {
        background: linear-gradient(135deg, #0B1F3A 0%, #0F766E 100%);
        color: #FFFFFF;
        border-radius: 16px;
        padding: 26px 30px;
        margin-bottom: 18px;
        box-shadow: 0 6px 20px rgba(11, 31, 58, 0.14);
    }
    .hero-banner h1 {
        color: #FFFFFF !important;
        margin: 0 0 8px 0;
        font-size: 1.85rem;
    }
    .hero-banner p {
        color: #CCFBF1;
        margin: 0;
        font-size: 0.98rem;
    }
    .disclaimer-box {
        background: #FFFBEB;
        border-left: 5px solid #D97706;
        border-radius: 8px;
        padding: 12px 16px;
        color: #78350F;
        font-size: 0.88rem;
        margin: 10px 0 16px 0;
    }
    .alert-high {
        background: #FEF2F2;
        border-left: 5px solid #DC2626;
        border-radius: 10px;
        padding: 14px 18px;
        margin-bottom: 10px;
        color: #7F1D1D;
    }
    .alert-med {
        background: #FFFBEB;
        border-left: 5px solid #D97706;
        border-radius: 10px;
        padding: 14px 18px;
        margin-bottom: 10px;
        color: #78350F;
    }
    .status-pill {
        display: inline-block;
        padding: 4px 10px;
        border-radius: 999px;
        font-size: 0.76rem;
        font-weight: 700;
        margin-right: 6px;
    }
    .pill-ok {
        background: #DCFCE7;
        color: #166534;
    }
    .pill-warn {
        background: #FEE2E2;
        color: #991B1B;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def kpi_card(label: str, value: str, sub: str = "", value_color: str = "#0F172A"):
    st.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-label">{label}</div>
            <div class="metric-value" style="color:{value_color};">{value}</div>
            <div class="metric-sub">{sub}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


@st.cache_data(show_spinner=False)
def _load_json_cached(path_str: str) -> dict | None:
    p = Path(path_str)
    if p.exists():
        with open(p, encoding="utf-8") as f:
            return json.load(f)
    return None


def load_json_if_exists(path: Path) -> dict | None:
    return _load_json_cached(str(path))


@st.cache_data(show_spinner=False)
def get_sample_record_csv_bytes(record_id: str = "200", duration_sec: int = 12) -> bytes:
    """Build and cache downloadable sample CSV bytes from a real MIT-BIH record."""
    raw_s, fs_s, _, _ = load_cached_mitdb_record(record_id)
    n_samples = min(len(raw_s), int(fs_s * duration_sec))
    sample_df = pd.DataFrame({"time_sec": np.arange(n_samples) / fs_s, "ecg_mv": raw_s[:n_samples]})
    return sample_df.to_csv(index=False).encode("utf-8")


def init_session_state():
    defaults = {
        "session_samples_processed": 0,
        "session_normal_beats": 0,
        "session_abnormal_beats": 0,
        "session_alerts": [],
        "last_stream_result": None,
        "last_upload_result": None,
        "last_upload_key": None,
        "last_experiment_result": None,
        "last_experiment_config": None,
        "live_stress_suite": None,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


def register_analysis_in_session(result: dict):
    st.session_state["session_samples_processed"] += int(result["total_samples"])
    st.session_state["session_normal_beats"] += int(result["normal_beats"])
    st.session_state["session_abnormal_beats"] += int(result["abnormal_beats"])
    # Append latest alerts (keep most recent 100)
    new_alerts = result.get("alerts", [])
    if new_alerts:
        st.session_state["session_alerts"] = (new_alerts + st.session_state["session_alerts"])[:100]


def make_ecg_plotly_figure(
    signal_arr: np.ndarray,
    fs: int,
    predictions: list[dict] | None = None,
    title: str = "ECG Waveform",
    dark_monitor: bool = False,
    time_offset: float = 0.0,
) -> go.Figure:
    t = time_offset + np.arange(len(signal_arr)) / fs
    fig = go.Figure()

    bg = "#071626" if dark_monitor else "#FFFFFF"
    grid = "#15324D" if dark_monitor else "#E2E8F0"
    line_col = "#2DD4BF" if dark_monitor else "#0F766E"
    font_col = "#E2E8F0" if dark_monitor else "#0F172A"

    fig.add_trace(
        go.Scatter(
            x=t,
            y=signal_arr,
            mode="lines",
            name="Preprocessed ECG",
            line={"color": line_col, "width": 1.8},
        )
    )

    if predictions:
        for cls in ["N", "S", "V", "F"]:
            pts = [p for p in predictions if p["pred_class"] == cls]
            if pts:
                xs = [time_offset + p["sample_index"] / fs for p in pts]
                ys = [float(signal_arr[min(p["sample_index"], len(signal_arr) - 1)]) for p in pts]
                fig.add_trace(
                    go.Scatter(
                        x=xs,
                        y=ys,
                        mode="markers+text",
                        name=f"{cls} — {AAMI_FULL_NAMES[cls]}",
                        text=[cls] * len(pts),
                        textposition="top center",
                        textfont={"size": 10, "color": COLORS[cls]},
                        marker={
                            "color": COLORS[cls],
                            "size": 9 if cls != "N" else 7,
                            "symbol": "diamond" if cls != "N" else "circle",
                            "line": {"color": "#FFFFFF", "width": 1},
                        },
                    )
                )

    fig.update_layout(
        title={"text": title, "font": {"color": font_col, "size": 14}},
        xaxis_title="Time (seconds)",
        yaxis_title="Normalized Amplitude (z-score)",
        paper_bgcolor=bg,
        plot_bgcolor=bg,
        font={"color": font_col},
        height=390,
        margin={"l": 50, "r": 25, "t": 45, "b": 45},
        xaxis={"gridcolor": grid, "zerolinecolor": grid},
        yaxis={"gridcolor": grid, "zerolinecolor": grid},
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "xanchor": "right", "x": 1},
        uirevision=title,
    )
    return fig


def main():
    init_session_state()

    eda = load_json_if_exists(OUTPUTS_DIR / "eda_summary.json")
    eval_res = load_json_if_exists(OUTPUTS_DIR / "evaluation_results.json")
    meta = load_json_if_exists(MODELS_DIR / "metadata.json")
    models_ready = (MODELS_DIR / "random_forest_model.joblib").exists() and (MODELS_DIR / "svm_model.joblib").exists()
    dataset_ready = any(DATASET_DIR.glob("*.hea"))

    # Sidebar Navigation
    st.sidebar.markdown("## 🫀 CardioPulse AI")
    st.sidebar.caption("Real-Time ECG Arrhythmia Detection\n")
    st.sidebar.divider()

    page = st.sidebar.radio(
        "Navigation",
        [
            "🏠 Home Dashboard",
            "📡 Live ECG Monitoring",
            "📂 ECG Analysis",
            "🚨 Alert System",
            "📊 Model Performance",
            "🧪 AI Experiments",
        ],
    )

    st.sidebar.divider()
    selected_model = st.sidebar.selectbox(
        "Active ML Model",
        ["Random Forest", "SVM (RBF)"],
        index=0 if (eval_res and eval_res.get("best_model") == "Random Forest") else 0,
    )

    st.sidebar.markdown("**System Status**")
    st.sidebar.markdown(
        f"- Dataset: {'✅ Ready' if dataset_ready else '❌ Missing'}\n"
        f"- Models: {'✅ Loaded' if models_ready else '❌ Untrained'}\n"
        f"- Active Alerts: **{len(st.session_state['session_alerts'])}**"
    )
    st.sidebar.divider()
    st.sidebar.caption("Educational ML prototype only — NOT for clinical diagnosis.")

    # Route pages
    if page == "🏠 Home Dashboard":
        render_home_page(eda, eval_res, meta, dataset_ready, models_ready)
    elif page == "📡 Live ECG Monitoring":
        render_live_monitoring_page(selected_model, models_ready, dataset_ready)
    elif page == "📂 ECG Analysis":
        render_ecg_analysis_page(selected_model, models_ready)
    elif page == "🚨 Alert System":
        render_alert_system_page(selected_model, models_ready, dataset_ready)
    elif page == "📊 Model Performance":
        render_model_performance_page(eval_res, meta)
    elif page == "🧪 AI Experiments":
        render_experiments_page(selected_model, models_ready, dataset_ready)


def render_home_page(eda, eval_res, meta, dataset_ready, models_ready):
    st.markdown(
        """
        <div class="hero-banner">
            <h1>Real-Time ECG Arrhythmia Detection &amp; Heart Monitoring System</h1>
            <p>End-to-end signal processing, inter-patient machine learning classification, live ECG waveform streaming, and robustness exploration using the PhysioNet MIT-BIH Arrhythmia Database.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        """
        <div class="disclaimer-box">
            <strong>Educational Disclaimer:</strong> This application is a 3rd-year B.Tech CSE academic prototype designed to demonstrate biomedical signal processing and machine learning workflows. All classifications and alerts are algorithmic predictions — <strong>NOT medical diagnoses</strong>.
        </div>
        """,
        unsafe_allow_html=True,
    )

    # System Status Badges
    ds_pill = '<span class="status-pill pill-ok">● MIT-BIH Dataset Online</span>' if dataset_ready else '<span class="status-pill pill-warn">● Dataset Missing</span>'
    md_pill = '<span class="status-pill pill-ok">● RF & SVM Models Ready</span>' if models_ready else '<span class="status-pill pill-warn">● Models Not Trained</span>'
    ev_pill = '<span class="status-pill pill-ok">● Evaluation Complete</span>' if eval_res else '<span class="status-pill pill-warn">● Pending Evaluation</span>'
    st.markdown(f"{ds_pill} {md_pill} {ev_pill}", unsafe_allow_html=True)
    st.write("")

    # KPI Row — real dataset & live session metrics
    c1, c2, c3, c4 = st.columns(4)
    total_samples = (eda["total_samples_per_channel"] if eda else 0) + st.session_state["session_samples_processed"]
    dataset_normal = eda["normal_beats"] if eda else 0
    dataset_abnormal = eda["abnormal_beats"] if eda else 0
    best_name = eval_res["best_model"] if eval_res else "—"
    best_acc = f"{eval_res['models'][best_name]['test_metrics']['accuracy']*100:.2f}%" if eval_res else "—"

    with c1:
        kpi_card("MIT-BIH Samples Processed", f"{total_samples:,}", f"{eda['num_records'] if eda else 0} records @ 360 Hz")
    with c2:
        kpi_card("Normal Beats (Dataset)", f"{dataset_normal:,}", f"Live session: +{st.session_state['session_normal_beats']}", "#0EA5A4")
    with c3:
        kpi_card("Abnormal Beats (Dataset)", f"{dataset_abnormal:,}", f"Live session: +{st.session_state['session_abnormal_beats']}", "#DC2626")
    with c4:
        kpi_card("Unseen Test Accuracy", best_acc, f"Best model: {best_name} (DS2)", "#0B1F3A")

    st.subheader("Heartbeat Category Statistics (MIT-BIH Arrhythmia Database)")
    col_l, col_r = st.columns([1.2, 1])

    with col_l:
        if eda:
            counts = eda["aami_counts"]
            df_dist = pd.DataFrame({
                "Class": [f"{k} — {AAMI_FULL_NAMES[k]}" for k in ["N", "S", "V", "F", "Q"]],
                "Code": ["N", "S", "V", "F", "Q"],
                "Count": [counts[k] for k in ["N", "S", "V", "F", "Q"]],
            })
            fig = px.bar(
                df_dist,
                x="Code",
                y="Count",
                color="Code",
                color_discrete_map=COLORS,
                text="Count",
                log_y=True,
                title="AAMI EC57 Beat Distribution (Log Scale)",
            )
            fig.update_traces(texttemplate="%{text:,}", textposition="outside")
            fig.update_layout(height=360, showlegend=False, paper_bgcolor="white", plot_bgcolor="#F8FAFC")
            st.plotly_chart(fig, width="stretch")
        else:
            st.info("Run `python eda.py` to generate dataset statistics.")

    with col_r:
        if eda:
            st.markdown("#### Dataset Summary")
            st.dataframe(
                pd.DataFrame([
                    ("Source", "PhysioNet MIT-BIH (mitdb 1.0.0)"),
                    ("Total Recordings", f"{eda['num_records']} patients (30 min each)"),
                    ("Sampling Rate", f"{eda['sampling_frequency_hz']} Hz"),
                    ("Total Duration", f"{eda['total_duration_hours']} hours"),
                    ("Total Beat Annotations", f"{eda['total_aami_beats']:,}"),
                    ("Normal Proportion", f"{eda['normal_pct']}%"),
                    ("Abnormal Proportion", f"{eda['abnormal_pct']}%"),
                    ("Amplitude Range", f"{eda['aggregate_signal_stats']['global_min_mv']} to {eda['aggregate_signal_stats']['global_max_mv']} mV"),
                ], columns=["Property", "Value"]),
                hide_index=True,
                width="stretch",
            )


def render_live_monitoring_page(selected_model: str, models_ready: bool, dataset_ready: bool):
    st.title("📡 Live ECG Monitoring (Real-Time Stream Simulation)")
    st.caption("Streams actual PhysioNet MIT-BIH ECG signals in small chunks, detects R-peaks, classifies every beat, and measures real-time processing latency in milliseconds.")

    if not (models_ready and dataset_ready):
        st.error("Dataset or trained models missing. Run `download_dataset.py` and `train_model.py` first.")
        return

    c1, c2, c3, c4 = st.columns([1.4, 1, 1, 1])
    with c1:
        suggested = ["200", "213", "221", "233", "119", "100", "105", "117", "210", "231"]
        other = [r for r in DS2_TEST_RECORDS if r not in suggested]
        rec_id = st.selectbox(
            "Select MIT-BIH Record (DS2 = Unseen Patients)",
            suggested + other,
            format_func=lambda r: f"Record {r} (unseen DS2)" if r in DS2_TEST_RECORDS else f"Record {r}",
        )
    with c2:
        start_sec = st.number_input("Start Offset (sec)", min_value=0, max_value=1700, value=0, step=10)
    with c3:
        duration_sec = st.slider("Stream Duration (sec)", min_value=10, max_value=45, value=20, step=5)
    with c4:
        chunk_speed = st.slider("Refresh Delay (sec)", min_value=0.10, max_value=0.80, value=0.25, step=0.05)

    start_btn = st.button("▶ Start Live ECG Stream", type="primary")

    kpi_placeholder = st.empty()
    chart_placeholder = st.empty()
    status_placeholder = st.empty()
    table_placeholder = st.empty()

    if start_btn:
        with st.spinner(f"Loading Record {rec_id} and initializing {selected_model}..."):
            stream_data = prepare_realtime_stream(
                record_id=rec_id,
                start_sec=float(start_sec),
                duration_sec=float(duration_sec),
                model_name=selected_model,
            )
            register_analysis_in_session(stream_data)
            st.session_state["last_stream_result"] = stream_data

        proc = stream_data["processed_ecg"]
        fs = stream_data["fs"]
        preds = stream_data["predictions"]
        total_len = len(proc)
        window_samples = int(8 * fs)   # 8-second oscilloscope sweep window
        chunk_samples = int(1.0 * fs)  # 1-second chunk per tick
        last_revealed_count = -1
        chart_title = f"LIVE Monitor — MIT-BIH Record {rec_id} ({stream_data['lead']}) | Model: {selected_model}"

        for end_idx in range(chunk_samples, total_len + chunk_samples, chunk_samples):
            cur_end = min(end_idx, total_len)
            win_start = max(0, cur_end - window_samples)
            sig_slice = proc[win_start:cur_end]

            # Predictions revealed so far
            revealed = [p for p in preds if p["sample_index"] < cur_end]
            in_window = [
                {**p, "sample_index": p["sample_index"] - win_start}
                for p in revealed
                if win_start <= p["sample_index"] < cur_end
            ]

            n_norm = sum(1 for p in revealed if not p["is_abnormal"])
            n_abn = sum(1 for p in revealed if p["is_abnormal"])
            latest = revealed[-1] if revealed else None
            avg_lat = float(np.mean([p["latency_ms"] for p in revealed])) if revealed else 0.0
            hr_now = latest["heart_rate_bpm"] if latest else 0.0

            with kpi_placeholder.container():
                k1, k2, k3, k4, k5 = st.columns(5)
                with k1:
                    kpi_card("Heart Rate", f"{hr_now:.0f} BPM", f"Samples: {cur_end:,}/{total_len:,}")
                with k2:
                    kpi_card("Normal Beats", str(n_norm), "Class N", "#0EA5A4")
                with k3:
                    kpi_card("Abnormal Beats", str(n_abn), "Classes S / V / F", "#DC2626" if n_abn > 0 else "#0EA5A4")
                with k4:
                    kpi_card("Latest Beat", latest["pred_class"] if latest else "—", latest["pred_name"] if latest else "Waiting...", COLORS.get(latest["pred_class"], "#0F172A") if latest else "#64748B")
                with k5:
                    kpi_card("Avg Latency", f"{avg_lat:.2f} ms", "Per-beat inference", "#0B1F3A")

            fig = make_ecg_plotly_figure(
                sig_slice,
                fs=fs,
                predictions=in_window,
                title=chart_title,
                dark_monitor=True,
                time_offset=start_sec + win_start / fs,
            )
            chart_placeholder.plotly_chart(fig, width="stretch")

            # Only redraw status banner & table when a new beat arrives (cuts WebSocket/CPU traffic)
            if len(revealed) != last_revealed_count:
                last_revealed_count = len(revealed)
                if latest and latest["is_abnormal"]:
                    status_placeholder.error(
                        f"⚠️ **ALERT:** Abnormal heartbeat detected at {start_sec + latest['time_sec']:.2f}s — "
                        f"**{latest['pred_name']} ({latest['pred_class']})** | Confidence: {latest['confidence']*100:.1f}% | "
                        f"(Algorithmic prediction, NOT a medical diagnosis)"
                    )
                else:
                    status_placeholder.success(
                        f"✓ Monitoring active — Latest beat normal | Chunk up to {start_sec + cur_end/fs:.1f}s"
                    )

                if revealed:
                    recent_df = pd.DataFrame([
                        {
                            "Beat #": p["beat_index"],
                            "Time (s)": round(start_sec + p["time_sec"], 2),
                            "Class": p["pred_class"],
                            "Category": p["pred_name"],
                            "Confidence": f"{p['confidence']*100:.1f}%",
                            "HR (BPM)": p["heart_rate_bpm"],
                            "Latency (ms)": p["latency_ms"],
                        }
                        for p in revealed[-8:][::-1]
                    ])
                    table_placeholder.dataframe(recent_df, hide_index=True, width="stretch")

            if cur_end >= total_len:
                break
            time.sleep(chunk_speed)

        st.toast(f"Stream complete: {stream_data['total_beats']} beats classified ({stream_data['abnormal_beats']} abnormal).", icon="🫀")

    elif st.session_state["last_stream_result"] is not None:
        sd = st.session_state["last_stream_result"]
        fig = make_ecg_plotly_figure(
            sd["processed_ecg"],
            fs=sd["fs"],
            predictions=sd["predictions"],
            title=f"Last Completed Stream — {sd['record_label']}",
            dark_monitor=True,
            time_offset=sd["start_sec"],
        )
        chart_placeholder.plotly_chart(fig, width="stretch")


def render_ecg_analysis_page(selected_model: str, models_ready: bool):
    st.title("📂 ECG Analysis & File Upload")
    st.caption("Upload a CSV or TXT ECG file to run the full preprocessing, R-peak detection, ML classification, and statistical reporting pipeline.")

    if not models_ready:
        st.error("Trained models missing. Run `train_model.py` first.")
        return

    c1, c2, c3 = st.columns([2, 1, 1])
    with c1:
        uploaded = st.file_uploader("Upload ECG CSV / TXT (1 numeric column, or 'ecg'/'signal'/'mlii' column)", type=["csv", "txt"])
    with c2:
        fs_in = st.number_input("Sampling Rate (Hz)", min_value=100, max_value=1000, value=360, step=10)
    with c3:
        notch = st.selectbox("Notch Filter (Powerline)", [60.0, 50.0, 0.0], format_func=lambda x: f"{int(x)} Hz" if x > 0 else "Disabled")

    # Provide a ready-to-download sample CSV from real MIT-BIH Record 200 (cached)
    with st.expander("Need a test file? Generate & download a real MIT-BIH sample CSV"):
        if (DATASET_DIR / "200.hea").exists():
            st.download_button(
                "⬇ Download Sample MIT-BIH Record 200 (12 sec, CSV)",
                data=get_sample_record_csv_bytes("200", 12),
                file_name="mitbih_record_200_sample.csv",
                mime="text/csv",
            )

    if uploaded is not None:
        try:
            chosen_col = None
            if uploaded.name.endswith(".csv"):
                df = pd.read_csv(uploaded)
                # Prefer column named ecg/signal/mlii/voltage, else last numeric column
                num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
                if not num_cols:
                    st.error("No numeric columns found in uploaded CSV.")
                    return
                chosen_col = num_cols[-1]
                for c in num_cols:
                    if any(k in c.lower() for k in ("ecg", "signal", "mlii", "volt", "mv")):
                        chosen_col = c
                        break
                chosen_col = st.selectbox("Select ECG signal column", num_cols, index=num_cols.index(chosen_col))
                raw_ecg = df[chosen_col].dropna().to_numpy(dtype=np.float64)
            else:
                text_data = uploaded.read().decode("utf-8").strip().splitlines()
                vals = []
                for line in text_data:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        vals.append(float(line.split(",")[-1].split()[-1]))
                    except ValueError:
                        continue
                raw_ecg = np.array(vals, dtype=np.float64)

            if len(raw_ecg) < int(fs_in * 1.5):
                st.warning("Signal is too short (need at least ~1.5 seconds of ECG data).")
                return

            upload_key = (uploaded.name, uploaded.size, int(fs_in), float(notch), selected_model, chosen_col)
            if st.session_state["last_upload_key"] == upload_key and st.session_state["last_upload_result"] is not None:
                res = st.session_state["last_upload_result"]
            else:
                model, scaler = load_inference_bundle(selected_model)
                res = analyze_ecg_signal(
                    raw_ecg,
                    fs=int(fs_in),
                    model=model,
                    scaler=scaler,
                    notch_freq=notch if notch > 0 else 0.0,
                    record_label=uploaded.name,
                )
                register_analysis_in_session(res)
                st.session_state["last_upload_key"] = upload_key
                st.session_state["last_upload_result"] = res

            k1, k2, k3, k4 = st.columns(4)
            with k1:
                kpi_card("Samples Analyzed", f"{res['total_samples']:,}", f"{res['total_samples']/fs_in:.2f} s @ {fs_in} Hz")
            with k2:
                kpi_card("Beats Detected", str(res["total_beats"]), f"Avg HR: {res['avg_hr_bpm']:.0f} BPM")
            with k3:
                kpi_card("Normal Beats", str(res["normal_beats"]), "Class N", "#0EA5A4")
            with k4:
                kpi_card("Abnormal Beats", str(res["abnormal_beats"]), f"Processing: {res['total_latency_ms']:.1f} ms", "#DC2626" if res["abnormal_beats"] > 0 else "#0EA5A4")

            # Raw vs Preprocessed tabs
            t1, t2 = st.tabs(["Preprocessed + Classified Beats", "Raw ECG Signal"])
            with t1:
                st.plotly_chart(
                    make_ecg_plotly_figure(res["processed_ecg"], int(fs_in), res["predictions"], f"Analyzed ECG — {uploaded.name}"),
                    width="stretch",
                )
            with t2:
                st.plotly_chart(
                    make_ecg_plotly_figure(raw_ecg, int(fs_in), None, f"Raw Uploaded ECG — {uploaded.name}"),
                    width="stretch",
                )

            c_left, c_right = st.columns([1.4, 1])
            with c_left:
                st.subheader("Heartbeat Classifications")
                if res["predictions"]:
                    pred_df = pd.DataFrame([
                        {
                            "Beat": p["beat_index"],
                            "Time (s)": p["time_sec"],
                            "Class": p["pred_class"],
                            "Category": p["pred_name"],
                            "Confidence": f"{p['confidence']*100:.1f}%",
                            "HR (BPM)": p["heart_rate_bpm"],
                            "RR Prev (s)": p["rr_prev_sec"],
                        }
                        for p in res["predictions"]
                    ])
                    st.dataframe(pred_df, hide_index=True, width="stretch")
                    st.download_button(
                        "⬇ Export Predictions CSV",
                        data=pred_df.to_csv(index=False).encode("utf-8"),
                        file_name=f"predictions_{uploaded.name}.csv",
                        mime="text/csv",
                    )
                else:
                    st.warning("No valid heartbeats detected in this signal.")

            with c_right:
                st.subheader("Signal Statistics (Raw)")
                stats = compute_signal_stats(raw_ecg)
                st.dataframe(
                    pd.DataFrame([
                        ("Samples", f"{stats['num_samples']:,}"),
                        ("Mean", f"{stats['mean']:.5f}"),
                        ("Variance", f"{stats['variance']:.5f}"),
                        ("Std Deviation", f"{stats['std']:.5f}"),
                        ("Minimum", f"{stats['min']:.5f}"),
                        ("Maximum", f"{stats['max']:.5f}"),
                        ("Peak-to-Peak", f"{stats['peak_to_peak']:.5f}"),
                        ("RMS", f"{stats['rms']:.5f}"),
                    ], columns=["Metric", "Value"]),
                    hide_index=True,
                    width="stretch",
                )
        except Exception as exc:
            st.error(f"Failed to parse uploaded file: {exc}")


def render_alert_system_page(selected_model: str, models_ready: bool, dataset_ready: bool):
    st.title("🚨 Arrhythmia Alert System")
    st.markdown(
        """
        <div class="disclaimer-box">
            <strong>Important Notice:</strong> All alerts shown below are <strong>algorithmic machine learning predictions</strong> generated for academic demonstration — they are <strong>NOT medical diagnoses</strong> and must never be used to make healthcare decisions.
        </div>
        """,
        unsafe_allow_html=True,
    )

    col_a, col_b = st.columns([2, 1])
    with col_a:
        if st.button("🔍 Scan Unseen Arrhythmia Record (MIT-BIH 200, 30 sec)", type="primary", disabled=not (models_ready and dataset_ready)):
            res = prepare_realtime_stream("200", start_sec=0.0, duration_sec=30.0, model_name=selected_model)
            register_analysis_in_session(res)
            st.success(f"Scanned 30s of Record 200 — detected {len(res['alerts'])} abnormal beat alerts.")
    with col_b:
        if st.button("🗑 Clear Alert History"):
            st.session_state["session_alerts"] = []
            st.rerun()

    alerts = st.session_state["session_alerts"]
    if not alerts:
        st.info("No alerts recorded yet. Run the **Live ECG Monitoring** stream, upload a file in **ECG Analysis**, or click the scan button above to generate real detections.")
        return

    high_cnt = sum(1 for a in alerts if a["severity"] == "HIGH")
    med_cnt = len(alerts) - high_cnt
    k1, k2, k3 = st.columns(3)
    with k1:
        kpi_card("Total Active Alerts", str(len(alerts)), "Recent session detections", "#DC2626")
    with k2:
        kpi_card("High Priority (V)", str(high_cnt), "Ventricular ectopic beats", "#DC2626")
    with k3:
        kpi_card("Medium Priority (S / F)", str(med_cnt), "Supraventricular / Fusion", "#D97706")

    st.subheader("Detected Abnormal Events")
    for idx, alert in enumerate(alerts[:12]):
        css = "alert-high" if alert["severity"] == "HIGH" else "alert-med"
        st.markdown(
            f"""
            <div class="{css}">
                <strong>[{alert['severity']}] {alert['category_name']} (Class {alert['category']})</strong> — {alert['source']} | Beat #{alert['beat_index']} at {alert['time_sec']}s<br/>
                Model Confidence: <strong>{alert['confidence']*100:.1f}%</strong> | Instantaneous HR: <strong>{alert['heart_rate_bpm']} BPM</strong><br/>
                <small>{alert['disclaimer']}</small>
            </div>
            """,
            unsafe_allow_html=True,
        )
        with st.expander(f"Inspect waveform segment for Alert #{idx + 1} (Class {alert['category']}, {alert['time_sec']}s)"):
            seg = np.array(alert["segment"])
            t_ms = (np.arange(len(seg)) - SAMPLES_BEFORE_R) * 1000.0 / 360.0
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=t_ms, y=seg, mode="lines", line={"color": COLORS.get(alert["category"], "#DC2626"), "width": 2.2}, name="Beat Segment"))
            fig.add_vline(x=0, line_dash="dot", line_color="#334155", annotation_text="R-peak")
            fig.update_layout(height=250, xaxis_title="Time relative to R-peak (ms)", yaxis_title="z-score", margin={"l": 40, "r": 20, "t": 20, "b": 40})
            st.plotly_chart(fig, width="stretch")


def render_model_performance_page(eval_res, meta):
    st.title("📊 Model Performance & Evaluation ")
    st.caption("Strict inter-patient evaluation on 22 completely unseen MIT-BIH records (DS2). Zero fabricated metrics — loaded live from `outputs/evaluation_results.json`.")

    if not eval_res or not meta:
        st.error("Evaluation outputs missing. Run `python train_model.py && python evaluation.py` first.")
        return

    st.info(f"**Split Protocol:** {meta['split_protocol']} | **Training (DS1):** {meta['train_samples']:,} beats | **Unseen Test (DS2):** {meta['test_samples']:,} beats | **Features:** {meta['num_features']}")

    # Comparison summary table
    rows = []
    for name, info in eval_res["models"].items():
        tm = info["test_metrics"]
        bm = tm["binary"]
        rows.append({
            "Model": name,
            "Train Acc": f"{info['train_accuracy']*100:.2f}%",
            "CV Val Acc (DS1)": f"{info['cv_val_accuracy']*100:.2f}%",
            "Unseen Test Acc": f"{tm['accuracy']*100:.2f}%",
            "Precision (W)": f"{tm['precision_weighted']*100:.2f}%",
            "Recall (W)": f"{tm['recall_weighted']*100:.2f}%",
            "F1 (W)": f"{tm['f1_weighted']*100:.2f}%",
            "F1 (Macro)": f"{tm['f1_macro']*100:.2f}%",
            "Abnormal F1 (Bin)": f"{bm['f1_abnormal']*100:.2f}%",
        })
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")

    c1, c2 = st.columns(2)
    with c1:
        st.success(f"**Random Forest Fit Diagnosis:** {eval_res['models']['Random Forest']['fit_diagnosis']}")
    with c2:
        st.info(f"**SVM (RBF) Fit Diagnosis:** {eval_res['models']['SVM (RBF)']['fit_diagnosis']}")

    # Visual charts
    tabs = st.tabs(["Model Comparison", "Confusion Matrices", "Train vs Validation", "Feature Importance", "Correct vs Misclassified", "Classification Report"])
    with tabs[0]:
        img = OUTPUTS_DIR / "module4_model_comparison.png"
        if img.exists():
            st.image(str(img), width="stretch")
    with tabs[1]:
        img = OUTPUTS_DIR / "module4_confusion_matrices.png"
        if img.exists():
            st.image(str(img), width="stretch")
    with tabs[2]:
        img = OUTPUTS_DIR / "module4_train_vs_val.png"
        if img.exists():
            st.image(str(img), width="stretch")
    with tabs[3]:
        img = OUTPUTS_DIR / "module4_feature_importance.png"
        if img.exists():
            st.image(str(img), width="stretch")
    with tabs[4]:
        img = OUTPUTS_DIR / "module4_correct_vs_incorrect.png"
        if img.exists():
            st.image(str(img), width="stretch")
    with tabs[5]:
        for name in ["Random Forest", "SVM (RBF)"]:
            st.markdown(f"#### {name} — 4-Class Report (Unseen DS2)")
            st.code(eval_res["models"][name]["test_metrics"]["classification_report_text"])


def render_experiments_page(selected_model: str, models_ready: bool, dataset_ready: bool):
    st.title("🧪 AI Exploration & Robustness Experiments ")
    st.caption("Stress-test the trained ML classifier against noise, powerline hum, amplitude scaling, RR interval shifts, polarity reversal, sensor disconnect, and unexpected paced ECG patterns.")

    if not (models_ready and dataset_ready):
        st.error("Models or dataset missing.")
        return

    st.subheader("Interactive Before-vs-After Signal Perturbation Lab")
    c1, c2, c3, c4 = st.columns([1, 1, 1.5, 1])
    with c1:
        rec_id = st.selectbox("ECG Record", ["100", "200", "119", "213", "221", "233"])
    with c2:
        target_cls = st.selectbox("Beat Type", ["N", "V", "S", "F"])
    with c3:
        exp_type = st.selectbox(
            "Modification Experiment",
            [
                "Gaussian Noise",
                "Powerline Interference (50/60 Hz)",
                "Baseline Wander",
                "Amplitude Scaling",
                "Modify Heartbeat Interval (RR)",
                "Inverted Polarity",
                "Flatline / Sensor Disconnect",
            ],
        )
    with c4:
        if exp_type in ("Gaussian Noise", "Powerline Interference (50/60 Hz)", "Baseline Wander"):
            param = st.slider("Noise / Drift Strength (× std)", 0.05, 2.0, 0.70, 0.05)
        elif exp_type == "Amplitude Scaling":
            param = st.slider("Scale Factor", 0.05, 5.0, 3.0, 0.1)
        elif exp_type == "Modify Heartbeat Interval (RR)":
            param = st.slider("RR Interval Multiplier", 0.35, 2.0, 0.45, 0.05)
        else:
            param = 1.0
            st.caption("No extra parameter needed.")

    cur_config = (rec_id, target_cls, exp_type, float(param), selected_model)
    run_btn = st.button("▶ Run Experiment", type="primary")

    if run_btn:
        with st.spinner(f"Running '{exp_type}' on Record {rec_id} ({target_cls}) using {selected_model}..."):
            res = run_single_experiment(rec_id, target_cls, exp_type, float(param), model_name=selected_model)
        st.session_state["last_experiment_result"] = res
        st.session_state["last_experiment_config"] = cur_config

    res = st.session_state["last_experiment_result"]
    if res is None:
        st.info("Select an ECG record, beat type, modification experiment, and strength above, then click **▶ Run Experiment** to execute on demand (saves CPU on Streamlit Cloud).")
    else:
        if st.session_state["last_experiment_config"] != cur_config:
            st.warning("Parameters changed since the last run. Showing previous result — click **▶ Run Experiment** to update.")

        # Prediction cards
        p1, p2, p3 = st.columns(3)
        with p1:
            kpi_card(
                "Original Prediction",
                f"{res['orig_pred']['pred_class']} ({res['orig_pred']['confidence']*100:.1f}%)",
                f"True Label: {res['true_class']} — {res['orig_pred']['pred_name']}",
                COLORS.get(res["orig_pred"]["pred_class"], "#0F172A"),
            )
        with p2:
            kpi_card(
                "Modified Prediction",
                f"{res['mod_pred']['pred_class']} ({res['mod_pred']['confidence']*100:.1f}%)",
                f"{res['mod_pred']['pred_name']}",
                COLORS.get(res["mod_pred"]["pred_class"], "#0F172A"),
            )
        with p3:
            verdict = "PREDICTION CHANGED" if res["prediction_changed"] else "PREDICTION STABLE"
            v_col = "#DC2626" if res["prediction_changed"] else "#0EA5A4"
            kpi_card("Effect of Modification", verdict, f"Rec {res['record_id']} | {res['experiment_type']}", v_col)

        st.info(f"**Why did this happen?** {res['explanation']}")

        # Original vs Modified plot
        t_ms = (np.arange(len(res["orig_proc"])) - SAMPLES_BEFORE_R) * 1000.0 / res["fs"]
        col_l, col_r = st.columns(2)
        with col_l:
            fig1 = go.Figure()
            fig1.add_trace(go.Scatter(x=t_ms, y=res["orig_proc"], mode="lines", line={"color": "#0EA5A4", "width": 2.2}, name="Original (processed)"))
            fig1.add_trace(go.Scatter(x=t_ms, y=res["mod_proc"], mode="lines", line={"color": "#DC2626", "width": 1.8, "dash": "dash"}, name="Modified (processed)"))
            fig1.update_layout(title="Preprocessed Waveform: Original vs Modified", xaxis_title="Time rel. to R-peak (ms)", yaxis_title="z-score", height=340, paper_bgcolor="white")
            st.plotly_chart(fig1, width="stretch")
        with col_r:
            fig2 = go.Figure()
            fig2.add_trace(go.Scatter(x=t_ms, y=res["orig_raw"], mode="lines", line={"color": "#475569", "width": 2}, name="Original (raw mV)"))
            fig2.add_trace(go.Scatter(x=t_ms, y=res["mod_raw"], mode="lines", line={"color": "#D97706", "width": 1.6, "dash": "dot"}, name="Modified (raw mV)"))
            fig2.update_layout(title="Raw Signal Before Preprocessing (mV)", xaxis_title="Time rel. to R-peak (ms)", yaxis_title="Amplitude (mV)", height=340, paper_bgcolor="white")
            st.plotly_chart(fig2, width="stretch")

    st.divider()
    st.subheader("Pre-Computed Stress Tests Across Unseen & Unexpected Records")
    exp_saved = load_json_if_exists(OUTPUTS_DIR / "module6_experiments_results.json")

    with st.expander("Re-run full stress-test suite live (Noise Sweep + Paced Records — optional)"):
        st.caption("By default, pre-computed results from `outputs/module6_experiments_results.json` are displayed with zero CPU cost. Click below only if you want to recompute live for the selected model.")
        if st.button("▶ Run Full Stress-Test Suite", key="run_full_suite_btn"):
            with st.spinner(f"Running noise robustness sweep & paced-record tests ({selected_model})..."):
                sweep = run_noise_robustness_sweep(selected_model, record_id="200", max_beats=300)
                paced = run_unexpected_paced_record_test(selected_model)
                st.session_state["live_stress_suite"] = {
                    "model": selected_model,
                    "noise_robustness_sweep": sweep,
                    "unexpected_paced_records": paced,
                }
            st.success(f"Completed full stress-test suite for {selected_model}.")

    active_suite = st.session_state["live_stress_suite"]
    if active_suite is not None:
        st.caption(f"Showing live computed results for **{active_suite['model']}** (cached in session).")
        c_sw, c_pc = st.columns(2)
        with c_sw:
            sw = active_suite["noise_robustness_sweep"]
            fig_sw = go.Figure()
            fig_sw.add_trace(go.Scatter(
                x=sw["noise_levels"],
                y=[a * 100 for a in sw["accuracies"]],
                mode="lines+markers+text",
                text=[f"{a*100:.1f}%" for a in sw["accuracies"]],
                textposition="top center",
                line={"color": "#EF4444", "width": 2.5},
                marker={"size": 8},
                name="Accuracy",
            ))
            fig_sw.update_layout(
                title=f"Noise Robustness Curve — Record {sw['record_id']} ({active_suite['model']})",
                xaxis_title="Additive Gaussian Noise Level (× signal std)",
                yaxis_title="Classification Accuracy (%)",
                yaxis_range=[0, 108],
                height=340,
                paper_bgcolor="white",
            )
            st.plotly_chart(fig_sw, width="stretch")
        with c_pc:
            st.markdown("#### Unexpected Paced Records Test (Excluded from Training)")
            st.caption("MIT-BIH records `102, 104, 107, 217` contain pacemaker spikes (class Q) never seen during training.")
            st.dataframe(
                pd.DataFrame([
                    {
                        "Record": item["record_id"],
                        "Lead": item["lead"],
                        "True Paced/Q %": f"{item['true_paced_or_Q_pct']}%",
                        "Pred N": item["predicted_counts"]["N"],
                        "Pred S": item["predicted_counts"]["S"],
                        "Pred V": item["predicted_counts"]["V"],
                        "Pred F": item["predicted_counts"]["F"],
                    }
                    for item in active_suite["unexpected_paced_records"]
                ]),
                hide_index=True,
                width="stretch",
            )
    elif exp_saved:
        c_sw, c_pc = st.columns(2)
        with c_sw:
            img = OUTPUTS_DIR / "module6_noise_robustness.png"
            if img.exists():
                st.image(str(img), width="stretch")
        with c_pc:
            st.markdown("#### Unexpected Paced Records Test (Excluded from Training)")
            st.caption("MIT-BIH records `102, 104, 107, 217` contain pacemaker spikes (class Q) never seen during training.")
            st.dataframe(
                pd.DataFrame([
                    {
                        "Record": item["record_id"],
                        "Lead": item["lead"],
                        "True Paced/Q %": f"{item['true_paced_or_Q_pct']}%",
                        "Pred N": item["predicted_counts"]["N"],
                        "Pred S": item["predicted_counts"]["S"],
                        "Pred V": item["predicted_counts"]["V"],
                        "Pred F": item["predicted_counts"]["F"],
                    }
                    for item in exp_saved["unexpected_paced_records"]
                ]),
                hide_index=True,
                width="stretch",
            )
            st.caption("Notice how an ML model trained only on N/S/V/F is **forced** to map unfamiliar paced waveforms into one of those 4 classes — highlighting the need for out-of-distribution rejection in real medical systems.")


if __name__ == "__main__":
    main()
