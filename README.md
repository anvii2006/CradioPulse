# Real-Time ECG Arrhythmia Detection and Heart Monitoring System

A complete **3rd-year B.Tech CSE ELC project** implementing all six assessment modules using the authentic **PhysioNet MIT-BIH Arrhythmia Database (`mitdb` v1.0.0)**.

> **Disclaimer:** This is an educational machine learning prototype — **NOT** a clinical medical diagnostic device.

---

## Project Structure

```
ECG_Heart_Monitor/
├── app.py                   # Module 5 & 6: Streamlit medical monitoring dashboard
├── download_dataset.py      # Downloads & verifies MIT-BIH database (48 records)
├── eda.py                   # Module 1: Data exploration & Module 2 plots
├── preprocessing.py         # Module 2: Filters, smoothing, normalization, R-peaks
├── feature_extraction.py    # Module 3: 37 ECG morphological, RR & statistical features
├── train_model.py           # Module 3: Inter-patient DS1/DS2 RF & SVM training
├── evaluation.py            # Module 4: Metrics, confusion matrices & error analysis
├── realtime_simulator.py    # Module 5: Chunked real-time ECG stream classifier
├── experiments.py           # Module 6: Noise, scaling, RR & unexpected pattern tests
├── requirements.txt         # Python dependencies
├── dataset/                 # Downloaded PhysioNet MIT-BIH records (.hea/.dat/.atr)
├── models/                  # Saved models, scaler, cache & metadata.json
├── outputs/                 # All generated plots, CSVs & JSON metrics
└── report/                  # Comprehensive college-level ELC project report
```

---

## Quick Start (macOS / VS Code)

1. Open the `ECG_Heart_Monitor` folder in VS Code.
2. Open the integrated terminal and activate the virtual environment:
   ```bash
   source .venv/bin/activate
   ```
   *(If setting up from scratch on another machine: `python3.11 -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt`)*
3. Download the MIT-BIH dataset *(already done if `dataset/` has 48 records)*:
   ```bash
   python download_dataset.py
   ```
4. Run Module 1 & 2 EDA & Preprocessing visualizations:
   ```bash
   python eda.py
   ```
5. Train Random Forest and SVM models (Module 3):
   ```bash
   python train_model.py
   ```
6. Run comprehensive unseen-patient evaluation (Module 4):
   ```bash
   python evaluation.py
   ```
7. Run Module 6 AI robustness experiments:
   ```bash
   python experiments.py
   ```
8. Launch the interactive Streamlit dashboard (Module 5 & 6):
   ```bash
   streamlit run app.py
   ```

---

## Key Technical Highlights

- **Dataset:** Actual MIT-BIH Arrhythmia Database (48 records, 360 Hz, ~109,000+ annotated beats).
- **Zero Data Leakage:** Strict **de Chazal et al. (2004) inter-patient DS1/DS2 split** (22 train patients vs 22 completely unseen test patients; 4 paced records held out for unexpected-pattern testing).
- **Standard Labels:** AAMI EC57 mapping (`N`, `S`, `V`, `F`, plus `Q` analyzed in EDA/Module 6).
- **Class Imbalance Handling:** Balanced class weights for both Random Forest and SVM, plus `GroupKFold` validation inside DS1.
- **Real-Time Simulation:** Chunk-by-chunk ECG streaming with live R-peak detection, beat classification, abnormal alerts, and per-beat latency in milliseconds.
