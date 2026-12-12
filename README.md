# AutoNIDS — Anomaly-Based Network Intrusion Detection System

An academic research project implementing a **Semi-Supervised Anomaly-Based Network Intrusion Detection System (NIDS)** using the **CICIDS2017** benchmark dataset and a **white-box Isolation Forest** built from first principles in NumPy.

---

## 1. What We Are Doing

Traditional **signature-based NIDS** rely on known attack patterns and struggle to detect novel or zero-day intrusions. **AutoNIDS** takes an **anomaly-based (novelty detection)** approach:

1. Learn the statistical geometry of **purely benign (normal) network traffic** from Monday's CICIDS2017 capture (`Monday-WorkingHours.pcap_ISCX.csv`), without exposing the model to attack labels during training.
2. Score unseen network traffic from held-out captures (starting with Friday's DDoS capture, `Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv`) and flag flows that isolate unusually quickly as anomalies.
3. Maintain full transparency, reproducibility, and academic explainability across every stage—from raw CSV auditing to tree-splitting math and evaluation metrics.

---

## 2. How We Approach the Problem

### A. Streaming $O(1)$ Inspection & Data Sanitization (Standard Library Python)
- Raw CICIDS2017 spans **8 CSV files (~1.03 GB uncompressed, 2,830,743 network flows)** with **79 columns**.
- Rather than loading entire files into RAM at once, inspection (`01_inspect_single_csv.py`, `02_inspect_all_csvs.py`) and cleaning (`03_preprocess_single_file.py`, `03b_preprocess_monday.py`) stream files **row-by-row** using Python's built-in `csv`, `math`, `statistics`, `collections`, and `pathlib` modules.
- **Defects resolved with 100% row retention (zero dropped rows):**
  - **Header whitespace**: Stripped leading/trailing spaces found in raw column names (e.g., `' Label'` $\rightarrow$ `'Label'`).
  - **Duplicate column header**: Disambiguated the duplicate `'Fwd Header Length'` column (indices 34 and 55) to `'Fwd Header Length'` and `'Fwd Header Length.1'` so all 79 columns remain unique.
  - **Infinite values (`+Inf`)**: Division by zero when `Flow Duration == 0` produced `+Inf` in rate features (`Flow Bytes/s`, `Flow Packets/s`). Instead of deleting rows (which discards bursty attack flows) or zeroing them (which distorts high-rate bursts into idle flows), `+Inf` values are capped at each feature's maximum observed finite value.
  - **Missing values (`NaN`)**: Undefined `0/0` rate calculations are imputed using the feature median from valid finite samples.

### B. First-Principles White-Box Isolation Forest (Pure NumPy)
- On the project's Windows 11 environment, Enterprise Application Control / Smart App Control blocked unsigned compiled C-extension `.pyd` modules required by `pandas` and `scipy`/`scikit-learn`.
- To keep the pipeline fully self-contained, portable, and mathematically transparent, we implemented **Isolation Forest directly in vectorized NumPy** (`scripts/isolation_forest_model.py`) following **Liu, Ting, & Zhou (IEEE ICDM 2008)**:
  - Custom `IsolationTreeNode`, `IsolationTree`, and `IsolationForest` classes.
  - Ensemble of `n_estimators = 100` random binary trees with subsampling $\psi = 256$ (`max_samples = 256`) and bounded depth $\lceil \log_2(256) \rceil = 8$ to mitigate swamping and masking.
  - Unsuccessful BST average path length normalization factor:
    $$c(n) = 2\left(\ln(n - 1) + \gamma\right) - \frac{2(n - 1)}{n}, \quad \gamma \approx 0.5772156649$$
  - Anomaly score calculation:
    $$s(x, n) = 2^{-\frac{E(h(x))}{c(\psi)}}$$

### C. Semi-Supervised Train / Evaluation Separation
- **Training set**: Sampled strictly from `Monday-WorkingHours.cleaned.csv` (verified **100% `BENIGN`**).
- **Held-out test set**: Evaluated on `Friday-WorkingHours-Afternoon-DDos.cleaned.csv` (`BENIGN` + `DDoS`). Ground-truth labels are used **only** after scoring to compute evaluation metrics.

---

## 3. What We Have Achieved Till Now

### Completed Phases
- **Phase 0 — Workspace & Environment Audit**: Verified all 8 raw CICIDS2017 CSV files in `data_raw/MachineLearningCVE/`, set up `requirements.txt` and `PROJECT_STATUS.md`, and identified OS DLL constraints.
- **Phase 1 — Dataset Inspection (Single-File & Cross-File)**:
  - Verified **2,830,743** total rows across all 8 CSVs with an identical 79-column schema.
  - Global distribution: **2,273,097 BENIGN (80.30%)** and **557,646 ATTACK (19.70%)** across 14 attack categories.
  - Verified **1,358 NaN cells** and **4,412 Inf cells** globally.
  - Confirmed `Monday-WorkingHours.pcap_ISCX.csv` contains **529,918 flows** that are **100.00% BENIGN**.
- **Phase 2 — Algorithm Theory & Formulation**: Documented Isolation Tree splitting, path-length scoring, subsampling, and data-leakage prevention.
- **Phase 3 — Preprocessing Pipeline**:
  - Cleaned **Friday DDoS** (`data_processed/Friday-WorkingHours-Afternoon-DDos.cleaned.csv`): **225,745 rows** retained (100.0%), 68 invalid values resolved (30 `+Inf` and 4 `NaN` in `Flow Bytes/s`, 34 `+Inf` in `Flow Packets/s`).
  - Cleaned **Monday Benign** (`data_processed/Monday-WorkingHours.cleaned.csv`): **529,918 rows** retained (100.0%), 874 invalid values resolved (373 `+Inf` and 64 `NaN` in `Flow Bytes/s`, 437 `+Inf` in `Flow Packets/s`).
- **Phase 4 & 5 — Baseline Training & Evaluation**:
  - Trained on **63,364 pure `BENIGN` Monday flows** (78 features, ~12% sample, `random_state=42`) and saved `models/isolation_forest_baseline.pkl`.
  - Evaluated on the first **100,000 held-out flows** from Friday DDoS (**38,806 BENIGN** / **61,194 DDoS**).

### Verified Baseline Results (`reports/baseline_evaluation_results.txt`)

**Confusion Matrix (100,000 Friday test flows):**

| | Predicted Normal (`0`) | Predicted Attack (`1`) |
|---|---|---|
| **Actual Normal (`0`)** | **25,010** (`TN`) | **13,796** (`FP`) |
| **Actual Attack (`1`)** | **19,990** (`FN`) | **41,204** (`TP`) |

**Metrics & Runtime:**
- **Accuracy**: `66.21%`
- **Attack Detection Recall**: `67.33%` (caught 41,204 of 61,194 unseen DDoS flows)
- **Attack Precision**: `74.92%`
- **F1-Score**: `0.7092`
- **False Positive Rate (FPR)**: `35.55%`
- **Training Duration**: `1.23 seconds` (latest recorded run in `reports/baseline_evaluation_results.txt`)
- **Prediction Throughput**: `89,338 flows / second`

---

## 4. Repository Structure

```text
AutoNIDS/
├── data_raw/
│   └── MachineLearningCVE/              # 8 original immutable CICIDS2017 CSVs (gitignored)
├── data_processed/
│   ├── Friday-WorkingHours-Afternoon-DDos.cleaned.csv
│   └── Monday-WorkingHours.cleaned.csv
├── models/
│   └── isolation_forest_baseline.pkl    # Trained pure-NumPy Isolation Forest model
├── reports/
│   ├── baseline_evaluation_results.txt  # Latest confusion matrix and metrics
│   ├── FINAL_PROJECT_REPORT.md          # Full academic report & literature review
│   ├── stage1_report.json               # Detailed Stage 1 audit output
│   └── stage1_summary.txt               # Stage 1 audit text summary
├── scripts/
│   ├── 01_inspect_single_csv.py         # Task 1.1: Single-CSV streaming audit
│   ├── 02_inspect_all_csvs.py           # Task 1.2: All-8-CSVs streaming audit
│   ├── 03_preprocess_single_file.py     # Task 3.1: Clean Friday DDoS CSV
│   ├── 03b_preprocess_monday.py         # Task 3.2: Clean Monday Benign CSV
│   ├── isolation_forest_model.py        # White-box NumPy Isolation Forest implementation
│   ├── 04_isolation_forest.py           # Earlier draft of the NumPy Isolation Forest module
│   ├── 05_train_and_evaluate.py         # End-to-end Monday train + Friday DDoS eval
│   └── stage1_audit.py                  # Earlier pandas-based Stage 1 audit script
├── PROJECT_STATUS.md                    # Verified phase-by-phase progress log
├── README.md                            # Project overview and documentation
└── requirements.txt                     # Listed Python dependencies (numpy, pandas, scikit-learn)
```

---

## 5. How to Run

From the repository root (`D:\projects\AutoNIDS`):

1. **Inspect raw CSV data (standard library only):**
   ```bash
   python scripts/01_inspect_single_csv.py
   python scripts/02_inspect_all_csvs.py
   ```

2. **Preprocess raw captures into `data_processed/`:**
   ```bash
   python scripts/03_preprocess_single_file.py
   python scripts/03b_preprocess_monday.py
   ```

3. **Train on Monday benign flows and evaluate on Friday DDoS flows (requires `numpy`):**
   ```bash
   python scripts/05_train_and_evaluate.py
   ```

---

## 6. Known Limitations & Planned Next Steps

### Current Limitations
- **Cross-day temporal drift**: Training only on Monday and testing on Friday contributes to the `35.55%` False Positive Rate as legitimate traffic shifts over the week.
- **Test-distribution percentile thresholding**: In the baseline script (`scripts/05_train_and_evaluate.py`), the binary decision threshold was set via `np.percentile(anomaly_scores, 45)` on the evaluation score distribution. For strict leakage-free deployment, the threshold should be calibrated exclusively from benign training/validation scores (or evaluated across thresholds with ROC-AUC).
- **Single attack scenario evaluated**: Only Friday afternoon DDoS (first 100,000 rows) has been evaluated so far.
- **Unpruned features & duplicates**: Zero-variance constant columns and duplicate flows identified during auditing have not yet been removed or studied for ablation effects.

### Next Steps
1. Calibrate decision thresholds strictly on Monday benign validation scores and plot **ROC-AUC / PR-AUC** across thresholds without touching test labels.
2. Preprocess and evaluate across the remaining CICIDS2017 attack captures (**PortScan**, **Brute Force**, **DoS**, **Bot**, **Web Attacks**, **Infiltration**).
3. Perform feature ablation (dropping zero-variance constant columns and potential shortcut features such as `Destination Port`) and deduplication checks.
4. Compare the white-box Isolation Forest baseline against an additional unsupervised model (e.g., an Autoencoder) once environment constraints permit.

---

## 7. Key Academic References

- **F. T. Liu, K. M. Ting, and Z.-H. Zhou**, *"Isolation Forest,"* 2008 Eighth IEEE International Conference on Data Mining (ICDM), pp. 413–422, 2008. DOI: `10.1109/ICDM.2008.17`
- **K. Sadaf and J. Sultana**, *"Intrusion Detection Based on Auto-encoder and Isolation Forest in Fog Computing,"* IEEE Access, vol. 8, pp. 167059–167068, 2020. DOI: `10.1109/ACCESS.2020.3023807`
- **Z. M. Maseer et al.**, *"Benchmarking of Machine Learning for Anomaly Based Intrusion Detection Systems in the CICIDS2017 Dataset,"* IEEE Access, vol. 9, pp. 22351–22370, 2021. DOI: `10.1109/ACCESS.2021.3056614`
- **I. Sharafaldin, A. H. Lashkari, and A. A. Ghorbani**, *"Toward Generating a New Intrusion Detection Dataset and Intrusion Traffic Characterization,"* ICISSP, pp. 108–116, 2018. DOI: `10.5220/0006639801080116`
