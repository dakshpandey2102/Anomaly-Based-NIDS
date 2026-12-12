<div align="center">

# 🛡️ AutoNIDS
### Anomaly-Based Network Intrusion Detection System (CICIDS2017 · White-Box Isolation Forest)

[![Python](https://img.shields.io/badge/Python-3.12%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![NumPy](https://img.shields.io/badge/NumPy-Vectorized%20Engine-013243?style=for-the-badge&logo=numpy&logoColor=white)](https://numpy.org/)
[![Dataset](https://img.shields.io/badge/Dataset-CICIDS2017%20(2.83M%20Flows)-0A66C2?style=for-the-badge)](#-verified-baseline-results)
[![Paradigm](https://img.shields.io/badge/ML-Semi--Supervised%20Anomaly%20Detection-2EA44F?style=for-the-badge)](#methodology-why-semi-supervised)
[![Throughput](https://img.shields.io/badge/Throughput-89%2C338%20flows%2Fsec-FF6F00?style=for-the-badge)](#-verified-baseline-results)

**A transparent, zero-black-box Network Intrusion Detection System trained exclusively on benign traffic to isolate unseen network attacks — engineered with streaming O(1)-memory preprocessing and a first-principles NumPy Isolation Forest.**

[Overview](#-overview) · [Architecture](#-architecture--approach) · [Engineering Highlights](#-key-engineering-decisions) · [Verified Results](#-verified-baseline-results) · [Quickstart](#-quickstart) · [Roadmap](#-limitations--roadmap)

</div>

---

## 🎯 Overview

Signature-based intrusion detection systems (IDS) excel at matching known threats, but fail against novel or **zero-day** attacks whose signatures do not yet exist. **AutoNIDS** addresses this gap using **semi-supervised novelty detection**:

- **Learn Only Normal Traffic:** The model is trained strictly on **100% `BENIGN` Monday network flows** from the CICIDS2017 benchmark — never seeing attack labels or malicious samples during training.
- **Isolate Unseen Threats:** When evaluated against held-out Friday traffic containing **DDoS** floods, anomalous flows require fewer random recursive splits to isolate and are flagged by path-length scoring.
- **Built from First Principles:** Rather than wrapping a black-box `scikit-learn` call, the Isolation Forest ensemble (`IsolationTreeNode`, `IsolationTree`, `IsolationForest`) is implemented from scratch in **vectorized NumPy** following **Liu, Ting, & Zhou (IEEE ICDM 2008)**.

---

## 🧭 Architecture & Approach

```mermaid
flowchart LR
    A["Raw CICIDS2017 CSVs<br/>(8 files · 2.83M flows · 1.03 GB)"] --> B["Streaming Auditor<br/>(01 & 02 · Stdlib O(1) RAM)"]
    B --> C["2-Pass Streaming Cleaner<br/>(03 & 03b · 100% Row Retention)"]
    C --> D["Monday Cleaned<br/>(529,918 BENIGN flows)"]
    C --> E["Friday DDoS Cleaned<br/>(225,745 BENIGN + DDoS flows)"]
    D --> F["White-Box Isolation Forest<br/>(100 Trees · ψ=256 · Depth 8)"]
    F --> G["Held-Out Evaluation<br/>(05_train_and_evaluate.py)"]
    E --> G
    G --> H["Metrics & Saved Model<br/>(F1: 0.7092 · 89,338 flows/sec)"]
```

### Methodology: Why Semi-Supervised?

| Dimension | Supervised Classifier (e.g., Random Forest) | AutoNIDS (Semi-Supervised Isolation Forest) |
|---|---|---|
| **Training Input** | Features ($X$) **+** Attack Labels ($y$) | Features ($X$) **Only** — pure `BENIGN` baseline |
| **Detection Logic** | Memorizes boundaries of known attack classes | Profiles normal traffic geometry & isolates outliers |
| **Zero-Day Readiness** | Blind to unseen attack classes | Designed to flag novel behavioral deviations |
| **Split Protocol** | Often evaluated with random splits (leakage risk) | **Cross-day evaluation** (Monday train → Friday test) |

---

## ⚙️ Key Engineering Decisions

These design choices prioritize production realism, data integrity, and auditability over inflated benchmark numbers:

### 1. Bypassing OS Security Constraints Without Compromising Rigor
On Windows 11 systems enforced by Enterprise Application Control / Smart App Control, unsigned third-party compiled C-extensions (`.pyd` binaries in `pandas` and `scipy`) can be blocked at DLL load time. Rather than weakening host security:
- **Auditing & Preprocessing** were built purely on Python's **standard library** (`csv`, `math`, `statistics`, `collections`, `pathlib`) with **zero external runtime dependencies**.
- **Model Training & Inference** were implemented directly in **vectorized NumPy** (`scripts/isolation_forest_model.py`), yielding a white-box, inspectable tree engine that runs reliably and achieves **~89k flows/sec**.

### 2. Streaming $O(1)$-Memory Processing (No OOM Crashes)
Loading all **2.83 million CICIDS2017 flows (~1.03 GB)** into memory at once causes severe RAM pressure. Scripts `01`–`03b` process files **row-by-row via file iterators**, keeping auxiliary memory constant while executing a two-pass statistical cleaning pipeline.

### 3. Physics-Aware Sanitization (100% Row Retention)
Auditing all 8 raw CSVs uncovered structural defects that break naive ML pipelines:
- **Header Whitespace (`65/79` columns):** Stripped leading/trailing spaces (e.g., `' Label'` → `'Label'`).
- **Duplicate Feature Collision:** Raw columns 34 and 55 are both named `'Fwd Header Length'`. Disambiguated the second occurrence to `'Fwd Header Length.1'` so all **79 columns** remain unique without silent dictionary overwrites.
- **`+Inf` Rate Values (`4,412` cells globally):** Zero-duration bursts (`Flow Duration == 0`) trigger division-by-zero in `Flow Bytes/s` and `Flow Packets/s`. Deleting those rows discards bursty flood attacks; zeroing them disguises high-rate bursts as idle flows. **AutoNIDS caps `+Inf` at each feature's maximum observed finite value**, preserving the burst signal.
- **`NaN` Values (`1,358` cells globally):** Undefined `0/0` rate divisions are imputed using the **feature median** (robust to extreme outliers).

### 4. First-Principles Isolation Forest Math
Implemented directly from **Liu et al. (IEEE ICDM 2008)**:
- **Subsampling ($\psi = 256$, `n_estimators = 100`, `max_depth = 8`):** Prevents *swamping* and *masking* while maintaining linear scaling.
- **BST Normalization Factor:**
  $$c(n) = 2\left(\ln(n - 1) + \gamma\right) - \frac{2(n - 1)}{n}, \quad \gamma \approx 0.5772156649$$
- **Anomaly Score:**
  $$s(x, n) = 2^{-\frac{E(h(x))}{c(\psi)}}$$
  Short average path lengths $E(h(x))$ push $s(x, n) \to 1.0$ (isolated anomaly), while deep normal paths yield $s(x, n) \le 0.5$.

---

## 📊 Verified Baseline Results

### Dataset Audit Summary (All 8 CICIDS2017 Files)
- **Total Records Audited:** `2,830,743` network flows across `8` CSV files (`79` consistent columns)
- **Global Class Split:** `2,273,097 BENIGN (80.30%)` · `557,646 ATTACK (19.70%)` across `14` attack classes
- **Clean Training Source:** `Monday-WorkingHours.pcap_ISCX.csv` verified **`100.00% BENIGN` (`529,918` flows)**

### Baseline Experiment: Monday `BENIGN` → Friday `DDoS`
- **Training Set:** `63,364` pure `BENIGN` flows sampled from `Monday-WorkingHours.cleaned.csv` (`78` numeric features, `random_state=42`)
- **Evaluation Set:** First `100,000` held-out flows from `Friday-WorkingHours-Afternoon-DDos.cleaned.csv` (`38,806` `BENIGN` / `61,194` `DDoS`)
- **Source Report:** [`reports/baseline_evaluation_results.txt`](reports/baseline_evaluation_results.txt)

| Metric | Measured Score | Engineering Interpretation |
|---|---|---|
| **Attack Detection Recall** | **`67.33%`** | Caught **41,204 / 61,194** DDoS flows with **zero** attack examples in training |
| **Attack Precision** | **`74.92%`** | ~3 out of 4 triggered alerts corresponded to true DDoS attacks |
| **F1-Score** | **`0.7092`** | Solid unsupervised cross-day baseline without label leakage |
| **Accuracy** | **`66.21%`** | Overall classification accuracy on held-out mixed traffic |
| **False Positive Rate (FPR)** | **`35.55%`** | Benign Friday flows flagged due to cross-day temporal/concept drift |
| **Training Duration** | **`1.23 s`** | Fast ensemble construction (`100` trees, $\psi=256$) |
| **Prediction Throughput** | **`89,338 flows/s`** | Real-time vectorized scoring speed |

<details>
<summary><b>View Confusion Matrix (100,000 Held-Out Flows)</b></summary>

| | Predicted Normal (`0`) | Predicted Attack (`1`) |
|---|---|---|
| **Actual Normal (`0`)** | `25,010` (`TN`) | `13,796` (`FP`) |
| **Actual Attack (`1`)** | `19,990` (`FN`) | `41,204` (`TP`) |

</details>

---

## 📁 Project Structure

```text
AutoNIDS/
├── data_raw/
│   └── MachineLearningCVE/              # Immutable raw CICIDS2017 CSVs (gitignored)
├── data_processed/
│   ├── Monday-WorkingHours.cleaned.csv                 # 529,918 cleaned BENIGN flows
│   └── Friday-WorkingHours-Afternoon-DDos.cleaned.csv  # 225,745 cleaned DDoS + BENIGN flows
├── models/
│   └── isolation_forest_baseline.pkl    # Serialized white-box Isolation Forest artifact
├── reports/
│   ├── baseline_evaluation_results.txt  # Verified confusion matrix, metrics & throughput
│   ├── FINAL_PROJECT_REPORT.md          # Complete academic report & literature review
│   ├── stage1_report.json               # Machine-readable Stage 1 audit
│   └── stage1_summary.txt               # Human-readable Stage 1 summary
├── scripts/
│   ├── 01_inspect_single_csv.py         # Single-CSV streaming data quality profiler
│   ├── 02_inspect_all_csvs.py           # Cross-file schema & taxonomy auditor (all 8 CSVs)
│   ├── 03_preprocess_single_file.py     # 2-pass streaming cleaner (Friday DDoS)
│   ├── 03b_preprocess_monday.py         # 2-pass streaming cleaner (Monday Benign)
│   ├── isolation_forest_model.py        # Pure-NumPy white-box Isolation Forest engine
│   ├── 04_isolation_forest.py           # Earlier draft of the NumPy Isolation Forest module
│   ├── 05_train_and_evaluate.py         # End-to-end training & held-out evaluation pipeline
│   └── stage1_audit.py                  # Earlier pandas-based audit script
├── PROJECT_STATUS.md                    # Phase-by-phase verified engineering log
├── requirements.txt                     # Dependency specification (numpy, pandas, scikit-learn)
└── README.md
```

---

## 🚀 Quickstart

### Prerequisites
- **Python 3.12+**
- **For inspection & preprocessing (Scripts `01`–`03b`):** Python standard library only (zero external packages needed).
- **For training & evaluation (Script `05`):** `numpy` (`pip install numpy`).
- Raw CICIDS2017 CSVs placed under `data_raw/MachineLearningCVE/`.

### Run the Pipeline

```bash
# 1. Audit raw dataset (single file -> all 8 files)
python scripts/01_inspect_single_csv.py
python scripts/02_inspect_all_csvs.py

# 2. Run 2-pass streaming sanitization (100% row retention)
python scripts/03b_preprocess_monday.py
python scripts/03_preprocess_single_file.py

# 3. Train on Monday BENIGN flows & evaluate on Friday DDoS flows
python scripts/05_train_and_evaluate.py
```

---

## 🔍 Limitations & Roadmap

> Engineering transparency matters: the current results reflect an honest first baseline rather than overfitted random-split numbers.

### Current Limitations
- **Cross-Day Temporal Drift:** Training on Monday and testing on Friday exposes natural shifts in legitimate background traffic, contributing to the `35.55%` FPR.
- **Test-Distribution Percentile Thresholding:** In `scripts/05_train_and_evaluate.py`, the baseline cutoff uses `np.percentile(anomaly_scores, 45)` on the evaluation scores. Strict deployment requires calibrating thresholds exclusively on a held-out Monday benign validation split.
- **Single Attack Capture Evaluated:** Only the first `100,000` flows of Friday afternoon DDoS have been benchmarked so far.
- **Unpruned Redundancy:** Zero-variance constant features and duplicate flow records identified during Stage 1 auditing are not yet pruned.

### Planned Next Steps
1. **Leakage-Free Threshold Calibration & ROC/PR Curves:** Set decision thresholds strictly from Monday benign validation quantiles and measure ROC-AUC / PR-AUC across operating points to cut FPR.
2. **Multi-Attack Generalization:** Preprocess and benchmark against **PortScan**, **FTP/SSH-Patator**, **DoS Hulk/GoldenEye**, **Botnet**, and **Web Attacks**.
3. **Feature Pruning & Ablation:** Drop zero-variance constant columns and evaluate shortcut-feature sensitivity (e.g., `Destination Port`).
4. **Secondary Baseline Comparison:** Benchmark the white-box Isolation Forest against a reconstruction-based **Autoencoder** baseline.

---

## 📚 References

1. **F. T. Liu, K. M. Ting, & Z.-H. Zhou**, *"Isolation Forest,"* 2008 Eighth IEEE International Conference on Data Mining (ICDM), pp. 413–422, 2008. DOI: [`10.1109/ICDM.2008.17`](https://doi.org/10.1109/ICDM.2008.17)
2. **K. Sadaf & J. Sultana**, *"Intrusion Detection Based on Auto-encoder and Isolation Forest in Fog Computing,"* IEEE Access, vol. 8, pp. 167059–167068, 2020. DOI: [`10.1109/ACCESS.2020.3023807`](https://doi.org/10.1109/ACCESS.2020.3023807)
3. **Z. M. Maseer et al.**, *"Benchmarking of Machine Learning for Anomaly Based Intrusion Detection Systems in the CICIDS2017 Dataset,"* IEEE Access, vol. 9, pp. 22351–22370, 2021. DOI: [`10.1109/ACCESS.2021.3056614`](https://doi.org/10.1109/ACCESS.2021.3056614)
4. **I. Sharafaldin, A. H. Lashkari, & A. A. Ghorbani**, *"Toward Generating a New Intrusion Detection Dataset and Intrusion Traffic Characterization,"* ICISSP, pp. 108–116, 2018. DOI: [`10.5220/0006639801080116`](https://doi.org/10.5220/0006639801080116)
