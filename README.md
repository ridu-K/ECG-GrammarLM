<h1 align="center">🫀 ECG-GrammarLM</h1>

<p align="center">
  <b>Explainable arrhythmia detection by turning ECGs into a clinical "language" a Transformer can read.</b>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white" alt="Python" />
  <img src="https://img.shields.io/badge/PyTorch-2.2%2B-EE4C2C?logo=pytorch&logoColor=white" alt="PyTorch" />
  <img src="https://img.shields.io/badge/Dataset-PTB--XL-0A7E8C" alt="PTB-XL" />
  <img src="https://img.shields.io/badge/LLM-Ollama%20%2B%20Llama%203-000000" alt="Ollama" />
</p>

---

## 📌 Overview

Most deep-learning ECG models work on raw waveforms and behave like black boxes. **ECG-GrammarLM** takes a different route:

1. Each heartbeat is **delineated** (P, QRS, T waves) with NeuroKit2.
2. The measured parameters (heart rate, PR, QRS width, ST deviation, QTc, T-wave shape, RR regularity, …) are mapped to a **58-token clinical grammar** — for example `[QRS_WIDE]`, `[ST_ELEV_MAJOR]`, `[T_INVERTED]`.
3. A **Transformer encoder** reads the resulting "sentence" for all 12 leads and predicts the five PTB-XL diagnostic superclasses.
4. A **local LLM** (Llama 3 via Ollama) turns the tokens and predictions into a human-readable clinical report.

Because every input token has a clinical meaning, attention maps and reports can be traced back to concrete ECG findings.

| Class | Meaning |
|---|---|
| `NORM` | Normal ECG |
| `MI` | Myocardial infarction |
| `STTC` | ST/T-wave change |
| `CD` | Conduction disturbance |
| `HYP` | Hypertrophy |

---

## 🧭 Pipeline

```mermaid
flowchart LR
    A[PTB-XL<br/>12-lead, 500 Hz] --> B[Preprocessing<br/>1–40 Hz bandpass,<br/>50 Hz notch, z-score]
    B --> C[Delineation<br/>NeuroKit2 DWT]
    C --> D[Grammar tokenizer<br/>58 clinical tokens]
    D --> E[Transformer encoder<br/>multi-label classifier]
    E --> F[Predictions +<br/>attention maps]
    F --> G[Llama 3 via Ollama<br/>clinical report]
```

### Example token sequence

```text
[BOS] [LEAD_I] [HR_SLOW_NORMAL] [P_TALL] [QRS_NORMAL] [QRS_HIGH_AMP] [ST_DEPR_MAJOR]
      [T_UPRIGHT_TALL] [PR_NORMAL] [QTC_NORMAL] [RR_REGULAR] [SEP]
      [LEAD_II] [HR_SLOW_NORMAL] [P_TALL] [QRS_WIDE] ... [EOS]
```

<details>
<summary><b>Full 58-token vocabulary</b></summary>

| Group | Tokens |
|---|---|
| Special | `[PAD]` `[UNK]` `[BOS]` `[EOS]` `[SEP]` |
| Leads | `[LEAD_I]` `[LEAD_II]` `[LEAD_III]` `[LEAD_AVR]` `[LEAD_AVL]` `[LEAD_AVF]` `[LEAD_V1]` … `[LEAD_V6]` |
| Heart rate | `[HR_BRADY]` `[HR_SLOW_NORMAL]` `[HR_NORMAL]` `[HR_FAST_NORMAL]` `[HR_TACHY]` |
| P wave | `[P_ABSENT]` `[P_NORMAL]` `[P_WIDE]` `[P_TALL]` `[P_BIFID]` |
| QRS | `[QRS_NARROW]` `[QRS_NORMAL]` `[QRS_WIDE]` `[QRS_VERY_WIDE]` `[QRS_HIGH_AMP]` `[QRS_LOW_AMP]` |
| ST segment | `[ST_ISOELECTRIC]` `[ST_ELEV_MINOR]` `[ST_ELEV_MAJOR]` `[ST_DEPR_MINOR]` `[ST_DEPR_MAJOR]` |
| T wave | `[T_UPRIGHT_NORMAL]` `[T_UPRIGHT_TALL]` `[T_FLAT]` `[T_INVERTED]` `[T_BIPHASIC]` |
| PR interval | `[PR_SHORT]` `[PR_NORMAL]` `[PR_LONG]` `[PR_VERY_LONG]` |
| QTc | `[QTC_SHORT]` `[QTC_NORMAL]` `[QTC_BORDERLINE]` `[QTC_PROLONGED]` |
| Rhythm | `[RR_REGULAR]` `[RR_MILDLY_IRREGULAR]` `[RR_IRREGULAR]` |
| Axis | `[AXIS_NORMAL]` `[AXIS_LEFT_DEV]` `[AXIS_RIGHT_DEV]` `[AXIS_EXTREME]` |

</details>

---

## 📂 Repository structure

Run the notebooks **in order** — each one saves the files the next one loads.

| # | Notebook | What it does |
|---|---|---|
| 1 | [`01_data_loading.ipynb`](01_data_loading.ipynb) | Loads PTB-XL metadata and 500 Hz waveforms, maps SCP codes to the 5 superclasses, and applies the official folds (1–8 train, 9 val, 10 test) to avoid patient leakage |
| 2 | [`02_signal_preprocessing.ipynb`](02_signal_preprocessing.ipynb) | Per-lead cleaning: NaN handling, DC removal, 1–40 Hz Butterworth bandpass, 50 Hz notch, z-score normalization, plus visual QC |
| 3 | [`03_delineation_and_tokenization.ipynb`](03_delineation_and_tokenization.ipynb) | NeuroKit2 delineation, the `ECGGrammarTokenizer`, dataset tokenization and a bag-of-tokens logistic-regression sanity check |
| 4 | [`04_transformer_classification_and_report_generation.ipynb`](04_transformer_classification_and_report_generation.ipynb) | Trains and evaluates the Transformer, tunes per-class thresholds, visualizes attention, and generates and evaluates LLM reports |
| 5 | [`05_baseline_resnet1d_cnn.ipynb`](05_baseline_resnet1d_cnn.ipynb) | ResNet-1D baseline trained directly on raw signals (binary and 5-class) |

---

## ⚙️ Setup

### 1. Clone and install

```bash
git clone https://github.com/ridu-K/ECG-GrammarLM.git
cd ECG-GrammarLM
pip install -r requirements.txt
```

Main dependencies: `numpy`, `pandas`, `scipy`, `scikit-learn`, `wfdb`, `neurokit2`, `torch`, `matplotlib`, `seaborn`, `ollama`, `rouge-score`, `tqdm`.

A CUDA GPU is recommended for notebooks 04 and 05 (results below were produced on a 4 GB RTX A2000 laptop GPU).

### 2. Download the data

Download **PTB-XL** from PhysioNet: <https://physionet.org/content/ptb-xl/>
The dataset is not included here because of its size.

### 3. Set your paths

At the top of each notebook, point the path variables at your local copy:

```python
DATA_PATH      = "path/to/ptb-xl/"            # folder containing ptbxl_database.csv
PROCESSED_PATH = "path/to/data/processed/"    # created automatically
TOKENIZED_PATH = "path/to/data/tokenized/"    # created automatically
```

### 4. (Optional) Local LLM for report generation

The report-generation part of notebook 04 needs a local [Ollama](https://ollama.com) server with Llama 3:

```bash
ollama pull llama3
ollama serve
```

---

## 🧠 Model

| Setting | Value |
|---|---|
| Architecture | Transformer encoder (multi-label classification head) |
| Embedding dim (`d_model`) | 256 |
| Layers / heads | 6 / 8 |
| Feed-forward dim | 1024 |
| Dropout | 0.1 |
| Max sequence length | 128 tokens |
| Optimizer | AdamW, lr = 3e-4 |
| Batch size | 32 |
| Loss | Class-weighted BCE (handles label imbalance) |
| Training | Up to 50 epochs, early stopping on validation AUC |

---

## 📊 Results (PTB-XL test fold 10)

### Transformer on grammar tokens

With per-class thresholds tuned on the validation set:

| Class | AUC | F1 |
|---|---|---|
| NORM | 0.855 | 0.648 |
| MI | 0.782 | 0.401 |
| STTC | 0.854 | 0.649 |
| CD | 0.888 | 0.802 |
| HYP | 0.900 | 0.696 |
| **Macro** | **0.856** | **0.639** |

A simple **bag-of-tokens logistic regression** already reaches a macro AUC of **0.807** on validation. This shows the grammar alone carries strong diagnostic signal.

### LLM report generation (30 test records)

| Metric | Value |
|---|---|
| Clinical entity recall (predicted findings kept in the report) | **90.2%** |
| Hallucinated findings | **0** |
| ROUGE-1 / ROUGE-2 / ROUGE-L vs template reports | 31.4% / 6.1% / 23.8% |
| Type-token ratio (lexical diversity) | 0.070 (vs 0.043 for templates) |

### Raw-signal ResNet-1D baseline

| Task | Accuracy | AUC |
|---|---|---|
| Binary (Normal vs Abnormal) | 85.8% | 0.937 |
| 5-class (single-label) | 68.3% | 0.889 (macro) |

The raw-signal CNN gets higher AUC but gives no clinical explanation. ECG-GrammarLM trades a little accuracy for predictions that are built from named, interpretable ECG findings.

---

## 📝 Example output

```text
ECG-GrammarLM INTERPRETATION REPORT
==================================================
RHYTHM:       Regular rhythm. Low-normal rate (60-80 bpm).
CONDUCTION:   First-degree AV block (PR > 200ms)
ST-T CHANGES: ST depression in Lead I; ST depression in Lead II; ...
AI INTERPRETATION:
  [High confidence: 82%] Conduction abnormality detected.
⚠  DISCLAIMER: AI-generated. Requires clinical verification.
```

---

## ⚠️ Disclaimer

This is a **research prototype**. It is not a medical device and must not be used for clinical diagnosis or treatment decisions.
