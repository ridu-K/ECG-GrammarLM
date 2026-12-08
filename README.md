# ECG-GrammarLM — Supporting Code

Supporting code for the paper *"GrammarLM: Explainable Transformer-Based
Arrhythmia Detection via Grammar-Aware ECG Tokenization for Consumer
Healthcare Devices."*

Converts PTB-XL 12-lead ECGs into a 58-token clinical grammar and classifies
the five diagnostic superclasses (NORM, MI, STTC, CD, HYP) with a Transformer
encoder.

## Notebooks (run in order)

1. `01_data_loading.ipynb` — load PTB-XL metadata/waveforms, apply official folds
2. `02_signal_preprocessing.ipynb` — filtering and per-lead normalization
3. `03_delineation_and_tokenization.ipynb` — NeuroKit2 delineation + grammar tokenizer + bag-of-tokens baseline
4. `04_transformer_classification_and_report_generation.ipynb` — Transformer training/evaluation + LLM report-generation evaluation
5. `05_baseline_resnet1d_cnn.ipynb` — raw-signal ResNet-1D baseline

## Data

PTB-XL is publicly available on PhysioNet: https://physionet.org/content/ptb-xl/
Not included here due to size; download and point the notebooks at your local copy.

## Setup

```bash
pip install -r requirements.txt
```

Notebook 04's LLM report-generation section additionally requires a local
[Ollama](https://ollama.com) server.
