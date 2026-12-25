# NepSent-Engine

[![Pytest CI](https://github.com/koiralapariksit/NepSent-Engine/actions/workflows/ci.yml/badge.svg)](https://github.com/koiralapariksit/NepSent-Engine/actions/workflows/ci.yml)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%20%7C%203.12-blue)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Schema: 2.0-Ordinal](https://img.shields.io/badge/Schema-2.0--ordinal-green)](nepali_scraper/config.py)

NepSent-Engine provides Nepali Unicode normalization, annotation agreement, grouped data splitting, and sentiment model evaluation.

[Try the Nepali sentiment demo](https://koiralapariksit.github.io/NepSent-Engine/) · [Review held-out metrics](https://koiralapariksit.github.io/NepSent-Engine/metrics.json) · [Report a reproducible issue](https://github.com/koiralapariksit/NepSent-Engine/issues)

### Run locally

In a fresh Python 3.12 virtual environment, run these commands from a checkout.

```sh
python -m pip install .
nepsent --help
```

### Reproduce the browser benchmark

In a separate Python 3.12 environment at the repository root, run the following. The script downloads a pinned CSV from [Sagar32](https://huggingface.co/datasets/Sagar32/NepaliDevanagariSentimentAnalysis) and checks its SHA-256 digest. It exports aggregate metrics and browser weights into `public/`. Keep generated files out of commits.

```sh
python -m pip install numpy==2.3.5 scipy==1.17.0 scikit-learn==1.8.0 joblib==1.5.3 threadpoolctl==3.6.0
python benchmark.py
```

The demo uses character TF-IDF and class-balanced logistic regression. It keeps Devanagari word runs, groups identical inputs, drops conflicting labels, and uses an 80/20 stratified split with seed 42. Features are fitted on the training split only. The metrics include a majority baseline, class supports and confusion matrices in negative, neutral, positive order. The dataset's annotation process is unverified and similar texts may cross partitions. These results apply only to this demo. The separate Streamlit app requires a trained checkpoint.

### Help evaluate the demo

Try an original Nepali sentence with negation or mixed scripts. Open an issue with your expected label, observed result and a brief explanation. Include only text you are free to share. Researchers can also report reproduction details, including the commit, Python version and any metric differences.

**Project Lead & Maintainer:** Parikshit Koirala (`koiralapariksit/NepSent-Engine`)  
**Software Engineering Assistance:** Antigravity (Advanced Agentic AI Assistant)  
**Research protocol:** Empirical research hypotheses and protocol are detailed in [`docs/RESEARCH_PROTOCOL.md`](docs/RESEARCH_PROTOCOL.md).

---

## 1. Core Architectural Pillars

```
+-------------------------------------------------------------------------------------------------+
|                                    NepSent-Engine Architecture                                  |
+-------------------------------------------------------------------------------------------------+
|                                                                                                 |
|   [ RAW DATA SOURCES ]                                                                          |
|   (News: Ratopati/Setopati | Reviews: Daraz | Social: Twitter/Reddit)                           |
|            |                                                                                    |
|            v                                                                                    |
|   [ DATA INGESTION & PROVENANCE ] (nepali_scraper/collectors.py)                                |
|   - NFC Normalization + ZWJ/ZWNJ Preservation                                                   |
|   - Minimum Devanagari Script Ratio (>= 0.70)                                                   |
|   - Exact Deduplication (SHA-256) + Near-Duplicate Detection (Jaccard >= 0.85)                  |
|   - Hindi / Non-Nepali Function Word Contamination Filter                                       |
|            |                                                                                    |
|            v                                                                                    |
|   [ DOUBLE-BLIND ANNOTATION & IAA ] (nepali_scraper/annotation.py)                              |
|   - Schema 2.0-Ordinal: 0 (Negative) < 1 (Neutral) < 2 (Positive)                               |
|   - Weighted Cohen's Kappa (Linear & Quadratic) + Per-Domain Agreement                          |
|   - Formal Native Speaker Handbook (docs/ANNOTATION_GUIDELINES.md)                              |
|            |                                                                                    |
|            v                                                                                    |
|   [ ZERO-LEAKAGE PARTITIONING ] (nepali_scraper/splitter.py)                                    |
|   - Hash-Grouped Stratified Split (80% Train / 10% Val / 10% Test)                              |
|   - Guaranteed Zero Train-Test Sentence Overlap                                                 |
|   - Statistical Power Guard: Flags splits where class test support < 80                         |
|            |                                                                                    |
|            v                                                                                    |
|   [ 4-TIER MODEL BENCHMARK LADDER ] (nepali_scraper/models/)                                    |
|   Level 0: Majority Class Baseline Classifier                                                   |
|   Level 1: N-gram Logistic Regression & Platt-Calibrated LinearSVC (Word + Char-WB)             |
|   Level 2: Subword TF-IDF Classifier (SubwordTfidfClassifier, Char n-grams 3-6)                 |
|   Level 3/4: Pretrained Deep Transformers (mBERT, MuRIL, NepBERTa)                              |
|            |                                                                                    |
|            v                                                                                    |
|   [ STATISTICAL EVALUATION & ERROR TAXONOMY ] (nepali_scraper/evaluation/)                      |
|   - Non-Parametric Empirical Percentile Bootstrap (B = 2,000 resamples) for Macro F1           |
|   - Paired Bootstrap Difference Test & McNemar's Contingency Test                               |
|   - Leave-One-Domain-Out (LODO) Cross-Domain Generalization                                     |
|   - Nepali Morphological Negation Detector & Subword Fertility Telemetry                        |
|            |                                                                                    |
|            v                                                                                    |
|   [ INTERFACES ]                                                                                |
|   - Unified CLI: `nepsent` (nepali_scraper/cli.py)                                              |
|   - Honest Streamlit Application: `app.py` (Blocks untrained demo mode)                        |
|                                                                                                 |
+-------------------------------------------------------------------------------------------------+
```

---

## 2. Quickstart Installation

Install Git and Python 3.10 or later, then clone the repository.

```bash
git clone https://github.com/koiralapariksit/NepSent-Engine.git
cd NepSent-Engine
```

Create and activate a virtual environment using the commands for your shell.

**macOS or Linux (bash or zsh)**

```bash
python3 -m venv venv
source venv/bin/activate
```

**Windows (PowerShell)**

```powershell
py -3 -m venv venv
.\venv\Scripts\Activate.ps1
```

From the repository root, use the active environment to install dependencies and run the full test suite.

```bash
python -m pip install -r requirements.txt
python -m pytest -v
```

The final pytest summary shows the results for your checkout. To list the tests without running them, use `python -m pytest --collect-only -q`.

---

## 3. End-to-End CLI Pipeline

NepSent-Engine provides the `nepsent` command-line tool to execute every stage of the research pipeline:

### Step 1: Ingest and Validate Raw Data
```bash
python -m nepali_scraper.cli ingest \
  --input data/pilot_raw.jsonl \
  --output data/clean_corpus.jsonl \
  --source "daraz_ecommerce" \
  --domain "ecommerce_reviews" \
  --license "CC-BY-4.0"
```

### Step 2: Leakage-Free Stratified Splitting
```bash
python -m nepali_scraper.cli split \
  --input data/clean_corpus.jsonl \
  --output-dir data/splits/gold \
  --train-ratio 0.8 --val-ratio 0.1 --test-ratio 0.1 --seed 42
```

### Step 3: Inter-Annotator Agreement (Double-Blind)
```bash
python -m nepali_scraper.cli iaa \
  --file1 data/annotator_1.jsonl \
  --file2 data/annotator_2.jsonl \
  --output reports/iaa_summary.json
```

### Step 4: Train Benchmark Models
```bash
# Train Level 1 TF-IDF Logistic Regression Baseline
python -m nepali_scraper.cli train \
  --data-dir data/splits/gold \
  --model tfidf_logreg \
  --output-dir checkpoints/tfidf_logreg

# Train Level 1 Platt-Calibrated LinearSVC
python -m nepali_scraper.cli train \
  --data-dir data/splits/gold \
  --model tfidf_svm \
  --output-dir checkpoints/tfidf_svm
```

### Step 5: Statistically Rigorous Evaluation (B=2,000 Bootstrap CIs)
```bash
python -m nepali_scraper.cli evaluate \
  --checkpoint checkpoints/tfidf_logreg \
  --test-file data/splits/gold/test.jsonl \
  --output-report reports/evaluation_results.json \
  --n-resamples 2000
```

### Step 6: Calibrated Single or Batch Inference
```bash
python -m nepali_scraper.cli predict \
  --checkpoint checkpoints/tfidf_logreg \
  --text "यो सामान एकदमै राम्रो छ, समयमै डेलिभरी भयो।"
```

---

## 4. Public Interactive Demonstration (`app.py`)

Launch the honest Streamlit demonstration application:

```bash
streamlit run app.py
```

### Anti-Fabrication Safeguards in `app.py`:
- **Untrained Demo Blocked:** If no trained models exist in `checkpoints/`, the app explicitly halts and instructs the evaluator to train a checkpoint first.
- **Calibration Transparency:** Softmax scores from transformers are clearly labeled `Uncalibrated Softmax Score (Heuristic Only)`, while Platt-calibrated models are labeled `Platt-Calibrated Probability`.
- **Live Linguistic Readout:** Real-time tokenization, Devanagari character ratios, genuine morphological negation identification, and code-mixing detection.

---

## 5. Model Benchmark Ladder (Empirical Results Template)

The 4-tier model ladder establishes inductive baselines prior to deep transformer fine-tuning.

> **Note on Research Integrity:** In accordance with our open-source research standards, we do not fabricate benchmark metrics. Evaluators populating real numbers can run `nepsent evaluate` to fill the empirical slots below:

| Tier | Architecture | Pretrained Checkpoint / Features | Macro F1 [95% Bootstrap CI] | Accuracy | Disk Footprint | Inference Latency (ms/sample) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| **Level 0** | Majority Baseline | Empirical Training Prior | `[EMPIRICAL_SLOT: nepsent evaluate]` | `[EMPIRICAL_SLOT]` | Unmeasured | Unmeasured |
| **Level 1** | TF-IDF + Logistic Regression | Word `(1, 2)` + Char-WB `(2, 4)` | `[EMPIRICAL_SLOT: nepsent evaluate]` | `[EMPIRICAL_SLOT]` | Unmeasured | Unmeasured |
| **Level 1** | TF-IDF + Calibrated LinearSVC | Word `(1, 2)` + Char-WB `(2, 4)` | `[EMPIRICAL_SLOT: nepsent evaluate]` | `[EMPIRICAL_SLOT]` | Unmeasured | Unmeasured |
| **Level 2** | Subword FastText Equivalent | Char n-grams `(3, 5)` + SGD | `[EMPIRICAL_SLOT: nepsent evaluate]` | `[EMPIRICAL_SLOT]` | Unmeasured | Unmeasured |
| **Level 3** | Multilingual Transformer | `bert-base-multilingual-cased` | `[EMPIRICAL_SLOT: nepsent evaluate]` | `[EMPIRICAL_SLOT]` | Unmeasured | Unmeasured |
| **Level 3** | Indic Pretrained Transformer | `google/muril-base-cased` | `[EMPIRICAL_SLOT: nepsent evaluate]` | `[EMPIRICAL_SLOT]` | Unmeasured | Unmeasured |
| **Level 4** | Nepali Monolingual Transformer | `Rajan/NepBERTa` | `[EMPIRICAL_SLOT: nepsent evaluate]` | `[EMPIRICAL_SLOT]` | Unmeasured | Unmeasured |

---

## 6. Repository Organization

```
NepSent-Engine/
├── .github/workflows/ci.yml       # Continuous Integration (Python 3.10, 3.11, 3.12)
├── app.py                         # Honest Streamlit demonstration interface
├── CITATION.cff                   # Citation metadata for academic publications
├── CONTRIBUTING.md                # Community contribution guidelines & scientific invariants
├── CODE_OF_CONDUCT.md             # Contributor Covenant v2.1
├── DATASET_CARD.md                # Datasheet for Nepali sentiment dataset
├── MODEL_CARD.md                  # Documentation of 4-tier model ladder
├── LIMITATIONS.md                 # Failure modes, cross-domain shifts & sarcasm challenges
├── ETHICS_STATEMENT.md            # Web collection ethics, PII handling & fair use
├── LICENSE                        # MIT License (Code) + Data redistribution notices
├── requirements.txt               # Pinned dependencies
├── nepali_scraper/                # Core modular Python research package
│   ├── __init__.py                # Package exports
│   ├── config.py                  # Dynamic path resolution & 2.0-ordinal schema
│   ├── processors.py              # Unicode NFC, ZWJ/ZWNJ preservation, length validation
│   ├── collectors.py              # Provenance validation, SHA-256 deduplication, Hindi filter
│   ├── annotation.py              # Double-blind sheet export, unweighted & weighted Cohen's Kappa
│   ├── splitter.py                # Hash-grouped zero-leakage stratified train/val/test splitting
│   ├── cli.py                     # Unified `nepsent` command-line interface
│   ├── train_benchmark.py         # Multi-model training orchestrator & JSON manifest logger
│   ├── models/                    # 4-tier model implementations
│   │   ├── __init__.py
│   │   ├── classical.py           # Majority, TF-IDF LogReg, Calibrated LinearSVC, SubwordTfidfClassifier
│   │   └── transformers_Engine.py # Unified HuggingFace trainer (mBERT, MuRIL, NepBERTa)
│   └── evaluation/                # Statistical evaluation subsystem
│       ├── __init__.py
│       ├── metrics.py             # Point metrics, 2,000-draw bootstrap CIs, McNemar test
│       ├── cross_domain.py        # Leave-One-Domain-Out (LODO) evaluator
│       └── linguistic_analysis.py # Morphological negation, code-mixing & subword fertility
├── docs/                          # Academic documentation & research manuscripts
│   ├── ANNOTATION_GUIDELINES.md   # Publication-grade native speaker annotation handbook
│   ├── RESEARCH_PROTOCOL.md       # Research protocol, hypotheses & benchmark specification
│   └── CODEX_AND_AI_WORKFLOW.md   # AI-assisted research case study & KU student workshop plan
├── tests/                         # Automated tests
│   ├── test_config.py
│   ├── test_processors.py
│   ├── test_annotation_and_splitting.py
│   ├── test_models.py
│   ├── test_evaluation_and_linguistics.py
│   └── test_cli.py
└── legacy_v1_archive/             # Historical audit artifacts (preserved for transparency)
    └── README_LEGACY.md
```

---

## 7. Citation

If you use NepSent-Engine, its data ingestion engine, or its evaluation framework in your research, please cite:

```bibtex
@software{koirala2026nepsent,
  author = {Koirala, Pariksit},
  title = {NepSent-Engine: A Methodologically Rigorous Nepali Sentiment Analysis Research Platform},
  year = {2026},
  url = {https://github.com/koiralapariksit/NepSent-Engine},
  version = {2.0.0}
}
```
