# NepSent-Engine

[![PyPI version](https://img.shields.io/pypi/v/nepsent-engine)](https://pypi.org/project/nepsent-engine/)
[![Pytest CI](https://github.com/koiralapariksit/NepSent-Engine/actions/workflows/ci.yml/badge.svg)](https://github.com/koiralapariksit/NepSent-Engine/actions/workflows/ci.yml)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%20%7C%203.12-blue)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Schema: 2.0-Ordinal](https://img.shields.io/badge/Schema-2.0--ordinal-green)](nepali_scraper/config.py)

NepSent-Engine provides Nepali Unicode normalization, annotation agreement, grouped data splitting, and sentiment model evaluation.

[Try the Nepali sentiment demo](https://koiralapariksit.github.io/NepSent-Engine/) · [Review held-out metrics](https://koiralapariksit.github.io/NepSent-Engine/metrics.json) · [Report a reproducible issue](https://github.com/koiralapariksit/NepSent-Engine/issues)

### Install from PyPI

Install in a fresh Python 3.11 or 3.12 virtual environment.

```sh
python -m pip install "nepsent-engine==2.1.0"
nepsent --help
```

Paste this into Python to train a tiny classifier in memory. It needs no external files or pretrained weights.

```python
from nepali_scraper.models import TfidfLinearModel

texts = ["सेवा खराब छ", "आज बैठक छ", "सेवा राम्रो छ"]
model = TfidfLinearModel().fit(texts, [0, 1, 2])
names = ["negative", "neutral", "positive"]
print(names[model.predict(["सेवा राम्रो छ"])[0]])
```

This checks the installation by reusing one training sentence. It cannot measure accuracy. The [browser demo](https://koiralapariksit.github.io/NepSent-Engine/) runs a separate trained model.

For transformer training, install `python -m pip install "nepsent-engine[transformers]==2.1.0"`. The local Streamlit app also needs a checkout and a trained checkpoint. From the checkout, run `python -m pip install ".[demo]"`.

### Reproduce the browser benchmark

In a separate Python 3.12 environment at the repository root, run the following. The script downloads a pinned CSV from [Sagar32](https://huggingface.co/datasets/Sagar32/NepaliDevanagariSentimentAnalysis) and checks its SHA-256 digest. It exports aggregate metrics and browser weights into `public/`. Keep generated files out of commits.

```sh
python -m pip install numpy==2.3.5 scipy==1.17.0 scikit-learn==1.8.0 joblib==1.5.3 threadpoolctl==3.6.0
python benchmark.py
```

The demo uses character TF-IDF and class-balanced logistic regression. It keeps Devanagari word runs, groups identical inputs, drops conflicting labels, and uses an 80/20 stratified split with seed 42. Features are fitted on the training split only. The metrics include a majority baseline, class supports and confusion matrices in negative, neutral, positive order. The dataset's annotation process is unverified and similar texts may cross partitions. These results apply only to this demo. The separate Streamlit app requires a trained checkpoint.

### First contributions

Choose one task. Check [open issues](https://github.com/koiralapariksit/NepSent-Engine/issues) first to avoid duplicating work.

| Task | What to submit | How to check it |
| --- | --- | --- |
| Test Nepali negation | In [issue #4](https://github.com/koiralapariksit/NepSent-Engine/issues/4), share two original sentences that differ only in negation. Include expected labels, actual labels and the text the demo retained. | Run both in the demo. Explain any disagreement, including cases where both labels stayed the same. |
| Verify installation | Report the OS, Python version, package version, commands and output from the quickstart above. Remove usernames and private paths. | Start in an empty virtual environment outside the repository. Confirm the CLI opens and the Python example prints a label. |
| Test normalization | Add a regression test in `tests/test_processors.py` for a Nepali spelling or spacing case that existing tests miss. Include the expected string and a short explanation. | Run `python -m pytest tests/test_processors.py` and include the result in your pull request. |

Read [CONTRIBUTING.md](CONTRIBUTING.md) before submitting code. Only share text you have permission to publish.

**Project Lead & Maintainer:** Parikshit Koirala (`koiralapariksit/NepSent-Engine`)  
**Software Engineering Assistance:** Antigravity and OpenAI Codex  
**Research protocol:** Empirical research hypotheses and protocol are detailed in [`docs/RESEARCH_PROTOCOL.md`](docs/RESEARCH_PROTOCOL.md).

---

## 1. Which workflow should I use?

| Goal | Entry point | What it uses |
| --- | --- | --- |
| Explore sentiment | [Browser demo](https://koiralapariksit.github.io/NepSent-Engine/) | A separate character model with published weights and metrics |
| Train or evaluate | `nepsent` | Your labeled text, split files and trusted checkpoints |
| Inspect a local model | `streamlit run app.py` | Checkpoints created under `checkpoints/` |
| Check the evidence | [Dataset card](DATASET_CARD.md) and [model card](MODEL_CARD.md) | Provenance, limitations and evaluation scope |

The browser deployment does not install a pretrained Python checkpoint. Use a new directory for each model. Only load checkpoints you trust. Checkpoint metadata includes normalized training sentence hashes. Treat those hashes as sensitive for private corpora and avoid distributing the metadata without review.

## 2. Contributor setup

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
python -m pip install -e .
python -m pytest -v
```

The final pytest summary shows the results for your checkout. To list the tests without running them, use `python -m pytest --collect-only -q`.

---

## 3. Run a functional check

Run from a fresh checkout after installation. The nine original records in `examples/smoke.jsonl` are test fixtures. They exercise the pipeline and cannot establish model performance. Use fresh output paths when repeating the commands.

```sh
nepsent ingest --input examples/smoke.jsonl --output scratch/clean.jsonl
nepsent split --input scratch/clean.jsonl --output-dir scratch/splits
nepsent train --data-dir scratch/splits --model tfidf_logreg --output-dir checkpoints/example
nepsent predict --checkpoint checkpoints/example --text "सेवा राम्रो छ।"
nepsent evaluate --checkpoint checkpoints/example --test-file scratch/splits/test.jsonl --n-resamples 10 --output-report scratch/check.json
```

For research, use a reviewed dataset with an independent test set. Input rows use `text`, `domain` and a numeric `label`. Record the source and license accurately. Only train with labeled rows. For annotation agreement supply two independently completed sheets with matching unique IDs to `nepsent iaa --file1 A.jsonl --file2 B.jsonl`.

### Upgrading to 2.1

- Schema `2.0-ordinal` means 0 negative, 1 neutral and 2 positive. Existing unversioned current-format inputs retain that convention. Check their origin before use. Explicitly tagged legacy rows fail validation.
- Legacy nominal labels 1 and 2 have the opposite meaning. For a **confirmed v1** file, preview with `nepsent migrate-legacy --from-schema 1.0-nominal --input old.jsonl`. Append `--output converted.jsonl` to write a new file. This conversion does not establish provenance or resolve conflicting annotations.
- The splitter checks supplied hashes against normalized text and writes unresolved duplicate groups to `conflicts.jsonl`. Labeled ingestion rejects conflicting duplicate labels. Review conflicts upstream before retrying.
- Old checkpoints without training identities cannot establish test independence. Retrain in a fresh directory for evaluation. The check covers identical normalized text. Paraphrases and shared sources require additional review.
- Macro F1 includes all three labels, with zero for an absent and unpredicted class. Inspect per-class support. Constant annotation agreement has undefined kappa and is represented by JSON null.
- The `fasttext` option is a legacy alias for character TF-IDF and logistic regression. Prefer `subword_tfidf`.

## 4. Local Streamlit interface

After the functional check and demo installation, run `streamlit run app.py`. The interface reports the fitted estimator's score type. Only the calibrated SVM path uses cross-validated sigmoid calibration. The fallback for insufficient class support uses uncalibrated decision scores.

## 5. Model Benchmark Ladder (Empirical Results Template)

The 4-tier model ladder establishes inductive baselines prior to deep transformer fine-tuning.

> **Note on Research Integrity:** In accordance with our open-source research standards, we do not fabricate benchmark metrics. Evaluators populating real numbers can run `nepsent evaluate` to fill the empirical slots below:

| Tier | Architecture | Pretrained Checkpoint / Features | Macro F1 [95% Bootstrap CI] | Accuracy | Disk Footprint | Inference Latency (ms/sample) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| **Level 0** | Majority Baseline | Empirical Training Prior | `[EMPIRICAL_SLOT: nepsent evaluate]` | `[EMPIRICAL_SLOT]` | Unmeasured | Unmeasured |
| **Level 1** | TF-IDF + Logistic Regression | Word `(1, 2)` + Char-WB `(2, 4)` | `[EMPIRICAL_SLOT: nepsent evaluate]` | `[EMPIRICAL_SLOT]` | Unmeasured | Unmeasured |
| **Level 1** | TF-IDF + Calibrated LinearSVC | Word `(1, 2)` + Char-WB `(2, 4)` | `[EMPIRICAL_SLOT: nepsent evaluate]` | `[EMPIRICAL_SLOT]` | Unmeasured | Unmeasured |
| **Level 2** | Subword TF-IDF | Char n-grams `(3, 6)` + logistic regression | `[EMPIRICAL_SLOT: nepsent evaluate]` | `[EMPIRICAL_SLOT]` | Unmeasured | Unmeasured |
| **Level 3** | Multilingual Transformer | `bert-base-multilingual-cased` | `[EMPIRICAL_SLOT: nepsent evaluate]` | `[EMPIRICAL_SLOT]` | Unmeasured | Unmeasured |
| **Level 3** | Indic Pretrained Transformer | `google/muril-base-cased` | `[EMPIRICAL_SLOT: nepsent evaluate]` | `[EMPIRICAL_SLOT]` | Unmeasured | Unmeasured |
| **Level 4** | Nepali Monolingual Transformer | `Rajan/NepBERTa` | `[EMPIRICAL_SLOT: nepsent evaluate]` | `[EMPIRICAL_SLOT]` | Unmeasured | Unmeasured |

---

## 6. Repository Organization

```
NepSent-Engine/
├── .github/workflows/ci.yml       # Continuous Integration (Python 3.11, 3.12)
├── app.py                         # Honest Streamlit demonstration interface
├── CITATION.cff                   # Citation metadata for academic publications
├── CONTRIBUTING.md                # Community contribution guidelines & scientific invariants
├── CODE_OF_CONDUCT.md             # Contributor Covenant v2.1
├── DATASET_CARD.md                # Datasheet for Nepali sentiment dataset
├── MODEL_CARD.md                  # Documentation of 4-tier model ladder
├── LIMITATIONS.md                 # Failure modes, cross-domain shifts & sarcasm challenges
├── ETHICS_STATEMENT.md            # Web collection ethics, PII handling & fair use
├── LICENSE                        # MIT License (Code) + Data redistribution notices
├── requirements.txt               # Development dependencies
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
  version = {2.1.0}
}
```
