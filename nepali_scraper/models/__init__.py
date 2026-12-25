"""
Model Benchmarking Ladder for NepSent-Engine.

Provides:
- Level 0: MajorityBaselineClassifier (trivial baseline)
- Level 1: TfidfLinearModel (LogisticRegression & Calibrated LinearSVC)
- Level 2: SubwordFastTextClassifier (Subword n-gram fastText equivalent)
- Level 3 & 4: TransformerSentimentTrainer (mBERT, MuRIL, NepBERTa)
"""

from .classical import (
    MajorityBaselineClassifier,
    TfidfLinearModel,
    SubwordTfidfClassifier,
    SubwordFastTextClassifier,
)


def __getattr__(name):
    if name != "TransformerSentimentTrainer":
        raise AttributeError(name)
    try:
        from .transformers_Engine import TransformerSentimentTrainer
    except ModuleNotFoundError as exc:
        if exc.name not in {"transformers", "torch", "tokenizers"}:
            raise
        raise ImportError("Install nepsent-engine[transformers] for transformer models") from exc
    return TransformerSentimentTrainer


__all__ = [
    "MajorityBaselineClassifier",
    "TfidfLinearModel",
    "SubwordTfidfClassifier",
    "SubwordFastTextClassifier",
    "TransformerSentimentTrainer",
]
