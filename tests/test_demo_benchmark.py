"""The public demo must report uncertainty over all three sentiment classes."""
import json

import numpy as np
import pytest
from sklearn.metrics import f1_score

from benchmark import scores


def test_demo_bootstrap_matches_resampled_confusion_counts() -> None:
    gold = [0, 0, 0, 1, 2, 2]
    pred = [0, 1, 1, 0, 2, 2]
    report = scores(gold, pred)
    interval = report["macro_f1_ci"]
    assert interval["resamples"] == 2000
    assert interval["level"] == 0.95
    assert scores(gold, pred) == report
    assert json.loads(json.dumps(report)) == report

    # Replay the draws as explicit labels and score them with scikit-learn.
    rng = np.random.default_rng(interval["seed"])
    draws = rng.multinomial(6, np.array([1, 2, 0, 1, 0, 0, 0, 0, 2]) / 6, size=2000)
    values = []
    for counts, frequency in zip(*np.unique(draws, axis=0, return_counts=True)):
        actual, predicted = divmod(np.repeat(np.arange(9), counts), 3)
        value = f1_score(actual, predicted, labels=[0, 1, 2],
                         average="macro", zero_division=0)
        values.extend([value] * frequency)
    assert [interval["lower"], interval["upper"]] == pytest.approx(
        np.percentile(values, [2.5, 97.5])
    )


def test_demo_bootstrap_keeps_absent_classes_and_handles_constant_prediction() -> None:
    result = scores([0, 0, 0], [0, 0, 0])
    assert result["macro_f1"] == pytest.approx(1 / 3)
    assert result["macro_f1_ci"]["lower"] == pytest.approx(1 / 3)
    assert result["macro_f1_ci"]["upper"] == pytest.approx(1 / 3)
    assert result["accuracy"] == 1.0
