"""Run from repo root with Python 3.12 and the versions in demo.yml."""
import csv
import hashlib
import io
import json
import re
import runpy
import urllib.request
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split

REV = "077a05bae91e99012b8d96b8da02dda83bab4a91"
SOURCE = "https://huggingface.co/datasets/Sagar32/NepaliDevanagariSentimentAnalysis"
DIGEST = "f7a8525ff41ffa12e8b8155822ce8e42a69f307ee5762553d18d5fa18e0db397"
NAMES = ["negative", "neutral", "positive"]
normalize = runpy.run_path("nepali_scraper/processors.py")["normalize_nepali_unicode"]


def words(text):
    return " ".join(re.findall(r"[\u0900-\u097f]+", normalize(text)))


def corpus():
    url = f"{SOURCE}/resolve/{REV}/Nepali%20Devanagari%20Sentiment%20Dataset.csv"
    with urllib.request.urlopen(url, timeout=120) as response:
        data = response.read(25_000_000)
    if hashlib.sha256(data).hexdigest() != DIGEST:
        raise ValueError("Dataset checksum mismatch")
    reader = csv.DictReader(io.StringIO(data.decode("utf-8-sig"), newline=""))
    keys = {k.strip().lower(): k for k in reader.fieldnames}
    labels = {str(i): i for i in range(3)}
    labels.update({name: i for i, name in enumerate(NAMES)})
    grouped = {}
    count = 0
    for row in reader:
        count += 1
        text = words(row[keys["text"]])
        tag = row[keys["label"]].strip().lower()
        if tag not in labels:
            raise ValueError("Unrecognized sentiment label")
        if text:
            grouped.setdefault(text, set()).add(labels[tag])
    pairs = sorted((x, next(iter(y))) for x, y in grouped.items() if len(y) == 1)
    return count, pairs


def macro_f1_interval(matrix: np.ndarray) -> dict[str, float | int]:
    """Bootstrap held-out (label, prediction) pairs with the model fixed."""
    n = int(matrix.sum())
    if n == 0:
        raise ValueError("Cannot bootstrap an empty test set")
    seed, resamples = 42, 2000
    rng = np.random.default_rng(seed)
    # Drawing cell counts is equivalent to sampling n pairs with replacement.
    # Each replicate only needs a 3x3 matrix, regardless of the corpus size.
    draws = rng.multinomial(n, matrix.ravel() / n, size=resamples)
    counts = draws.reshape(resamples, *matrix.shape)
    tp = counts.diagonal(axis1=1, axis2=2)
    denominator = counts.sum(axis=1) + counts.sum(axis=2)
    f1 = np.divide(2 * tp, denominator, out=np.zeros_like(tp, dtype=float),
                   where=denominator != 0)
    lower, upper = np.percentile(f1.mean(axis=1), [2.5, 97.5])
    return {"level": 0.95, "lower": float(lower), "upper": float(upper),
            "seed": seed, "resamples": resamples}


def scores(y, pred):
    labels = [0, 1, 2]
    matrix = confusion_matrix(y, pred, labels=labels)
    return {"accuracy": accuracy_score(y, pred),
            "macro_f1": f1_score(y, pred, labels=labels, average="macro", zero_division=0),
            "macro_f1_ci": macro_f1_interval(matrix),
            "confusion": matrix.tolist()}


def main():
    count, pairs = corpus()
    texts, labels = zip(*pairs)
    train, test, y, gold = train_test_split(
        texts, labels, test_size=0.2, stratify=labels, random_state=42)
    if set(train) & set(test) or min(np.bincount(gold)) < 80:
        raise ValueError("Invalid partition")
    vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4),
                                 min_df=20, max_features=12000, lowercase=False)
    matrix = vectorizer.fit_transform(train)
    model = LogisticRegression(class_weight="balanced", max_iter=600, random_state=42)
    model.fit(matrix, y)
    if max(model.n_iter_) >= model.max_iter:
        raise RuntimeError("Model failed to converge")
    pred = model.predict(vectorizer.transform(test))
    report = dict(source=SOURCE, revision=REV, sha256=DIGEST, raw=count,
                  train=len(y), test=len(gold), classes=NAMES,
                  support=np.bincount(gold).tolist(),
                  majority=scores(gold, [int(np.argmax(np.bincount(y)))] * len(gold)),
                  model=scores(gold, pred))
    print(json.dumps(report, indent=2))
    features = {gram: [float(vectorizer.idf_[i]), *model.coef_[:, i].tolist()]
                for gram, i in vectorizer.vocabulary_.items()}
    samples = [words(x) for x in ("यो सेवा धेरै राम्रो छ।", "काम भएन।", "आज बैठक छ।")]
    checks = model.decision_function(vectorizer.transform(samples)).tolist()
    out = Path("public")
    out.mkdir(exist_ok=True)
    (out / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (out / "model.json").write_text(json.dumps(dict(features=features,
        bias=model.intercept_.tolist(), samples=samples, checks=checks),
        ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
