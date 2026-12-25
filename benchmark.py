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


def scores(y, pred):
    return {"accuracy": accuracy_score(y, pred),
            "macro_f1": f1_score(y, pred, average="macro"),
            "confusion": confusion_matrix(y, pred, labels=[0, 1, 2]).tolist()}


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
