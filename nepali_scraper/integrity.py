"""Shared record, provenance and prediction contracts for schema 2."""
import json
from numbers import Integral
from pathlib import Path

import numpy as np

from .config import LABEL_SCHEMA, LEGACY_SCHEMA_VERSION, SCHEMA_VERSION
from .processors import compute_sentence_hash, normalize_nepali_unicode


def label(value):
    if isinstance(value, str) and value.strip() in {"0", "1", "2"}:
        value = int(value)
    if isinstance(value, bool) or not isinstance(value, Integral) or value not in LABEL_SCHEMA:
        raise ValueError("Expected sentiment label 0, 1 or 2")
    return int(value)


def current_schema(row):
    if row.get("schema_version", SCHEMA_VERSION) != SCHEMA_VERSION:
        raise ValueError("Incompatible label schema. Explicitly migrate legacy records first.")


def identity(row, key="text"):
    text = row.get(key)
    if not isinstance(text, str) or not normalize_nepali_unicode(text):
        raise ValueError("Expected non-empty sentence text")
    actual = compute_sentence_hash(text)
    if row.get("sha256_hash") not in (None, "", actual):
        raise ValueError("Stored sentence hash differs from canonical text")
    return actual


def checked(row, require_label=True):
    current_schema(row)
    result = dict(row, sha256_hash=identity(row), schema_version=SCHEMA_VERSION)
    if require_label or row.get("label") is not None:
        result["label"] = label(row.get("label"))
    return result


def migrate_legacy(row):
    if row.get("schema_version", LEGACY_SCHEMA_VERSION) != LEGACY_SCHEMA_VERSION:
        raise ValueError("Refusing to migrate an already converted or unknown schema")
    target = dict(row, schema_version=SCHEMA_VERSION, migrated_from=LEGACY_SCHEMA_VERSION)
    target.setdefault("text", row.get("sentence"))
    for key in ("label", "annotator_A_label", "annotator_B_label", "adjudicator_override"):
        if row.get(key) is not None:
            target[key] = (0, 2, 1)[label(row[key])]
    return checked(target)


def validate_sheet_entry(lookup, key, row, line):
    current_schema(row)
    if key in lookup:
        raise ValueError(f"Duplicate annotation ID at line {line}: {key}")
    lookup[key] = row


def training_ids(texts):
    return sorted({identity({"text": x}) for x in texts})


def check_holdout(seen, texts):
    if not seen:
        raise ValueError("Missing training provenance. Retrain before evaluation.")
    overlap = set(seen).intersection(training_ids(texts))
    if overlap:
        raise ValueError(f"Evaluation overlaps {len(overlap)} training or validation sentences")


def record_training(metadata, texts, labels):
    if len(texts) != len(labels) or not texts:
        raise ValueError("Training requires non-empty aligned text and labels")
    ids = training_ids(texts)
    targets = [label(y) for y in labels]
    metadata.update(training_hashes=ids, schema_version=SCHEMA_VERSION,
                    normalization="nepali-nfc-v1", class_order=sorted(LABEL_SCHEMA))
    return targets


def new_checkpoint(path):
    folder = Path(path).resolve()
    folder.mkdir(parents=True, exist_ok=True)
    if any(folder.iterdir()):
        raise FileExistsError("Checkpoint directory must be empty. Choose a new path.")
    return folder


def checkpoint_family(folder):
    """Reject stale, incomplete or mixed model families before deserialization."""
    families = {
        "majority": ("majority_model.joblib",),
        "tfidf": ("tfidf_model.joblib",),
        "subword_tfidf": ("subword_model.joblib", "fasttext_model.joblib"),
        "transformer": ("config.json", "training_manifest.json"),
    }
    found = [k for k, names in families.items() if any((folder / n).exists() for n in names)]
    if len(found) != 1:
        raise ValueError("Expected one unambiguous checkpoint family")
    family = found[0]
    manifest = "training_manifest.json" if family == "transformer" else "metadata.json"
    if family == "transformer" and (folder / "metadata.json").exists():
        raise ValueError("Mixed checkpoint manifests")
    data = json.loads((folder / manifest).read_text(encoding="utf-8"))
    current_schema(data)
    if data.get("class_order", sorted(LABEL_SCHEMA)) != sorted(LABEL_SCHEMA):
        raise ValueError("Checkpoint class order mismatch")
    prefixes = {"majority": ("MajorityBaselineClassifier",),
                "tfidf": ("TfidfLinearModel",),
                "subword_tfidf": ("SubwordTfidfClassifier", "SubwordFastTextClassifier")}
    if family in prefixes and not data.get("model_type", "").startswith(prefixes[family]):
        raise ValueError("Checkpoint weights and metadata disagree")
    return family


def aligned_probabilities(pipeline, texts):
    result = np.zeros((len(texts), len(LABEL_SCHEMA)))
    result[:, [label(c) for c in pipeline.classes_]] = pipeline.predict_proba(texts)
    return result


def calibration(model, family):
    if family == "majority":
        return False, "Empirical training class prior"
    if family == "transformer":
        return False, "Uncalibrated softmax score"
    from sklearn.calibration import CalibratedClassifierCV
    estimator = model.pipeline.steps[-1][1]
    if isinstance(estimator, CalibratedClassifierCV):
        return True, f"Cross-validated calibration ({estimator.method})"
    if not hasattr(estimator, "predict_proba"):
        return False, "Uncalibrated decision score"
    return False, "Model probability without post-hoc calibration"
