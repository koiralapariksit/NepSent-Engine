"""Regression tests for the research workflow. All records are temporary fixtures."""
import json
import os
import subprocess
import sys
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from sklearn.metrics import f1_score

from nepali_scraper import cli
from nepali_scraper.annotation import adjudicate_annotations, compute_iaa
from nepali_scraper.collectors import DatasetIngestor
from nepali_scraper.evaluation.cross_domain import run_lodo_evaluation
from nepali_scraper.evaluation.metrics import bootstrap_confidence_intervals, compute_classification_metrics
from nepali_scraper.integrity import calibration, label, migrate_legacy
from nepali_scraper.models.classical import MajorityBaselineClassifier, TfidfLinearModel
from nepali_scraper.splitter import hash_grouped_stratified_split as split
from nepali_scraper.train_benchmark import run_benchmark


def record(i, target=0):
    return dict(id=str(i), text=f"आजको समाचार नम्बर {i}", label=target, domain="news")


def write_rows(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


class ResearchIntegrity(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.ck = self.root / "checkpoint"
        self.x = ["सेवा खराब छ", "आज बैठक छ", "सेवा राम्रो छ"]
        self.y = [0, 1, 2]

    def command(self, *args):
        parsed = cli.build_parser().parse_args(list(map(str, args)))
        with redirect_stdout(StringIO()):
            return getattr(cli, "handle_" + parsed.subcommand.replace("-legacy", ""))(parsed)

    def test_checkpoint_reuse_and_mixed_weights(self):
        first = MajorityBaselineClassifier().fit(self.x, self.y)
        second = TfidfLinearModel().fit(self.x, self.y)
        first.save(self.ck)
        with self.assertRaises(FileExistsError):
            second.save(self.ck)
        fresh = self.root / "new"
        second.save(fresh)
        with self.assertRaises(FileExistsError):
            first.save(fresh)
        self.assertEqual(cli.load_trained_model(fresh)[1], "tfidf")
        (fresh / "majority_model.joblib").touch()
        with self.assertRaises(ValueError):
            cli.load_trained_model(fresh)

    def test_incomplete_and_mismatched_checkpoint(self):
        TfidfLinearModel().fit(self.x, self.y).save(self.ck)
        meta = self.ck / "metadata.json"
        meta.write_text('{"model_type":"MajorityBaselineClassifier"}')
        with self.assertRaises(ValueError):
            cli.load_trained_model(self.ck)
        meta.unlink()
        with self.assertRaises(FileNotFoundError):
            cli.load_trained_model(self.ck)

    def test_cli_evaluation_rejects_training_and_missing_provenance(self):
        train = self.root / "train.jsonl"
        write_rows(train, [record(i, i % 3) for i in range(6)])
        self.command("train", "--model", "majority", "--data-dir", self.root, "--output-dir", self.ck)
        args = ("evaluate", "--test-file", train, "--checkpoint", self.ck, "--n-resamples", 3)
        with self.assertRaisesRegex(ValueError, "overlap"):
            self.command(*args)
        write_rows(train, [record(i, i % 3) for i in range(6, 12)])
        self.assertEqual(self.command(*args), 0)
        meta = self.ck / "metadata.json"
        content = json.loads(meta.read_text())
        del content["training_hashes"]
        meta.write_text(json.dumps(content))
        with self.assertRaisesRegex(ValueError, "provenance"):
            self.command(*args)

    def test_secondary_benchmark_also_rejects_overlap(self):
        for name in ("train", "test"):
            write_rows(self.root / (name + ".jsonl"), [record(1)])
        with self.assertRaisesRegex(ValueError, "overlap"):
            run_benchmark(self.root, output_dir=self.ck, runs_dir=self.root / "runs")

    def test_hash_mismatch_at_boundaries(self):
        bad = record(1, 1) | {"sha256_hash": "0" * 64}
        for op in [lambda: split([bad]), lambda: DatasetIngestor().ingest_records([bad]),
                   lambda: run_lodo_evaluation([bad, record(2) | {"domain": "other"}],
                                               MajorityBaselineClassifier)]:
            with self.assertRaisesRegex(ValueError, "hash"):
                op()

    def test_schema_and_label_validation(self):
        for value in (False, 1.5, 9, -1, "2.0", "x", None):
            with self.subTest(value=value), self.assertRaises(ValueError):
                label(value)
        self.assertEqual(label("0"), 0)
        for schema in ("1.0-nominal", "unknown"):
            with self.assertRaises(ValueError):
                DatasetIngestor().ingest_records([record(1) | {"schema_version": schema}])

    def test_migration_requires_opt_in_and_does_not_overwrite(self):
        old, new = self.root / "v1", self.root / "v2"
        write_rows(old, [{"sentence": t, "label": i} for i, t in enumerate(self.x)])
        original = old.read_bytes()
        args = ("migrate-legacy", "--from-schema", "1.0-nominal", "--input", old)
        self.command(*args)
        self.assertFalse(new.exists())
        self.command(*args, "--output", new)
        self.assertEqual(old.read_bytes(), original)
        rows = [json.loads(line) for line in new.read_text().splitlines()]
        self.assertEqual([r["label"] for r in rows], [0, 2, 1])
        with self.assertRaises(ValueError):
            migrate_legacy(rows[1])
        with self.assertRaises(FileExistsError):
            self.command(*args, "--output", old)

    def test_annotations_reject_duplicate_and_invalid_override(self):
        a, b = self.root / "a", self.root / "b"
        write_rows(a, [record(1), record(1, 2)])
        write_rows(b, [record(1, 2)])
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            adjudicate_annotations(a, b)
        write_rows(a, [record(1)])
        with self.assertRaises(ValueError):
            adjudicate_annotations(a, b, {"1": 9})
        result = compute_iaa([1, 1], [1, 1])
        self.assertEqual(result["observed_agreement"], 1)
        self.assertIsNone(result["cohen_kappa_unweighted"])

    def test_conflicts_and_adjudication_are_order_independent(self):
        a, b = record(1), record(1, 2)
        with self.assertRaisesRegex(ValueError, "Conflicting"):
            DatasetIngestor().ingest_records([a, b])
        self.assertEqual(len(split([a, b])["conflicts"]), 2)
        chosen = b | {"adjudication_status": "ADJUDICATED"}
        for rows in ([a, chosen], [chosen, a]):
            self.assertEqual(split(rows)["train"][0]["label"], 2)
        self.assertEqual(len(split([a | {"is_adjudicated": True}, chosen])["conflicts"]), 2)

    def test_partition_constraints(self):
        rows = [record(i) for i in range(25)]
        self.assertEqual(split(rows), split(rows[::-1]))
        self.assertEqual(split(rows[:2], 1, 0, 0)["test"], [])
        self.assertTrue(any("only 0" in w for w in split(rows)["metadata"]["warnings"]))
        for bad in [(1.1, -.1, 0), (float("nan"), 0, 1)]:
            with self.assertRaises(ValueError):
                split(rows, *bad)

    def test_process_seed_independence(self):
        program = """
from nepali_scraper.splitter import hash_grouped_stratified_split as split
r = split([dict(text=str(i), label=i%3) for i in range(60)])
print([row['text'] for row in r['train']])
"""
        runs = [subprocess.check_output([sys.executable, "-c", program],
                                        env=dict(os.environ, PYTHONHASHSEED=str(i)))
                for i in (1, 2)]
        self.assertEqual(*runs)

    def test_empty_fold_is_excluded(self):
        r = run_lodo_evaluation([record(1), record(1) | {"domain": "reviews"}],
                                MajorityBaselineClassifier)
        self.assertIsNone(r["mean_lodo_macro_f1"])
        self.assertTrue(all(f["status"] == "skipped" for f in r["per_domain_results"].values()))

    def test_absent_class_and_calibration(self):
        for missing in self.y:
            targets = [k for k in self.y if k != missing]
            model = TfidfLinearModel().fit([self.x[i] for i in targets], targets)
            p = model.predict_proba(self.x)
            np.testing.assert_allclose(p.sum(axis=1), 1)
            np.testing.assert_array_equal(p[:, missing], 0)
            self.assertFalse(calibration(model, "tfidf")[0])
        svc = TfidfLinearModel("linear_svc").fit(self.x, self.y)
        self.assertFalse(calibration(svc, "tfidf")[0])
        calibrated = TfidfLinearModel("linear_svc").fit(self.x * 3, self.y * 3)
        self.assertTrue(calibration(calibrated, "tfidf")[0])

    def test_fit_and_inference_share_normalization(self):
        noisy = ["सेवा  खरा\u200bब छ", *self.x[1:]]
        a = TfidfLinearModel().fit(noisy, self.y)
        b = TfidfLinearModel().fit(self.x, self.y)
        np.testing.assert_allclose(a.predict_proba(self.x), b.predict_proba(noisy))

    def test_empty_prediction_file(self):
        empty = self.root / "empty.txt"
        empty.touch()
        MajorityBaselineClassifier().fit(self.x, self.y).save(self.ck)
        with self.assertRaisesRegex(ValueError, "non-empty"):
            self.command("predict", "--checkpoint", self.ck, "--input", empty)

    def test_fixed_label_bootstrap(self):
        y = np.array([0, 0, 2, 2])
        self.assertEqual(compute_classification_metrics(y, y)["macro_f1"], .6667)
        rng = np.random.default_rng(13)
        scores = []
        for _ in range(30):
            sample = rng.choice(y, size=4, replace=True)
            scores.append(f1_score(sample, sample, labels=[0, 1, 2], average="macro", zero_division=0))
        expected = np.percentile(scores, [2.5, 97.5]).round(4)
        result = bootstrap_confidence_intervals(y, y, seed=13, n_resamples=30)["macro_f1"]
        np.testing.assert_allclose([result["ci_lower"], result["ci_upper"]], expected)

    def test_documented_smoke_example(self):
        source = Path(__file__).resolve().parents[1] / "examples" / "smoke.jsonl"
        clean = self.root / "clean.jsonl"
        self.assertEqual(self.command("ingest", "--input", source, "--output", clean), 0)
        self.assertEqual(len(clean.read_text().splitlines()), 9)
        self.command("split", "--input", clean, "--output-dir", self.root)
        self.assertTrue((self.root / "conflicts.jsonl").exists())
        self.command("train", "--data-dir", self.root, "--model", "tfidf_logreg",
                     "--output-dir", self.ck)
        self.command("predict", "--checkpoint", self.ck, "--text", self.x[2])
        self.command("evaluate", "--checkpoint", self.ck,
                     "--test-file", self.root / "test.jsonl", "--n-resamples", 10)
