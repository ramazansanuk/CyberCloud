"""Ramazan'ın CV kayıtlarını yeniden hesaplayınca dosyalar aynı kalmalı."""

from copy import deepcopy
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
import unittest

from src.ramazan_cv import check_cv_sources, verify_cv_record

RESULTS = Path(__file__).resolve().parents[1] / "results"


class CVRecordTest(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.results = Path(folder.name)
        (self.results / "cv").mkdir()
        for filename in ("cv/baseline_dummy.json", "cv/dt.json", "cv/knn.json", "cv/hgb.json",
                         "cv/adaboost.json", "ramazan_cv_selection.json", "ramazan_cv_analysis.json"):
            shutil.copyfile(RESULTS / filename, self.results / filename)
        self.path = self.results / "cv/dt.json"
        self.original = self.path.read_bytes()
        self.record = json.loads(self.original)

    def test_six_records_and_variable_durations(self):
        check_cv_sources(self.results)
        for path in self.results.rglob("*.json"):
            if path.name == "baseline_dummy.json":
                continue
            before = path.read_bytes()
            new = json.loads(before)
            if "variants" in new:
                for result in [new, *new["variants"].values()]:
                    result["mean_fit_seconds"] += 1
                    for fold in result["fold_diagnostics"]:
                        fold["fit_seconds"] += 1
            verify_cv_record(path, new)
            self.assertEqual(path.read_bytes(), before)

    def test_changed_decision_fold_or_variant_is_rejected(self):
        for field, change in (
            ("threshold", lambda d: d.update(threshold=d["threshold"] + 1e-10)),
            ("selected_columns", lambda d: d["params"]["feature_selection"]["selected_columns"].reverse()),
            ("max_depth", lambda d: d["params"].update(max_depth=77)),
            ("pr_auc", lambda d: d["variants"]["sirali"]["per_fold"][0].update(pr_auc=0)),
            ("fp", lambda d: d["fold_diagnostics"][0]["counts"].update(fp=12345)),
            ("split_sha256", lambda d: d.pop("split_sha256")),
            ("per_fold", lambda d: d["per_fold"].pop()),
        ):
            new = deepcopy(self.record)
            change(new)
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, field):
                verify_cv_record(self.path, new)
            self.assertEqual(self.path.read_bytes(), self.original)

    def test_duration_must_exist_and_be_valid(self):
        for value in (-1, True, None, float("nan"), float("inf")):
            with self.subTest(value=value), self.assertRaises(ValueError):
                verify_cv_record(self.path, {**self.record, "mean_fit_seconds": value})
        self.record.pop("mean_fit_seconds")
        with self.assertRaisesRegex(ValueError, "mean_fit_seconds"):
            verify_cv_record(self.path, self.record)

    def test_missing_or_invalid_file_is_not_recreated(self):
        self.path.unlink()
        with self.assertRaises(FileNotFoundError):
            check_cv_sources(self.results)
        with self.assertRaises(FileNotFoundError):
            verify_cv_record(self.path, self.record)
        self.assertFalse(self.path.exists())
        self.path.write_bytes(b"{")
        with self.assertRaisesRegex(ValueError, "dt.json"):
            verify_cv_record(self.path, self.record)
        self.assertEqual(self.path.read_bytes(), b"{")

    def test_source_or_selection_change_is_detected_before_training(self):
        for path in (self.path, self.results / "ramazan_cv_selection.json"):
            before = path.read_bytes()
            path.write_bytes(before + b" ")
            with self.subTest(file=path.name), self.assertRaisesRegex(ValueError, "ramazan_cv"):
                check_cv_sources(self.results)
            self.assertEqual(path.read_bytes(), before + b" ")
            path.write_bytes(before)

    def test_saved_analysis_is_also_checked(self):
        path = self.results / "ramazan_cv_analysis.json"
        before = path.read_bytes()
        new = json.loads(before)
        new["errors"]["confusion_matrix"][0][0] += 1
        with self.assertRaisesRegex(ValueError, "confusion_matrix"):
            verify_cv_record(path, new)
        self.assertEqual(path.read_bytes(), before)
