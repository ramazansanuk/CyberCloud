"""Ramazan'ın kayıt korumaları. Yalnızca geçici dizin ve yapay sonuçlar kullanılır."""

import json
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path
from unittest.mock import Mock

import numpy as np

from src.ramazan_final import CODES, group_summary, record_once, verify_frozen_cv


def example():
    # Yapay bir örnekte her model bütün kayıtları normal saysın.
    def metrics(rate):
        return dict(pr_auc=rate, f1=0, precision=0, recall=0, accuracy=1 - rate)

    config = {"veri_sha256": "a" * 64, "ayrim_sha256": "b" * 64,
              "esikler": {k: 0.5 for k in CODES if k != "kukla"}, "ayarlar": {"dt": {"max_depth": 2}}}
    result = {
        "test_satir": 8843, "test_pozitif_orani": 111 / 8843, "gorulmus_orani": 8000 / 8843,
        "gorulmus_satir": 8000, "gorulmemis_satir": 843,
        "gorulmus_pozitif_orani": 100 / 8000, "gorulmemis_pozitif_orani": 11 / 843,
        "modeller": {
            k: {"esik": 0.5, "egitim_suresi_sn": 0.1, "tum": metrics(111 / 8843),
                "gorulmus": metrics(100 / 8000), "gorulmemis": metrics(11 / 843),
                "karisiklik_matrisi": [[8732, 0], [111, 0]]}
            for k in CODES
        },
    }
    return config, result


class RamazanRecordTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        self.path = self.folder / "ramazan.json"
        self.config, self.result = example()
        self.measure = Mock(return_value=self.result)

    def run_record(self):
        return record_once(self.folder, self.config, self.measure)

    def test_team_layout_and_dummy_threshold(self):
        self.run_record()
        saved = json.loads(self.path.read_bytes())
        self.assertNotIn("alt_gruplar", saved)
        self.assertEqual(saved["modeller"]["kukla"]["esik"], 0.5)
        self.assertEqual(set(saved["yapilandirma"]["esikler"]), {"dt", "knn", "hgb", "adaboost"})
        self.assertEqual(saved["gorulmus_satir"] + saved["gorulmemis_satir"], saved["test_satir"])

    def test_group_summary_uses_flat_fields_and_null_for_empty_group(self):
        labels = np.array([1, 0, 0])
        seen = np.array([True, False, False])
        fields = group_summary(labels, {"gorulmus": seen, "gorulmemis": ~seen})
        self.assertEqual(fields, {"gorulmus_satir": 1, "gorulmemis_satir": 2,
                                  "gorulmus_pozitif_orani": 1.0, "gorulmemis_pozitif_orani": 0.0})
        seen[:] = True
        fields = group_summary(labels, {"gorulmus": seen, "gorulmemis": ~seen})
        self.assertIsNone(fields["gorulmemis_pozitif_orani"])
        self.assertEqual(fields["gorulmemis_satir"], 0)

    def test_dummy_is_not_an_adjustable_threshold(self):
        self.config["esikler"]["kukla"] = 0.5
        with self.assertRaises(ValueError):
            self.run_record()
        self.assertFalse(self.path.exists())

    def test_dummy_row_must_use_half(self):
        self.result["modeller"]["kukla"]["esik"] = 0.6
        with self.assertRaises(ValueError):
            self.run_record()

    def test_group_fields_required_and_consistent(self):
        original = self.run_record()
        for field in ("gorulmus_satir", "gorulmemis_satir", "gorulmus_pozitif_orani",
                      "gorulmemis_pozitif_orani"):
            for missing in (True, False):
                altered = deepcopy(original)
                if missing:
                    del altered[field]
                else:
                    altered[field] = 0
                self.path.write_text(json.dumps(altered), encoding="utf-8")
                with self.subTest(field=field, missing=missing), self.assertRaises(ValueError):
                    self.run_record()
        self.measure.assert_called_once_with()

    def test_ap_required_for_two_classes(self):
        self.result["modeller"]["knn"]["gorulmus"]["pr_auc"] = None
        with self.assertRaises(ValueError):
            self.run_record()

    def test_reuse_and_teammate_file_untouched(self):
        other = self.folder / "ecenur.json"
        other.write_bytes(b"unchanged")
        first = self.run_record()
        original = self.path.read_bytes()
        self.assertEqual(json.loads(original), first)
        self.assertEqual(self.run_record(), first)
        self.measure.assert_called_once_with()
        self.assertEqual(self.path.read_bytes(), original)
        self.assertEqual(other.read_bytes(), b"unchanged")

    def test_changed_config_never_repeats_or_overwrites(self):
        self.run_record()
        original = self.path.read_bytes()
        for key in self.config:
            with self.subTest(key=key):
                changed = deepcopy(self.config)
                changed[key] = "changed"
                with self.assertRaises(ValueError):
                    record_once(self.folder, changed, self.measure)
                self.assertEqual(self.path.read_bytes(), original)
        self.measure.assert_called_once_with()

    def test_corrupt_file_stops_before_measurement(self):
        self.path.write_bytes(b"{")
        with self.assertRaises(ValueError):
            self.run_record()
        self.measure.assert_not_called()
        self.assertEqual(self.path.read_bytes(), b"{")

    def test_interrupted_run_blocks_retry(self):
        self.measure.side_effect = RuntimeError("interrupted")
        with self.assertRaises(RuntimeError):
            self.run_record()
        with self.assertRaises(FileExistsError):
            self.run_record()
        self.assertFalse(self.path.exists())
        self.measure.assert_called_once_with()

    def test_duplicate_entry_during_measurement_is_blocked(self):
        def concurrent():
            with self.assertRaises(FileExistsError):
                record_once(self.folder, self.config, self.fail)
            return self.result

        self.measure.side_effect = concurrent
        self.run_record()
        self.measure.assert_called_once_with()

    def test_invalid_subgroup_score_not_published(self):
        self.result["modeller"]["dt"]["gorulmus"]["f1"] = 2
        with self.assertRaises(ValueError):
            self.run_record()
        self.assertFalse(self.path.exists())
        with self.assertRaises(FileExistsError):
            self.run_record()
        self.measure.assert_called_once_with()

    def test_existing_file_is_checked_before_reuse(self):
        original = self.run_record()
        for field, bad in (("esik", 0.25), ("karisiklik_matrisi", [[0, 0], [0, 0]]),
                           ("egitim_suresi_sn", -1)):
            with self.subTest(field=field):
                record = deepcopy(original)
                record["modeller"]["dt"][field] = bad
                self.path.write_text(json.dumps(record), encoding="utf-8")
                with self.assertRaises(ValueError):
                    self.run_record()
        self.measure.assert_called_once_with()


class FrozenChoicesTest(unittest.TestCase):
    """Sadece eğitimdeki CV kayıtlarıyla çalışır."""

    def setUp(self):
        from src.compare_cv import load_results
        from src.evaluate import ROOT, SPLITS_PATH

        baseline, self.records = load_results(ROOT / "results" / "cv", SPLITS_PATH)
        self.thresholds = {k: r["threshold"] for k, r in self.records.items()}
        self.thresholds["kukla"] = baseline["threshold"]

    def test_frozen_decisions_ignore_elapsed_time(self):
        self.records["knn"]["mean_fit_seconds"] += 1
        frozen = verify_frozen_cv(self.records, self.thresholds)
        self.assertEqual(frozen["individual_choice"], "hgb")

    def test_changed_threshold_or_feature_order_is_rejected(self):
        for key in self.thresholds:
            with self.subTest(model=key), self.assertRaises(ValueError):
                verify_frozen_cv(self.records, {**self.thresholds, key: 0.25})
        self.records["dt"]["params"]["feature_selection"]["selected_columns"].reverse()
        with self.assertRaises(ValueError):
            verify_frozen_cv(self.records, self.thresholds)

    def test_coordinated_change_to_both_thresholds_is_rejected(self):
        self.records["dt"]["threshold"] = self.thresholds["dt"] = 0.25
        with self.assertRaises(ValueError):
            verify_frozen_cv(self.records, self.thresholds)

    def test_parameter_or_preprocessing_change_is_rejected(self):
        for field, key, value in (("params", "n_neighbors", 5), ("preprocessing", "min_frequency", 5)):
            changed = deepcopy(self.records)
            changed["knn"][field][key] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                verify_frozen_cv(changed, self.thresholds)

    def test_missing_or_modified_record_is_not_regenerated(self):
        from unittest.mock import patch

        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "freeze.json"
            with patch("src.ramazan_final.FREEZE_PATH", path):
                with self.assertRaises(FileNotFoundError):
                    verify_frozen_cv(self.records, self.thresholds)
                self.assertFalse(path.exists())
                path.write_bytes(b"{}")
                with self.assertRaises(ValueError):
                    verify_frozen_cv(self.records, self.thresholds)
                self.assertEqual(path.read_bytes(), b"{}")
