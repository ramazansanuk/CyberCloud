"""Ramazan'ın kayıt korumaları. Yalnızca geçici dizin ve yapay sonuçlar kullanılır."""

import json
import shutil
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pandas as pd

from src.ramazan_final import (
    CODES, comparison_table, group_summary, load_saved_result, record_once, validate_result,
    verify_frozen_cv,
)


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


class SubgroupConsistencyTest(unittest.TestCase):
    def test_rounded_positive_rates_are_rejected_before_publication(self):
        # Ekip tablosu hatayı oran yerine şüpheli sayısı üzerinden ölçer.
        for field in ("test_pozitif_orani", "gorulmemis_pozitif_orani"):
            config, result = example()
            result[field] = round(result[field], 9)
            with self.subTest(field=field), tempfile.TemporaryDirectory() as folder:
                with self.assertRaisesRegex(ValueError, "Pozitif oranı satır sayısıyla"):
                    record_once(Path(folder), config, lambda: result)
                self.assertFalse((Path(folder) / "ramazan.json").exists())

    def test_count_tolerance_is_independent_of_group_size(self):
        config, result = example()
        result.update(tarih="2026-01-01T00:00:00", yapilandirma=config)
        for field, n, positives in (("test_pozitif_orani", 8843, 111),
                                    ("gorulmus_pozitif_orani", 8000, 100),
                                    ("gorulmemis_pozitif_orani", 843, 11)):
            with self.subTest(field=field):
                valid = {**result, field: (positives + 5e-9) / n}
                validate_result(valid, config)
                invalid = {**result, field: (positives + 2e-8) / n}
                with self.assertRaisesRegex(ValueError, "Pozitif oranı satır sayısıyla"):
                    validate_result(invalid, config)

    def test_masks_must_partition_the_same_rows(self):
        labels = np.array([0, 1, 0])
        seen = np.array([True, False, False])
        for other in ([True, True, True], [False, False, True], [True], [0, 1, 1]):
            with self.subTest(other=other), self.assertRaises(ValueError):
                group_summary(labels, {"gorulmus": seen, "gorulmemis": other})

    def test_valid_nonzero_errors_in_both_groups(self):
        from src.evaluate import compute_metrics

        # Ayrı sıralamalardan gelen AP'lerin ortalaması genel AP'yi vermek zorunda değil.
        config, result = example()
        y = np.r_[np.ones(100), np.zeros(7900), np.ones(11), np.zeros(832)]
        scores = np.random.default_rng(42).random(len(y))
        row = result["modeller"]["dt"]
        for name, part in (("tum", slice(None)), ("gorulmus", slice(8000)),
                           ("gorulmemis", slice(8000, None))):
            row[name] = compute_metrics(y[part], scores[part])
        pred = (scores >= 0.5).astype(int)
        row["karisiklik_matrisi"] = np.bincount(2 * y.astype(int) + pred).reshape(2, 2).tolist()
        result.update(tarih="2026-01-01T00:00:00", yapilandirma=config)
        validate_result(json.loads(json.dumps(result, allow_nan=False)), config)

    def test_in_range_but_inconsistent_metrics(self):
        config, result = example()
        result.update(tarih="2026-01-01T00:00:00", yapilandirma=config)
        for group in ("gorulmus", "gorulmemis"):
            for field in ("f1", "precision", "recall", "accuracy"):
                changed = deepcopy(result)
                changed["modeller"]["knn"][group][field] += 0.000001
                with self.subTest(group=group, field=field), self.assertRaisesRegex(ValueError, group):
                    validate_result(changed, config)

    def test_valid_group_matrix_must_add_up_to_total(self):
        config, result = example()
        result.update(tarih="2026-01-01T00:00:00", yapilandirma=config)
        # Alt grup tek başına tutarlı, ancak genel sonuçta hiç pozitif tahmin yok.
        result["modeller"]["hgb"]["gorulmus"].update(
            pr_auc=1, f1=1, precision=1, recall=1, accuracy=1)
        with self.assertRaisesRegex(ValueError, "alt grup toplamları"):
            validate_result(result, config)

    def test_negative_false_positives_are_impossible(self):
        config, result = example()
        result.update(tarih="2026-01-01T00:00:00", yapilandirma=config)
        result["modeller"]["dt"]["gorulmus"]["accuracy"] = 1
        with self.assertRaisesRegex(ValueError, "olanaksız"):
            validate_result(result, config)

    def test_each_group_can_have_one_class(self):
        config, result = example()
        result.update(tarih="2026-01-01T00:00:00", yapilandirma=config,
                      gorulmus_satir=111, gorulmemis_satir=8732, gorulmus_orani=111 / 8843,
                      gorulmus_pozitif_orani=1, gorulmemis_pozitif_orani=0)
        for row in result["modeller"].values():
            row["gorulmus"].update(pr_auc=None, accuracy=0)
            row["gorulmemis"].update(pr_auc=None, accuracy=1)
        validate_result(result, config)
        result["modeller"]["dt"]["gorulmus"]["pr_auc"] = 1
        with self.assertRaisesRegex(ValueError, "pr_auc"):
            validate_result(result, config)

    def test_empty_group_requires_nulls_and_other_ap_must_match(self):
        config, result = example()
        result.update(tarih="2026-01-01T00:00:00", yapilandirma=config,
                      gorulmus_satir=0, gorulmemis_satir=8843, gorulmus_orani=0,
                      gorulmus_pozitif_orani=None, gorulmemis_pozitif_orani=111 / 8843)
        for row in result["modeller"].values():
            row["gorulmus"] = dict.fromkeys(row["tum"])
            row["gorulmemis"] = row["tum"].copy()
        validate_result(result, config)
        row = result["modeller"]["adaboost"]
        del row["gorulmus"]["f1"]
        with self.assertRaisesRegex(ValueError, "f1 eksik"):
            validate_result(result, config)
        row["gorulmus"]["f1"] = None
        row["gorulmemis"]["pr_auc"] = 0.8
        with self.assertRaisesRegex(ValueError, "AP değeri"):
            validate_result(result, config)


class SavedTableTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        self.path = self.folder / "ramazan.json"
        self.names = {"dt": "Karar ağacı", "knn": "k-NN", "hgb": "HGB", "adaboost": "AdaBoost"}
        self.metrics = {"pr_auc": "AP", "f1": "F1", "recall": "Recall", "precision": "Precision"}
        self.cv = pd.DataFrame({"AP": ["ÇD"] * 5, "sn/tur": [1] * 5},
                               index=["Kukla", *self.names.values()])

    def test_table_refresh_after_rerunning_cv_selection(self):
        """§9'dan sonra §7 tekrar çalıştırıldığında Tablo 36 aynı kalmalı."""
        from src.evaluate import ROOT, SPLITS_PATH, file_sha256
        from src.ramazan_cv import verify_cv_record

        path = ROOT / "notebooks" / "RamazanSanuk_21040301028_CyberCloud_FET445_2.ipynb"
        cells = {c["id"]: "".join(c["source"]) for c in json.loads(path.read_bytes())["cells"]}
        # Geçici kopyada yalnızca ÇD kayıtları ve kukla model için küçük bir örnek var.
        results = self.folder / "results"
        (results / "cv").mkdir(parents=True)
        for key in ("baseline_dummy", *self.names):
            shutil.copyfile(ROOT / "results/cv" / f"{key}.json", results / "cv" / f"{key}.json")
        shutil.copyfile(ROOT / "results/ramazan_cv_selection.json", results / "ramazan_cv_selection.json")
        x = pd.DataFrame({"x": [0, 1, 2, 3]})
        env = dict(ROOT=self.folder, SPLITS_PATH=SPLITS_PATH, file_sha256=file_sha256,
                   verify_cv_record=verify_cv_record, pd=pd, np=np, FINAL_TEST=False,
                   train=x, X=x, y=pd.Series([0, 0, 1, 0]), display=Mock(), print=Mock(),
                   cv_folds=lambda _: [([0, 1, 2], [3])])
        section = ("cv-kaynak", "cv-tablo", "cv-secim", "cv-kayit")
        for key in (*section, "bireysel-tablo", *section):
            exec(compile(cells[key], key, "exec"), env)
        pd.testing.assert_frame_equal(env["tablo_36"](), env["son_tablo"])
        self.assertTrue(env["son_tablo"]["Test"].eq("Bekliyor").all())
        self.assertFalse(env["FINAL_TEST"])
        self.assertFalse((results / "test").exists())

    def test_missing_file_waits_without_creating_directory(self):
        folder = self.folder / "test"
        result = load_saved_result(folder, {}, {})
        table = comparison_table(self.cv, self.names, self.metrics, result)
        self.assertTrue(table["Test"].eq("Bekliyor").all())
        self.assertNotIn("Test", self.cv)
        self.assertFalse(folder.exists())

    def test_unfinished_run_is_not_an_empty_table(self):
        for marker in (".ramazan.started.log", ".ramazan.pending.log"):
            with self.subTest(marker=marker):
                path = self.folder / marker
                path.touch()
                with self.assertRaisesRegex(ValueError, "tamamlanmamış"):
                    load_saved_result(self.folder, {}, {})
                self.assertTrue(path.exists())
                path.unlink()

    def test_test_columns_follow_names_preserve_cv_and_highlight_ties(self):
        _, result = example()
        rows = result["modeller"]
        result["modeller"] = {k: rows[k] for k in reversed(["kukla", *self.names])}
        rows["hgb"]["tum"]["pr_auc"] = rows["dt"]["tum"]["pr_auc"] = 0.8
        rows["knn"]["egitim_suresi_sn"] = 2.75
        table = comparison_table(self.cv, self.names, self.metrics, result)
        pd.testing.assert_frame_equal(table[self.cv.columns], self.cv)
        self.assertNotIn("Test", table)
        self.assertEqual(list(table.columns[-5:]), ["Test AP", "Test F1", "Test Recall",
                                                    "Test Precision", "Son eğitim (sn)"])
        self.assertEqual(table.loc["k-NN", "Son eğitim (sn)"], "2.75000")
        self.assertEqual(table.loc["HGB", "Test AP"], "0.8000 ★")
        self.assertEqual(table.loc["Karar ağacı", "Test AP"], "0.8000 ★")
        self.assertNotIn("★", table.loc["k-NN", "Test AP"])

    def test_read_only_validation_against_independent_settings(self):
        from unittest.mock import patch
        from src.team_selection import fingerprint

        config, result = example()
        records = {k: {"params": {}, "selected_variant": "mi"} for k in self.names}
        thresholds = {**config["esikler"], "kukla": 0.5}
        config.update(girdiler=["x"], pipeline={k: {"model": k} for k in CODES},
                      ayarlar={k: {} for k in self.names}, son_modeller={k: "mi" for k in self.names})
        frozen = {"split_sha256": config["ayrim_sha256"], "features": ["x"],
                  "pipeline_sha256": {k: fingerprint(v) for k, v in config["pipeline"].items()}}
        result.update(tarih="2026-01-01T12:00:00", yapilandirma=config)
        with patch("src.ramazan_final.verify_frozen_cv", return_value=frozen):
            self.path.write_text(json.dumps(result), encoding="utf-8")
            self.assertEqual(load_saved_result(self.folder, records, thresholds), result)
            for field, value in (("ayrim_sha256", "c" * 64), ("veri_sha256", "x"),
                                 ("pipeline", {}), ("esikler", {}), ("girdiler", []),
                                 ("ayarlar", {}), ("son_modeller", {})):
                with self.subTest(field=field):
                    changed = dict(result, yapilandirma={**config, field: value})
                    content = json.dumps(changed).encode()
                    self.path.write_bytes(content)
                    with self.assertRaises(ValueError):
                        load_saved_result(self.folder, records, thresholds)
                    self.assertEqual(self.path.read_bytes(), content)
            result["modeller"]["knn"]["tum"]["f1"] = 2
            self.path.write_text(json.dumps(result), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "f1"):
                load_saved_result(self.folder, records, thresholds)
            self.path.write_bytes(b"{")
            with self.assertRaises(ValueError):
                load_saved_result(self.folder, records, thresholds)
        self.assertEqual(list(self.folder.iterdir()), [self.path])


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
