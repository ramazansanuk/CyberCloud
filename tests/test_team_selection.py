"""Ekip kararı, zaman ölçümleri ve sabit ÇD kayıtları. Test verisi okunmaz."""

import json
import unittest
from copy import deepcopy

from src.compare_cv import SIMPLICITY, choose_model
from src.team_selection import SELECTION, TIMING, model_signature, paired_times, verify_saved


def tied(*keys):
    return {k: {"mean": {"pr_auc": .91}, "std": {"pr_auc": .01},
                "mean_selected_threshold": {"f1": .88},
                "std_selected_threshold": {"f1": .01}} for k in keys}


class TeamSelectionTests(unittest.TestCase):
    def setUp(self):
        self.times = {"rf": [3.] * 5, "et": [2.] * 5}
        self.pair = tied("rf", "et")

    def test_simplicity_order(self):
        self.assertEqual(SIMPLICITY, dict(lr=1, nb=2, dt=3, knn=4, rf=5, et=5, adaboost=6, hgb=7))
        self.assertEqual(choose_model(tied(*reversed(SIMPLICITY)))["selected_model"], "lr")
        self.assertEqual(choose_model(tied("hgb", "adaboost", "rf"))["selected_model"], "rf")

    def test_score_filters_precede_simplicity_and_time(self):
        for key, metric in (("mean", "pr_auc"), ("mean_selected_threshold", "f1")):
            with self.subTest(metric=metric):
                models = tied("lr", "rf", "et", "hgb")
                models["hgb"][key][metric] = .96
                self.assertEqual(choose_model(models)["selected_model"], "hgb")

    def test_paired_means_not_individual_fit_times(self):
        self.pair["rf"]["mean_fit_seconds"] = .1
        self.pair["et"]["mean_fit_seconds"] = 5.
        def pick():
            return choose_model(self.pair, paired_fit_seconds=self.times)["selected_model"]
        self.assertEqual(pick(), "et")
        self.times["et"] = [2., 2., 2., 2., 7.000001]
        self.assertEqual(pick(), "rf")
        self.times["et"][-1] = 7.
        self.assertIsNone(pick())

    def test_unpaired_invalid_or_incomplete_times_rejected(self):
        for bad in (None, {}, {"rf": [1.] * 5}, {"rf": [1.]*5, "et": [1.]*4},
                    {"rf": [1.]*5, "et": [0.]*5}, {"rf": [float("nan")]*5, "et": [1.]*5}):
            with self.subTest(times=bad), self.assertRaises(ValueError):
                choose_model(self.pair, paired_fit_seconds=bad)

    def test_saved_choices_are_reproducible(self):
        result = json.loads(SELECTION.read_bytes())
        timing = json.loads(TIMING.read_bytes())
        verify_saved(result, timing)
        self.assertEqual(result["individual"]["ramazan"]["selected_model"], "hgb")
        self.assertEqual(result["individual"]["ecenur"]["selected_model"], "et")
        self.assertEqual(result["team"]["selected_model"], "et")
        self.assertEqual([s["remaining"] for s in result["team"]["steps"]],
                         [["hgb", "lr", "rf", "et"], ["hgb", "rf", "et"], ["rf", "et"], ["et"]])
        changed = deepcopy(result)
        changed["team"]["selected_model"] = "hgb"
        with self.assertRaises(ValueError):
            verify_saved(changed, timing)
        timing["models"]["rf"]["fit_seconds"][1] += 1.
        with self.assertRaises(ValueError):
            verify_saved(result, timing)

    def test_reject_reuse_after_config_or_split_changes(self):
        timing = json.loads(TIMING.read_bytes())
        records = {k: dict(model=k, params={"n_estimators": 200}, features=["x"], preprocessing="a")
                   for k in self.pair}
        for k in records:
            timing["models"][k]["model_sha256"] = model_signature(records[k])
        self.assertEqual(set(paired_times(timing, records)), {"rf", "et"})
        records["et"]["params"]["n_estimators"] = 100
        with self.assertRaises(ValueError):
            paired_times(timing, records)
        records["et"]["params"]["n_estimators"] = 200
        timing["split_sha256"] = "invalid"
        with self.assertRaises(ValueError):
            paired_times(timing, records)
