"""CV seçim kuralı ve kayıt tutarlılığı. Ham veri veya test kümesi gerekmez."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from src.compare_cv import MODELS, choose_model, load_results


def candidate(ap, sd, f1, f1_sd=0.003):
    return {"mean": {"pr_auc": ap}, "std": {"pr_auc": sd},
            "mean_selected_threshold": {"f1": f1}, "std_selected_threshold": {"f1": f1_sd}}


class SelectionTests(unittest.TestCase):
    def test_ap_leader_standard_deviation_and_unrounded_values(self):
        result = choose_model({"a": candidate(.9, .01, .7), "b": candidate(.8899999, .12, .97)})
        self.assertEqual(result["selected_model"], "a")
        self.assertEqual(len(result["steps"]), 1)

    def test_inclusive_boundary_then_selected_threshold_f1(self):
        result = choose_model({"a": candidate(.9, .01, .80), "b": candidate(.89, .012, .90)})
        self.assertEqual(result["steps"][0]["remaining"], ["a", "b"])
        self.assertEqual(result["steps"][1]["metric"], "f1")
        self.assertEqual(result["selected_model"], "b")

    def test_no_implicit_simplicity_order(self):
        result = choose_model({"b": candidate(.899, .01, .898), "a": candidate(.9, .01, .9)})
        self.assertTrue(result["needs_simplicity_rule"])
        self.assertIsNone(result["selected_model"])

    def test_equal_leaders_with_different_sd_require_team_decision(self):
        with self.assertRaisesRegex(ValueError, "standart sapmaları"):
            choose_model({"a": candidate(.9, .02, .8), "b": candidate(.9, .01, .88)})


ROOT = Path(__file__).resolve().parents[1]
CV = ROOT / "results" / "cv"
SPLITS = ROOT / "results" / "group_splits.parquet"
FILES = [CV / f"{name}.json" for name in ["baseline_dummy", *MODELS]]


@unittest.skipUnless(all(f.is_file() for f in [*FILES, SPLITS]), "Kayıtlı CV sonuçları eksik.")
class SavedComparisonTests(unittest.TestCase):
    def test_only_four_main_candidates(self):
        baseline, records = load_results(CV, SPLITS)
        self.assertEqual(set(records), set(MODELS))
        self.assertEqual(baseline["threshold"], 0.5)
        self.assertNotIn("sirali", [r["selected_variant"] for r in records.values()])

    def test_mismatched_inputs_are_rejected(self):
        with TemporaryDirectory() as tmp:
            for f in FILES:
                (Path(tmp) / f.name).write_bytes(f.read_bytes())
            dest = Path(tmp) / "dt.json"
            for field in ["split_sha256", "features", "selected_variant", "threshold", "mean", "counts"]:
                with self.subTest(field=field):
                    r = json.loads((CV / "dt.json").read_bytes())
                    if field == "mean":
                        r["variants"]["mi"]["mean_selected_threshold"]["f1"] = 0.01
                    elif field == "counts":
                        r["variants"]["tumu"]["fold_diagnostics"][0]["counts"]["fp"] += 1
                    elif field == "features":
                        r[field] = r[field] + ["evil"]
                    elif field == "threshold":
                        r["variants"]["mi"]["per_fold_selected_threshold"][0][field] = -1
                    else:
                        r[field] = "wrong"
                    dest.write_text(json.dumps(r), encoding="utf-8")
                    with self.assertRaises(ValueError):
                        load_results(Path(tmp), SPLITS)


if __name__ == "__main__":
    unittest.main()
