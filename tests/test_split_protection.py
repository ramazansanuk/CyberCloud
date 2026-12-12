"""Ortak katman dosyasının korunması (12.12.2026).

Kurallar: ortak ayrım okunur ve doğrulanır; yeniden üretilmez ve üzerine yazılmaz. Dosya eksikse, parmak izi ya da
grup eşlemesi tutmuyorsa açık hata verilir. Testler etiket kullanmaz.

Çalıştırma (depo kökünden):  python -m unittest discover tests -v
"""

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.evaluate import (EXPECTED_SPLITS_SHA256, SPLITS_PATH, file_sha256, group_mapping_sha256,  # noqa: E402
                          load_splits, load_verified_splits, save_splits)
from src.features import FEATURES  # noqa: E402

N_GROUPS = 10


def toy_main():
    df = pd.DataFrame({c: np.arange(N_GROUPS) for c in FEATURES})
    df["processName"] = [f"p{i}" for i in range(N_GROUPS)]
    df["feature_group"] = np.arange(N_GROUPS)
    return df


def toy_splits():
    s = pd.DataFrame({"feature_group": np.arange(N_GROUPS),
                      "set": ["train"] * (N_GROUPS - 2) + ["test"] * 2,
                      "cv_fold": [i % 5 for i in range(N_GROUPS - 2)] + [-1, -1]})
    s["cv_fold"] = s["cv_fold"].astype("int8")
    return s


class SplitProtectionTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        self.path = self.dir / "splits.parquet"
        self.main = toy_main()
        save_splits(toy_splits(), self.path)
        self.sha = file_sha256(self.path)
        self.map_sha = group_mapping_sha256(self.main)

    def load(self, df=None, **overrides):
        kwargs = {"path": self.path, "expected_sha256": self.sha, "expected_mapping_sha256": self.map_sha}
        kwargs.update(overrides)
        return load_verified_splits(self.main if df is None else df, **kwargs)

    def test_valid_file_is_read_without_changing_it(self):
        splits = self.load()
        self.assertEqual(len(splits), N_GROUPS)
        self.assertEqual(file_sha256(self.path), self.sha)

    def test_save_never_overwrites_existing_file(self):
        with self.assertRaises(FileExistsError):
            save_splits(toy_splits().assign(set="train", cv_fold=0), self.path)
        self.assertEqual(file_sha256(self.path), self.sha)

    def test_missing_file_raises_and_is_not_created(self):
        missing = self.dir / "yok.parquet"
        with self.assertRaises(FileNotFoundError):
            self.load(path=missing)
        self.assertFalse(missing.exists())

    def test_fingerprint_mismatch_raises(self):
        with self.assertRaises(ValueError):
            self.load(expected_sha256="0" * 64)

    def test_group_set_mismatch_raises(self):
        with self.assertRaises(ValueError):
            self.load(df=self.main.iloc[:-1])

    def test_renumbered_groups_raise(self):
        df = self.main.copy()
        df.loc[[0, 1], "feature_group"] = [1, 0]   # aynı grup kümesi, farklı numaralandırma
        with self.assertRaises(ValueError):
            self.load(df=df)

    def test_inconsistent_split_table_raises(self):
        bad = toy_splits()
        bad.loc[bad.set == "test", "cv_fold"] = 2   # test grubu CV katmanında
        bad_path = self.dir / "bad.parquet"
        save_splits(bad, bad_path)
        with self.assertRaises(ValueError):
            load_splits(bad_path, expected_sha256=file_sha256(bad_path))

    def test_mapping_fingerprint_ignores_dtypes(self):
        df = self.main.astype({c: "int32" for c in FEATURES if c != "processName"})
        df["processName"] = df["processName"].astype("string")
        self.assertEqual(group_mapping_sha256(df), self.map_sha)


class NotebooksDoNotRegenerateSplitsTest(unittest.TestCase):
    FORBIDDEN = ("make_group_splits(", "save_splits(")

    def test_no_notebook_creates_or_saves_splits(self):
        for nb_path in sorted((ROOT / "notebooks").glob("*.ipynb")):
            nb = json.loads(nb_path.read_text(encoding="utf-8"))
            code = "\n".join("".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code")
            for forbidden in self.FORBIDDEN:
                with self.subTest(notebook=nb_path.name, call=forbidden):
                    self.assertNotIn(forbidden, code)

    def test_prep_notebook_and_builder_read_verified_splits(self):
        nb = json.loads((ROOT / "notebooks" / "RamazanSanuk_21040301028_CyberCloud_FET445_1.ipynb")
                        .read_text(encoding="utf-8"))
        code = "\n".join("".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code")
        self.assertIn("load_verified_splits(main)", code)
        builder = (ROOT / "scripts" / "build_notebooks.py").read_text(encoding="utf-8")
        self.assertIn("load_verified_splits(main)", builder)
        for forbidden in self.FORBIDDEN:
            self.assertNotIn(forbidden, builder)


@unittest.skipUnless(SPLITS_PATH.exists(), "katman dosyası yok")
class RealSplitsFileTest(unittest.TestCase):
    def test_repo_file_matches_recorded_fingerprint(self):
        self.assertEqual(file_sha256(SPLITS_PATH), EXPECTED_SPLITS_SHA256)
        self.assertEqual(len(load_splits()), 44_201)

    @unittest.skipUnless((ROOT / "data/processed/main.parquet").exists(), "işlenmiş veri yok")
    def test_main_data_matches_and_file_is_untouched(self):
        from src.data import load_main
        before = (file_sha256(SPLITS_PATH), SPLITS_PATH.stat().st_mtime_ns)
        load_verified_splits(load_main())
        self.assertEqual(before, (file_sha256(SPLITS_PATH), SPLITS_PATH.stat().st_mtime_ns))


if __name__ == "__main__":
    unittest.main()
