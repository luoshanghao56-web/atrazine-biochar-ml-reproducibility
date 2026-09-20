from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import grouped_conformal_sensitivity as grouped
import model_validation as core
import prepare_dataset
import record_level_analysis as record


class IntegrityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        prepare_dataset.main()
        cls.data = core.load_data()

    def test_frozen_dataset_dimensions(self):
        self.assertEqual(len(self.data), 190)
        self.assertEqual(self.data["ID"].tolist(), list(range(1, 191)))
        self.assertEqual(self.data["System_ID"].nunique(), 149)
        self.assertEqual(len(core.FEATURES), 16)
        self.assertFalse(self.data[core.FEATURES].duplicated().any())

    def test_atomic_ratio_formulas(self):
        frame = self.data
        np.testing.assert_allclose(frame["H/C"], 12 * frame["H"] / frame["C"], atol=5e-7)
        np.testing.assert_allclose(frame["O/C"], .75 * frame["O"] / frame["C"], atol=5e-7)
        expected = .75 * frame["O"] / frame["C"] + (12 / 14) * frame["N"] / frame["C"]
        np.testing.assert_allclose(frame["(O+N)/C"], expected, atol=5e-7)

    def test_record_level_split_sizes(self):
        train, test = train_test_split(
            np.arange(len(self.data)), test_size=.20, shuffle=True,
            random_state=core.BASE_SEED + 10001,
        )
        fit, calibration = train_test_split(
            train, test_size=.25, shuffle=True,
            random_state=core.BASE_SEED + 10001 + 5000,
        )
        self.assertEqual((len(fit), len(calibration), len(test)), (114, 38, 38))
        self.assertFalse(set(fit) & set(calibration))
        self.assertFalse(set(fit) & set(test))
        self.assertFalse(set(calibration) & set(test))

    def test_grouped_three_way_split_has_no_system_overlap(self):
        fit, calibration, test = grouped.three_way_group_split(self.data, 1)
        groups = self.data["System_ID"]
        sets = [set(groups.iloc[index]) for index in (fit, calibration, test)]
        self.assertFalse(sets[0] & sets[1])
        self.assertFalse(sets[0] & sets[2])
        self.assertFalse(sets[1] & sets[2])

    def test_finite_sample_quantile(self):
        scores = np.arange(1, 39, dtype=float)
        q = record.conformal_quantile(scores, .05)
        rank = min(38, math.ceil((38 + 1) * .95))
        self.assertEqual(rank, 38)
        self.assertEqual(q, 38.0)


if __name__ == "__main__":
    unittest.main()
