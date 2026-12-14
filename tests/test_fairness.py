"""Test county-cluster rates and threshold selection on synthetic bridges."""

import unittest
from unittest import mock

import cee_l27_fairness as fairness
import numpy as np
import pandas as pd


class FairnessTest(unittest.TestCase):
    """Compare the pooled and cluster calculations at small denominators."""

    def setUp(self) -> None:
        """Use one positive and one negative example in each county."""
        self.rows = pd.DataFrame(
            {
                "fips": ["17001", "17001", "17003", "17003"],
                "p": [0.2, 0.5, 0.3, 0.9],
                "flag": [0, 1, 1, 0],
                "poor_next": [0, 1, 0, 1],
            }
        )

    def test_count_agreement(self) -> None:
        """Integer flags give the same counts with either aggregation."""
        rates = fairness.rates(self.rows)
        _, counts = fairness.county_totals(self.rows)
        for key, count in zip(("tp", "fn", "fp", "tn"), counts.sum(0)[:4], strict=True):
            self.assertEqual(rates[key], count)
            self.assertEqual(count, 1)

    def test_invalid_inputs(self) -> None:
        """Never silently treat a missing truth or a nonbinary flag as a decision."""
        for col, value in (("p", np.nan), ("poor_next", np.nan), ("flag", 2), ("flag", "0")):
            for fn in (fairness.rates, fairness.county_totals):
                with self.subTest(col=col, value=value), self.assertRaises(ValueError):
                    fn(self.rows.assign(**{col: value}))

    def test_undefined_rates(self) -> None:
        """A missing denominator remains distinguishable from a zero rate."""
        rows = self.rows.assign(flag=False, poor_next=1)
        record = fairness.rounded(fairness.rates(rows))
        self.assertEqual(record["tpr_pct"], 0)
        self.assertIsNone(record["ppv_pct"])
        self.assertIsNone(record["fpr_pct"])
        with (
            mock.patch.object(fairness, "BOOT", 40),
            self.assertRaisesRegex(ValueError, "false-alarm"),
        ):
            fairness.cluster_ci(rows, np.random.default_rng(0))

    def test_strict_threshold(self) -> None:
        """Select seven of a hundred, then include everyone tied at the cutoff."""
        for ties in (False, True):
            p = np.arange(100) / 100
            if ties:
                p[92] = p[93]
            rows = pd.concat(
                [pd.DataFrame({"quartile": q, "p": p, "poor_next": 1}) for q in fairness.QUARTILES]
            )
            cutoffs = fairness.group_thresholds(rows, 0.07)
            for value in cutoffs.values():
                self.assertEqual((p > value).sum(), 8 if ties else 7)
                self.assertLess((p > np.nextafter(value, np.inf)).mean(), 0.07)

    def test_invalid_county_input(self) -> None:
        """Do not truncate populations or merge duplicate county identifiers."""
        data = pd.DataFrame(
            {
                "FIPS": [f"17{2 * i + 1:03d}" for i in range(102)],
                "RPL_THEMES": np.arange(102) / 101,
                "COUNTY": "county",
                "E_TOTPOP": 100,
            }
        )
        for bad in (data.assign(FIPS="17001"), data.assign(E_TOTPOP=1.1)):
            with (
                mock.patch.object(fairness, "require"),
                mock.patch.object(pd, "read_csv", return_value=bad),
                self.assertRaises(ValueError),
            ):
                fairness.load_svi()
