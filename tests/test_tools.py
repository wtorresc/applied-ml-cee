"""Regression tests for course publication and number checks."""

import tempfile
import unittest
from pathlib import Path

import diff_numbers

import common


class NumberTest(unittest.TestCase):
    """Protect reported counts and the data used to estimate energy."""

    def test_numeric_types(self) -> None:
        """A count must survive comparisons above the float64 precision limit."""
        for old, new in ((2**53, 2**53 + 1), (1, 1.0), (True, 1)):
            self.assertTrue(diff_numbers.diff_leaf(old, new, "count"))
        self.assertFalse(diff_numbers.diff_leaf(1.0, 1.0 + 1e-14, "loss"))

    def test_key_collision(self) -> None:
        """An integer and its label must not overwrite one another."""
        with self.assertRaisesRegex(ValueError, "duplicate key"):
            common.jsonable({1: 2, "1": 3})


class BuildTest(unittest.TestCase):
    """Catch errors before students open an exported notebook or slide."""

    def test_missing_file(self) -> None:
        """Give the download and Python derivation in execution order."""
        with tempfile.TemporaryDirectory() as tmp, self.assertRaises(FileNotFoundError) as error:
            common.require(Path(tmp) / "features.npy", "scripts/fetch.sh", "derive.py")
        message = str(error.exception)
        self.assertLess(
            message.index("bash scripts/fetch.sh"), message.index("python scripts/derive.py")
        )
