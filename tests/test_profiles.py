"""Check load normalization, grouping, clustering and profile retrieval."""

import unittest
from unittest import mock

import cee_l04_load_profiles as profiles
import numpy as np
import pandas as pd


class ProfileTest(unittest.TestCase):
    """Check input boundaries before computing distances or ranking buildings."""

    def test_profile_denominators(self) -> None:
        """Rescaling a day should preserve shape, while zero load needs a decision."""
        day = np.arange(1, 25)[None]
        np.testing.assert_allclose(profiles.shape(day), profiles.shape(2 * day))
        with self.assertRaises(ValueError):
            profiles.shape(np.zeros_like(day))
        day[:, 12:16] = 0
        with self.assertRaises(ValueError):
            profiles.night_day(day)
        with self.assertRaises(ValueError):
            profiles.blocks(day.reshape(1, 6, 4))

    def test_weekend_only_year(self) -> None:
        """Years containing only weekend observations still appear with count zero."""
        days = pd.DatetimeIndex(["2022-12-31", "2023-01-01", "2023-01-02"])
        self.assertEqual(profiles.weekday_counts(days), {2022: 0, 2023: 1})

    def test_pca_requires_sample_variance(self) -> None:
        """Reject one row or more modes than the thin SVD returns."""
        for rows, rank in ((1, 1), (2, 3), (2, 0)):
            with self.assertRaises(ValueError):
                profiles.pca_svd(np.ones((rows, 24)), rank)

    def test_unsigned_points(self) -> None:
        """An unsigned difference of 255 must not wrap around when squared."""
        x = np.array([[0], [10], [250], [255]], dtype=np.uint8)
        centers, labels, history = profiles.kmeans(x, x[[0, -1]])
        np.testing.assert_array_equal(labels, [0, 0, 1, 1])
        np.testing.assert_array_equal(centers[:, 0], [5, 252.5])
        self.assertEqual(history, [125.0, 62.5])
        with self.assertRaises(ValueError):
            profiles.kmeans(x, np.ones((2, 2)))

    def test_search_rejects_missing_neighbor(self) -> None:
        """A sentinel must never index the final row of the database."""
        q = np.ones((1, 24))
        db = np.vstack([q * 4, q])
        dist, rows = profiles.nearest_profiles(q, db, 2)
        np.testing.assert_allclose(dist, [[0, 216]])
        np.testing.assert_array_equal(rows, [[1, 0]])
        with self.assertRaises(ValueError):
            profiles.nearest_profiles(q, db, 3)
        with self.assertRaises(TypeError):
            profiles.nearest_profiles(1j * q, db, 1)
        with self.assertRaises(FloatingPointError):
            profiles.nearest_profiles(q * 1e100, db, 1)
        with (
            mock.patch.object(profiles.faiss, "knn", return_value=(dist, -rows - 1)),
            self.assertRaises(ValueError),
        ):
            profiles.nearest_profiles(q, db, 2)

    def test_unsigned_visit_rankings(self) -> None:
        """Unsigned scores including zero must rank the same way as floats."""
        names = ("size × shape", "shape only", "size only")
        x = np.arange(20, dtype=np.uint8)
        scores = dict.fromkeys(names, x)
        expected = profiles.visit_bootstrap(x + 1, dict.fromkeys(names, x.astype(float)))
        self.assertEqual(profiles.visit_bootstrap(x + 1, scores), expected)
        with self.assertRaises(ValueError):
            profiles.visit_bootstrap(x + 1, scores | {"shape only": x[:, None]})
