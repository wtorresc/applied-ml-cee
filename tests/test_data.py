"""Check the contracts between dataset derivations and lecture readers."""

import unittest

import derive_camels
import derive_craslab
import numpy as np


class FlowTest(unittest.TestCase):
    """Guard the units, station and calendar of streamflow observations."""

    dates = np.array(["2001-01-01", "2001-01-03", "2001-01-04"], dtype="datetime64[D]")
    first = b"12345 2001 1 1 1 A\n"

    def test_calendar_alignment(self) -> None:
        """Skip dates outside the chosen calendar and preserve missing readings."""
        raw = self.first + b"12345 2001 1 2 2 A\n12345 2001 1 3 8 M\n12345 2001 1 4 -999 A\n"
        flow = derive_camels.read_flow(raw, self.dates, 1, gauge="00012345")
        self.assertEqual(flow.dtype, np.float32)
        np.testing.assert_allclose(flow, [2.4465755455488, np.nan, np.nan], rtol=1e-6)

    def test_bad_observations(self) -> None:
        """Reject repeated dates, wrong station, unknown sentinels and invalid areas."""
        for raw, area in (
            (self.first * 2, 1),
            (self.first.replace(b"12345", b"34567"), 1),
            (b"12345 2001 1 1 -7 A\n", 1),
            (self.first, 0),
            (self.first, np.nan),
        ):
            with self.subTest(raw=raw, area=area), self.assertRaises(ValueError):
                derive_camels.read_flow(raw, self.dates, area, gauge="00012345")


class InventoryTest(unittest.TestCase):
    """Check the categorical data used as numeric states."""

    def test_point_codes(self) -> None:
        """Catch truncation, missing values and wraparound before uint8 storage."""
        chunk = np.zeros((2, 8))
        chunk[1, 7] = 255
        np.testing.assert_array_equal(derive_craslab.checked_codes(chunk), [0, 255])
        for column in (3, 7):
            for value in (-1, 1.5, np.nan, 256):
                invalid = chunk.copy()
                invalid[0, column] = value
                with self.subTest(column=column, value=value), self.assertRaises(ValueError):
                    derive_craslab.checked_codes(invalid)
