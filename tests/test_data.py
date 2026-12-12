"""Check the contracts between dataset derivations and lecture readers."""

import unittest

import derive_camels
import derive_craslab
import derive_ltpp
import derive_portland
import derive_usgs
import numpy as np
import pandas as pd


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


class DerivationTest(unittest.TestCase):
    """Check conversions in the Python steps called from download scripts."""

    def test_usgs_units_and_overlap(self) -> None:
        """Repeated downloads can overlap, but conflicting daily means need review."""
        rows = pd.DataFrame(
            {
                "time": ["2024-08-16"] * 2,
                "value": [1.0, 1.0],
                "unit_of_measure": "ft^3/s",
                "monitoring_location_id": "USGS-05572000",
                "approval_status": "approved",
            }
        )
        daily = derive_usgs.daily_flow(rows)
        self.assertEqual(len(daily), 1)
        self.assertAlmostEqual(daily.loc[0, "discharge_m3s"], 0.028316846592)
        for bad in (
            rows.assign(value=[1, 2]),
            rows.assign(unit_of_measure="m^3/s"),
            rows.assign(monitoring_location_id="USGS-00000000"),
        ):
            with self.assertRaises(ValueError):
                derive_usgs.daily_flow(bad)

    def test_missing_lane_speeds(self) -> None:
        """Unmeasured speeds contribute traffic to the volume only."""
        raw = pd.DataFrame(
            {
                "station": [1, 1, 1, 2],
                "starttime": "2011-09-15T07:00:00Z",
                "volume": [1, 3, 10, 0],
                "occupancy": 0.2,
                "speed": [20, 60, np.nan, 40],
            }
        )
        result = derive_portland.aggregate(raw)
        self.assertEqual(result.loc[0, "speed"], 50)
        self.assertEqual(result.loc[0, "volume"], 14)
        self.assertEqual(result.loc[0, "time"], pd.Timestamp("2011-09-15"))
        self.assertTrue(np.isnan(result.loc[1, "speed"]))

    def test_roughness_follow_up(self) -> None:
        """Check the slope units and the minimum span and visit count."""
        visits = pd.DataFrame({"age": [4, 0, 2], "iri": [3, 1, 2]})
        self.assertAlmostEqual(derive_ltpp.rate(visits)["iri_rate"], 0.5)
        for invalid in (visits.iloc[:2], visits.assign(age=[3, 0, 2])):
            self.assertTrue(np.isnan(derive_ltpp.rate(invalid)["iri_rate"]))
