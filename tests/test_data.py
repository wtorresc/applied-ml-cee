"""Check the contracts between dataset derivations and lecture readers."""

import tempfile
import unittest
from pathlib import Path
from unittest import mock

import derive_camels
import derive_craslab
import derive_ltpp
import derive_nbi_us
import derive_portland
import derive_sdnet2018
import derive_usgs
import numpy as np
import pandas as pd
from PIL import Image

import bridges
import buildings
import crack3d
import sdnet
import spacenet8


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

    def test_bridge_ratings_and_dates(self) -> None:
        """Keep leading zeroes in identifiers and reject inconsistent records."""
        record = pd.DataFrame(
            {
                "structure": ["001"],
                "nbi_year": 2024,
                "inspection_year": 2023,
                "inspection_month": 2,
                "year_built": 1970,
                "rating": 4,
                "deck": 4,
                "superstructure": 7,
                "substructure": 6,
            }
        )
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "records.csv"
            record.to_csv(path, index=False)
            self.assertEqual(bridges.read_inventory(path).loc[0, "structure"], "001")
            record.assign(superstructure=np.nan).to_csv(path, index=False)
            self.assertEqual(bridges.read_inventory(path).loc[0, "rating"], 4)
            for invalid in (
                record.assign(rating=5),
                record.assign(rating=4.1),
                record.assign(deck=np.nan, superstructure=np.nan, substructure=np.nan),
                record.assign(deck=10),
                record.assign(inspection_month=13),
                record.assign(inspection_year=2023.5),
                pd.concat([record, record]),
            ):
                invalid.to_csv(path, index=False)
                with self.assertRaises(ValueError):
                    bridges.read_inventory(path)


class FeatureTest(unittest.TestCase):
    """Validate the mapping between feature rows, tile labels and photographs."""

    def test_photo_split(self) -> None:
        """Split by photograph even when the frame has a filtered index."""
        tiles = pd.DataFrame(
            {"surface": "deck", "photo": np.repeat(np.arange(10), 2)}, index=np.arange(50, 70)
        )
        rng = np.random.default_rng(123)
        part = sdnet.photo_split(tiles, rng)
        self.assertEqual(set(part), {"train", "val", "test"})
        self.assertTrue(tiles.assign(part=part).groupby("photo").part.nunique().eq(1).all())
        with self.assertRaises(ValueError):
            sdnet.photo_split(tiles.assign(surface="other"), rng)

    def test_embedding_batches(self) -> None:
        """Catch narrowing and changed row counts before writing model outputs."""
        x = np.array([[1.0, 2.0]], dtype=np.float32)
        stack = derive_sdnet2018.feature_matrix
        np.testing.assert_array_equal(stack([x, -x], 2, 2), np.vstack([x, -x]))
        for batches in ([], [x], [x, x.astype(np.float64)], [x, x.T]):
            with self.subTest(batches=batches), self.assertRaises(ValueError):
                stack(batches, 2, 2)

    def test_mosaic_coordinates(self) -> None:
        """Reject invalid tile positions before opening the image."""
        tiles = pd.DataFrame({"photo": ["a"], "dup": [0], "row": [0], "col": [0]})
        for col in (-1, sdnet.COLS, 0.5):
            with self.subTest(col=col), self.assertRaisesRegex(ValueError, "coordinates"):
                sdnet.mosaic(tiles.assign(col=col), "a", 8)

    def test_feature_cache(self) -> None:
        """Exercise the actual writer and reader together with a tiny index."""
        with tempfile.TemporaryDirectory() as tmp:
            csv = Path(tmp) / "tiles.csv"
            matrix = Path(tmp) / "features.npy"
            index = pd.DataFrame({"path": ["a", "b"], "cracked": [0, 1]})
            index.to_csv(csv, index=False)
            x = np.array([[1], [2]], dtype=np.float32)
            meta = {"layer": "head"}
            with (
                mock.patch.object(sdnet, "TILES_CSV", csv),
                mock.patch.object(derive_sdnet2018, "TILES_CSV", csv),
            ):
                derive_sdnet2018.write_cache(matrix, x, meta, index)
                args = (matrix, meta, (2, 1), "derive_sdnet2018.py")
                np.testing.assert_array_equal(sdnet.load_cache(*args), x)
                for invalid in (x.astype(float), x * np.nan, x.T):
                    np.save(matrix, invalid)
                    with self.assertRaises(ValueError):
                        sdnet.load_cache(*args)
                np.save(matrix, x)
                index.iloc[::-1].to_csv(csv, index=False)
                with self.assertRaisesRegex(ValueError, "index changed"):
                    sdnet.load_cache(*args)
                with self.assertRaisesRegex(ValueError, "index changed"):
                    derive_sdnet2018.write_cache(matrix, x, meta, index)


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

    def test_inventory_codes(self) -> None:
        """Only the documented field-specific exceptions can become missing."""
        values = pd.Series(["H", "4.5"], index=[9, 3])
        result = derive_nbi_us.number(values, "deck_width_m", 2018)
        self.assertTrue(pd.isna(result.at[9]))
        self.assertEqual(result.at[3], 4.5)
        with self.assertRaises(ValueError):
            derive_nbi_us.number(values, "length_m", 2018)

    def test_roughness_follow_up(self) -> None:
        """Check the slope units and the minimum span and visit count."""
        visits = pd.DataFrame({"age": [4, 0, 2], "iri": [3, 1, 2]})
        self.assertAlmostEqual(derive_ltpp.rate(visits)["iri_rate"], 0.5)
        for invalid in (visits.iloc[:2], visits.assign(age=[3, 0, 2])):
            self.assertTrue(np.isnan(derive_ltpp.rate(invalid)["iri_rate"]))


class BuildingTest(unittest.TestCase):
    """Check the day mask and the completeness rule for electricity profiles."""

    def test_day_selection(self) -> None:
        """An array of integers selects positions and can repeat a day."""
        hourly = np.ones((1, 2, 24))
        with self.assertRaisesRegex(ValueError, "boolean"):
            buildings.typical_weekday(hourly, np.array([1, 1]))

    def test_bad_hour_excludes_the_whole_day(self) -> None:
        """Neither gaps nor infinite readings can contribute to the hourly average."""
        hourly = np.ones((1, 3, 24))
        hourly[0, 0, 5] = np.inf
        hourly[0, 1, 6] = np.nan
        profile, counts = buildings.typical_weekday(hourly, np.ones(3, dtype=bool))
        np.testing.assert_array_equal(counts, [1])
        np.testing.assert_array_equal(profile, np.ones((1, 24)))


class RasterTest(unittest.TestCase):
    """Exercise small masks and invalid map metadata without downloading imagery."""

    def test_untagged_image(self) -> None:
        """An RGB image alone gives no way to register the post-event image."""
        with self.assertRaisesRegex(ValueError, "GeoTIFF"):
            spacenet8.geotransform(Image.new("RGB", (2, 2)))

    def test_minimum_component(self) -> None:
        """The minimum area is inclusive and a discarded speck leaves no gap in IDs."""
        mask = np.zeros((12, 13), dtype=bool)
        mask[0, 0] = True
        mask[2:7, 2:7] = True
        mask[7:12, 7:12] = True
        components = spacenet8.blobs(mask)
        self.assertEqual(components.dtype, np.dtype(np.int32))
        self.assertEqual(components[0, 0], 0)
        self.assertEqual(components[2, 2], 1)
        self.assertEqual(components[7, 7], 2)

    def test_nearest_skeleton_pixel(self) -> None:
        """A pixel near a thin crack maps to the centreline in row-column order."""
        mask = np.zeros((7, 8), dtype=bool)
        mask[2, 1:6] = True
        ridge = crack3d.Ridge.of(mask)
        np.testing.assert_array_equal(ridge.near[:, 4, 3], [2, 3])
        self.assertEqual(ridge.d[2, 3], 1.0)
