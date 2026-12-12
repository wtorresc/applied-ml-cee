"""Aggregate lane detectors to volume-weighted station readings.

Called by scripts/fetch_portland.sh after the source files are ready.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd


def aggregate(d: pd.DataFrame) -> pd.DataFrame:
    """Combine lanes, weighting speeds only by traffic with a recorded speed.

    Args:
        d: Detector records with station identifiers and timestamp offsets.

    Returns:
        Station observations in local five-minute slots.
    """
    d = d.dropna(subset=["volume", "occupancy"]).copy()
    d["time"] = (
        pd.to_datetime(d["starttime"], utc=True)
        .dt.tz_convert("America/Los_Angeles")
        .dt.tz_localize(None)
    )
    d["slot"] = d["time"].dt.floor("5min")
    d["vs"] = d["volume"] * d["speed"]
    d["vs_n"] = d["volume"].where(d["speed"].notna(), 0)
    slots = (
        d.groupby(["station", "slot"])
        .agg(
            volume=("volume", "sum"),
            occupancy=("occupancy", "mean"),
            speed_volume=("vs", "sum"),
            measured_volume=("vs_n", "sum"),
            readings=("volume", "size"),
        )
        .reset_index()
    )
    measured = slots.pop("measured_volume")
    slots["speed"] = slots.pop("speed_volume") / measured.where(measured > 0, np.nan)
    columns = ["station", "time", "volume", "occupancy", "speed", "readings"]
    return slots.rename(columns={"slot": "time"}).reindex(columns=columns)


def main() -> None:
    """Validate the raw records and replace the derived data atomically."""
    raw, out = Path(sys.argv[1]), Path(sys.argv[2])
    station = {1953: 1143, 1954: 1143, 1955: 1143, 1393: 1051, 1394: 1051, 1395: 1051}
    frames = []
    for det, st in station.items():
        d = pd.read_csv(raw / f"detector_{det}.csv")
        if not (d["detectorid"] == det).all():
            raise ValueError(f"unexpected detector identifier in detector_{det}.csv")
        d["station"] = st
        frames.append(d)
    agg = aggregate(pd.concat(frames, ignore_index=True))
    part = out.with_name(out.name + ".part")  # written beside, then renamed: never truncated
    agg.to_csv(part, index=False, float_format="%.3f")
    part.replace(out)
    print(f"{out}: {len(agg)} station records, {agg['time'].min()} to {agg['time'].max()}")


if __name__ == "__main__":
    main()
