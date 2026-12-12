"""Convert daily Sangamon River flow at Monticello to cubic metres per second.

Called by scripts/fetch_usgs.sh after the source files are ready.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd


def daily_flow(records: pd.DataFrame) -> pd.DataFrame:
    """Check station, units and overlaps before converting daily means to SI."""
    for field, expected in (
        ("unit_of_measure", "ft^3/s"),
        ("monitoring_location_id", "USGS-05572000"),
    ):
        if not np.all(records[field].to_numpy() == expected):
            raise ValueError(f"expected {field} to be {expected}")
    dates = pd.to_datetime(records["time"])
    if dates.isna().any():
        raise ValueError("missing discharge date")
    d = records.assign(date=dates)
    counts = d.groupby("date")["value"].nunique(dropna=False)
    if np.any(counts.to_numpy() > 1):
        raise ValueError("conflicting daily discharge values")
    d = d.sort_values("date", kind="stable").drop_duplicates("date")
    d = d.loc[d["date"] <= "2025-12-31"].copy()
    d["discharge_m3s"] = d["value"] * 0.3048**3
    return d.reindex(columns=["date", "discharge_m3s", "approval_status"])


def main() -> None:
    """Validate the raw records and replace the derived data atomically."""
    raw, out = Path(sys.argv[1]), Path(sys.argv[2])
    frames = [pd.read_csv(p) for p in sorted(raw.glob("daily_*.csv"))]
    d = daily_flow(pd.concat([f for f in frames if len(f)], ignore_index=True))
    part = out.with_name(out.name + ".part")  # written beside, then renamed: never truncated
    d.to_csv(part, index=False, float_format="%.4f")
    part.replace(out)
    print(f"{out}: {len(d)} days, {d['date'].min().date()} to {d['date'].max().date()}")


if __name__ == "__main__":
    main()
