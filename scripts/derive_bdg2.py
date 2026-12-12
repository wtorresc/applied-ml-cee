"""Build the daily electricity array for the building portfolio.

Called by scripts/fetch_bdg2.sh after the source files are ready.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd


def main() -> None:
    """Validate the raw records and replace the derived data atomically."""
    raw, derived = Path(sys.argv[1]), Path(sys.argv[2])
    df = pd.read_csv(raw / "electricity_cleaned.csv", index_col="timestamp", parse_dates=True)
    hours = pd.date_range("2016-01-01", "2017-12-31 23:00", freq="h")
    if not df.index.equals(hours):
        raise ValueError("expected every hour of 2016-2017, in order")
    with np.errstate(over="raise"):
        kwh = df.to_numpy(np.float32).T.reshape(df.shape[1], len(hours) // 24, 24)
    if np.isinf(kwh).any():
        raise ValueError("invalid infinite electricity reading")
    dates = hours.strftime("%Y-%m-%d").to_numpy()[::24]
    out = derived / "bdg2_daily_electricity.npz"
    part = out.with_name(out.name + ".part")  # written beside, then renamed: never truncated
    with part.open("wb") as fh:  # a file object: savez would add .npz to a path
        np.savez_compressed(
            fh, kwh=kwh, building_id=df.columns.to_numpy(str), date=dates.astype(str)
        )
    part.replace(out)
    print(f"wrote {out}: {kwh.shape[0]} buildings x {kwh.shape[1]} days x 24 hours")


if __name__ == "__main__":
    main()
