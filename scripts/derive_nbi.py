"""Decode the Illinois National Bridge Inventory into one row per bridge and year.

Called by scripts/fetch_nbi.sh after the source files are ready.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ITEMS = {
    "STRUCTURE_NUMBER_008": "structure",
    "COUNTY_CODE_003": "county",
    "HIGHWAY_DISTRICT_002": "district",
    "FACILITY_CARRIED_007": "facility",
    "FEATURES_DESC_006A": "crosses",
    "LAT_016": "lat",
    "LONG_017": "lon",
    "OWNER_022": "owner",
    "YEAR_BUILT_027": "year_built",
    "YEAR_RECONSTRUCTED_106": "year_reconstructed",
    "ADT_029": "adt",
    "PERCENT_ADT_TRUCK_109": "pct_truck",
    "STRUCTURE_KIND_043A": "kind",
    "STRUCTURE_TYPE_043B": "design",
    "MAIN_UNIT_SPANS_045": "spans",
    "STRUCTURE_LEN_MT_049": "length_m",
    "DECK_WIDTH_MT_052": "deck_width_m",
    "PARALLEL_STRUCTURE_101": "parallel",
    "DECK_COND_058": "deck",
    "SUPERSTRUCTURE_COND_059": "superstructure",
    "SUBSTRUCTURE_COND_060": "substructure",
    "STRUCTURAL_EVAL_067": "structural_eval",
    "DATE_OF_INSPECT_090": "inspected",
    "INSPECT_FREQ_MONTHS_091": "inspection_interval",
}


def degrees(code: pd.Series, deg_digits: int) -> pd.Series:
    """Items 16-17, DDMMSSss (latitude) or DDDMMSSss (longitude), to decimal degrees."""
    s = code.str.zfill(deg_digits + 6)
    d, m = s.str[:deg_digits].astype(float), s.str[deg_digits : deg_digits + 2].astype(float)
    return d + m / 60 + s.str[deg_digits + 2 :].astype(float) / 360000


def inventory(raw: Path, years: list[int]) -> pd.DataFrame:
    """Read the biennial FHWA files and keep rated Illinois highway bridges."""
    frames = []
    for year in years:
        f = pd.read_csv(
            raw / f"IL{year % 100:02d}.txt",
            quotechar="'",
            dtype=str,
            encoding="latin-1",
            usecols=list(ITEMS),
        )
        f = f.rename(columns=ITEMS).apply(lambda c: c.str.strip())
        f.insert(0, "nbi_year", year)
        frames.append(f)
    df = pd.concat(frames, ignore_index=True)
    df["lat"], df["lon"] = (
        degrees(df.loc[:, "lat"], 2).round(5),
        -degrees(df.loc[:, "lon"], 3).round(5),
    )
    num = [
        "year_built",
        "year_reconstructed",
        "adt",
        "pct_truck",
        "spans",
        "length_m",
        "deck_width_m",
        "deck",
        "superstructure",
        "substructure",
        "structural_eval",
        "inspection_interval",
    ]
    # Codes that are not numbers become missing: "N" (not applicable) and, in Item 67, "*" (272
    # records over the six years; not a rating). Any other code stops the run instead of being
    # coerced silently.
    for column in num:
        allowed = ["N", "*"] if column == "structural_eval" else ["N"]
        values = df[column]
        try:
            df[column] = pd.to_numeric(values.mask(values.isin(allowed)), errors="raise")
        except ValueError as exc:
            raise ValueError(f"invalid NBI code in {column}") from exc
    df["year_reconstructed"] = df["year_reconstructed"].where(df["year_reconstructed"] > 0)
    mmyy = df.pop("inspected").str.zfill(4)
    if not mmyy.str.fullmatch(r"(?:0[1-9]|1[0-2])[0-9]{2}", na=False).all():
        raise ValueError("expected a valid MMYY inspection date")
    yy = mmyy.str[2:].astype(int)
    df["inspection_year"] = np.where(yy < 50, 2000 + yy, 1900 + yy)
    df["inspection_month"] = mmyy.str[:2].astype(int)
    df["rating"] = df[["deck", "superstructure", "substructure"]].min(axis=1)
    inside = df["lat"].between(36.9, 42.6) & df["lon"].between(-91.6, -87.4)
    keep = (df["design"] != "19") & df["rating"].notna() & inside
    df = df.loc[keep].reset_index(drop=True)
    if df.duplicated(["nbi_year", "structure"]).any():
        raise ValueError("expected one record per bridge and year")
    return df


def main() -> None:
    """Write the checked inventory beside the destination, then replace it."""
    raw, out = Path(sys.argv[1]), Path(sys.argv[2])
    df = inventory(raw, [int(year) for year in sys.argv[3:]])
    part = out.with_name(out.name + ".part")  # written beside, then renamed: never truncated
    df.to_csv(part, index=False)
    part.replace(out)
    print(f"wrote {out} ({len(df)} bridge-year records, {df['structure'].nunique()} bridges)")
    print(df.groupby("nbi_year").size().to_string())


if __name__ == "__main__":
    main()
