"""Build the national deck-rating transitions used in Lecture 13.

Called by scripts/fetch_nbi_us.sh after the source files are ready.
"""

from __future__ import annotations

import gzip
import io
import sys
import zipfile
from itertools import pairwise
from pathlib import Path

import pandas as pd

ITEMS = {
    "STATE_CODE_001": "state",
    "STRUCTURE_NUMBER_008": "structure",
    "FACILITY_CARRIED_007": "facility",
    "FEATURES_DESC_006A": "crosses",
    "OWNER_022": "owner",
    "YEAR_BUILT_027": "year_built",
    "ADT_029": "adt",
    "STRUCTURE_KIND_043A": "kind",
    "STRUCTURE_TYPE_043B": "design",
    "STRUCTURE_LEN_MT_049": "length_m",
    "DECK_WIDTH_MT_052": "deck_width_m",
    "DECK_COND_058": "deck",
    "DATE_OF_INSPECT_090": "inspected",
    "YEAR_RECONSTRUCTED_106": "year_reconstructed",
    "DECK_STRUCTURE_TYPE_107": "deck_type",
    "SURFACE_TYPE_108A": "surface",
    "MEMBRANE_TYPE_108B": "membrane",
    "DECK_PROTECTION_108C": "protection",
    "PERCENT_ADT_TRUCK_109": "pct_truck",
}
# Non-numeric codes that become missing; any other code stops the run instead of being coerced
# silently. Only one record has any: Georgia's structure 000000012106380 in 2018, deck width "H"
# and inspection date "N00". Its transition fails the months test below. Blank cells are missing
# already when read.
ODD = {"deck_width_m": {"H"}, "inspected": {"N00"}}


def number(s: pd.Series, item: str, year: int) -> pd.Series:
    """An Item as numbers: the codes in ``ODD`` become missing, any other code stops the run."""
    clean = s.mask(s.isin(ODD.get(item, set())))
    try:
        return pd.Series(pd.to_numeric(clean, errors="raise"), index=s.index, name=s.name)
    except ValueError as exc:
        raise ValueError(f"{year}: invalid {item} code") from exc


def read(raw: Path, year: int) -> pd.DataFrame:
    """One file's highway bridges with a deck rating, Items decoded as the header says."""
    with zipfile.ZipFile(raw / f"{year}hwybronefiledel.zip") as z:
        (name,) = z.namelist()
        f = pd.read_csv(
            z.open(name), quotechar="'", dtype=str, encoding="latin-1", usecols=list(ITEMS)
        )
    f = f.rename(columns=ITEMS)
    for column in f:
        f[column] = f[column].str.strip()
    f = f.loc[(f["design"] != "19") & f["deck"].str.fullmatch(r"\d", na=False)].copy()
    f["deck"] = f["deck"].astype(int)
    f["year_built"] = number(f["year_built"], "year_built", year)
    rec = number(f["year_reconstructed"], "year_reconstructed", year).fillna(0)
    f["year_reconstructed"] = rec.where(rec >= 1800, 0).to_numpy().astype(int, casting="same_value")
    # Item 90 is MMYY; a blank date stays missing, so its transitions fail the months test.
    mmyy = number(f.pop("inspected"), "inspected", year)
    yy, mm = mmyy % 100, mmyy // 100
    f["inspected_month"] = (2000 + yy) * 12 + mm - 1
    for c in ("adt", "pct_truck", "length_m", "deck_width_m"):
        f[c] = number(f[c], c, year)
    for c in ("deck_type", "surface", "membrane", "protection", "kind"):
        f[c] = f[c].fillna("N")
    dup = f.duplicated(["state", "structure"], keep=False)
    if dup.sum() > 10:
        raise ValueError(f"{year}: {dup.sum()} duplicated structure numbers")
    f = f.loc[~dup]
    f.insert(0, "nbi_year", year)
    return f.reset_index(drop=True)


def transitions(earlier: pd.DataFrame, later: pd.DataFrame, y0: int, y1: int) -> pd.DataFrame:
    """Match two inventories by state and bridge, excluding rebuilt bridges."""
    nxt = later[
        ["state", "structure", "deck", "inspected_month", "year_reconstructed", "year_built"]
    ]
    m = earlier.merge(nxt, on=["state", "structure"], suffixes=("", "_next"), validate="one_to_one")
    m["months"] = m.pop("inspected_month_next") - m.pop("inspected_month")
    rebuilt = (m.pop("year_reconstructed_next") > m["year_reconstructed"]) | (
        m.pop("year_built_next") != m["year_built"]
    )
    age = y0 - m["year_built"]
    keep = (
        m["months"].between(6, 60)
        & ~rebuilt
        & age.between(0, 250)
        & (m["year_reconstructed"] <= y0)
        & m["adt"].notna()
        & (m["length_m"] > 0)
        & ~m["state"].isin(["66", "78"])
    )
    print(f"{y0}-{y1}: {len(m)} matched, {keep.sum()} kept")
    return m.loc[keep]


def main() -> None:
    """Read adjacent files in sequence to limit peak memory."""
    raw, out = Path(sys.argv[1]), Path(sys.argv[2])
    years = [int(year) for year in sys.argv[3:]]
    pairs = []
    earlier = read(raw, years[0])
    for y0, y1 in pairwise(years):
        later = read(raw, y1)
        pairs.append(transitions(earlier, later, y0, y1))
        earlier = later
    t = pd.concat(pairs, ignore_index=True).drop(columns="design")
    t["drop"] = (t["deck_next"] < t["deck"]).astype(int)
    if t["state"].nunique() != 52:
        raise ValueError("expected 52 jurisdictions")
    # The counts CEE Lecture 13 quotes (files as published on 2026-11-16).
    if len(t) != 1_299_045 or (t["nbi_year"] < 2022).sum() != 864_672:
        raise ValueError("transition counts differ from the Lecture 13 release")
    if t.duplicated(["nbi_year", "state", "structure"]).any():
        raise ValueError("duplicate bridge transition")
    # Written beside, then renamed, so an interrupted run leaves no truncated table. The gzip header
    # keeps the file name and a zero time stamp, so the same table gives the same bytes.
    part = out.with_name(out.name + ".part")
    with (
        part.open("wb") as fh,
        gzip.GzipFile(out.stem, "wb", fileobj=fh, mtime=0) as gz,
        io.TextIOWrapper(gz, encoding="utf-8", newline="") as stream,
    ):
        t.to_csv(stream, index=False)
    part.replace(out)
    print(f"wrote {out}: {len(t)} transitions, {t.groupby(['state', 'structure']).ngroups} bridges")
    print(t.groupby("nbi_year")["drop"].agg(["size", "mean"]).round(4).to_string())


if __name__ == "__main__":
    main()
