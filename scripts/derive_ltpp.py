"""Derive section-level pavement roughness trends from LTPP SDR 40.

Called by scripts/fetch_ltpp.sh after the source files are ready.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

KEY = ["STATE_CODE", "SHRP_ID"]


def read_table(csv: Path, table: str) -> pd.DataFrame:
    """Read an exported table without dropping leading zeros on identifiers."""
    return pd.read_csv(
        csv / f"{table}.csv",
        dtype={"SHRP_ID": str, "VWS_ID": str, "VISIT_NO": str, "EXPERIMENT_NO": str},
    )


def date(frame: pd.DataFrame, column: str) -> pd.Series:
    """mdb-export's dates, MM/DD/YY HH:MM:SS, to timestamps; empty cells become NaT.

    The year has two digits, and %y maps 00-68 to 20xx: years after 2030 are 19xx (SDR 40's
    dates run from 1937 to 2025). A malformed date raises instead of becoming NaT.
    """
    d = pd.to_datetime(frame[column], format="%m/%d/%y %H:%M:%S", errors="raise")
    return d.where(d.dt.year <= 2030, d - pd.DateOffset(years=100))


def section_visits(csv: Path) -> pd.DataFrame:
    """Average repeated runs per visit and measure age from opening."""
    ex = read_table(csv, "EXPERIMENT_SECTION")
    pick = ((ex["GPS_SPS"] == "G") & ex["EXPERIMENT_NO"].isin(["1", "2"])) | (
        (ex["GPS_SPS"] == "S") & (ex["EXPERIMENT_NO"] == "1")
    )
    original = pick & (ex["CONSTRUCTION_NO"] == 1)
    sec = ex.loc[original, [*KEY, "GPS_SPS", "EXPERIMENT_NO"]].drop_duplicates(KEY)
    age = read_table(csv, "PROJECT_HIST_AGE_EXP")
    age["open"] = date(age, "TRAFFIC_OPEN_DATE").fillna(date(age, "CONSTRUCTION_DATE"))
    sec = sec.merge(age[[*KEY, "open"]], on=KEY, how="left")

    prof, vis = read_table(csv, "MON_HSS_PROFILE_SECTION"), read_table(csv, "MON_HSS_VISIT_NO")
    p = prof.merge(vis[["VISIT_NO", *KEY, "CONSTRUCTION_NO", "VISIT_DATE"]], on="VISIT_NO")
    p = p.loc[p["CONSTRUCTION_NO"] == 1]
    p["iri"] = p[["IRI_LEFT_WHEEL_PATH", "IRI_RIGHT_WHEEL_PATH"]].mean(axis=1)
    v = (
        p.groupby([*KEY, "VISIT_NO"])
        .agg(date=("VISIT_DATE", "first"), iri=("iri", "mean"))
        .reset_index()
    )
    v["date"] = date(v, "date")
    v = v.merge(sec, on=KEY)
    v["age"] = (v["date"] - v["open"]).dt.days / 365.25
    return v.loc[v["age"].notna() & (v["age"] >= 0) & v["iri"].notna()]


def rate(g: pd.DataFrame) -> pd.Series:
    """Fit roughness growth only over at least three visits and four years."""
    g = g.sort_values("age")
    out = {
        "visits": len(g),
        "span_yr": g["age"].max() - g["age"].min(),
        "iri_rate": np.nan,
        "iri_first": g["iri"].iloc[0],
        "age_first": g["age"].iloc[0],
    }
    if len(g) >= 3 and out["span_yr"] >= 4:
        out["iri_rate"] = np.polyfit(g["age"], g["iri"], 1)[0]
    return pd.Series(out)


def section_rates(csv: Path) -> pd.DataFrame:
    """Estimate a slope from the usable visits of each original section."""
    v = section_visits(csv)
    r = (
        v.groupby([*KEY, "GPS_SPS", "EXPERIMENT_NO"])
        .apply(rate, include_groups=False)
        .reset_index()
    )
    # Combining the counts and slopes in one Series promotes counts to float.
    r["visits"] = r["visits"].to_numpy().astype(int, casting="same_value")
    return r.dropna(subset=["iri_rate"])


def construction(csv: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Sum layer thicknesses and find median traffic by section."""
    lay = read_table(csv, "SECTION_LAYER_STRUCTURE")
    lay = lay.loc[lay["CONSTRUCTION_NO"] == 1]
    thick = lay.pivot_table(index=KEY, columns="LAYER_TYPE", values="REPR_THICKNESS", aggfunc="sum")
    struct = pd.DataFrame(
        {
            "ac_in": thick.get("AC"),
            "granular_base_in": thick.get("GB"),
            "treated_base_in": thick.get("TB"),
        }
    ).fillna({"granular_base_in": 0, "treated_base_in": 0})
    tr = read_table(csv, "TRF_TREND")
    tr = tr.loc[tr["CONSTRUCTION_NO"] == 1]
    traffic = tr.groupby(KEY).agg(esal_per_yr=("ANNUAL_ESAL_TREND", "median"))
    return struct, traffic


def main() -> None:
    """Join weather stations, construction and roughness, then write the CSV."""
    csv, out = Path(sys.argv[1]), Path(sys.argv[2])
    r = section_rates(csv)
    struct, traffic = construction(csv)
    link = read_table(csv, "CLM_SITE_VWS_LINK").drop_duplicates(KEY)
    temp, prec = read_table(csv, "CLM_VWS_TEMP_ANNUAL"), read_table(csv, "CLM_VWS_PRECIP_ANNUAL")
    clim = temp.groupby("VWS_ID").agg(
        freeze_index=("FREEZE_INDEX_YR", "mean"), mean_temp_c=("MEAN_ANN_TEMP_AVG", "mean")
    )
    clim = clim.join(prec.groupby("VWS_ID").agg(precip_mm=("TOTAL_ANN_PRECIP", "mean")))

    r["link_id"] = np.where(r["GPS_SPS"] == "S", r["SHRP_ID"].str[:2] + "00", r["SHRP_ID"])
    r = r.merge(
        link.loc[:, [*KEY, "VWS_ID"]].rename(columns={"SHRP_ID": "link_id"}),
        on=["STATE_CODE", "link_id"],
        how="left",
    )
    r = r.merge(clim, left_on="VWS_ID", right_index=True, how="left", validate="many_to_one")
    r = r.merge(struct, left_on=KEY, right_index=True, how="left").merge(
        traffic, on=KEY, how="left"
    )
    cols = [
        "ac_in",
        "granular_base_in",
        "treated_base_in",
        "esal_per_yr",
        "freeze_index",
        "precip_mm",
        "mean_temp_c",
        "iri_first",
        "age_first",
    ]
    r = r.dropna(subset=cols)
    r["site"] = np.where(
        r["GPS_SPS"] == "S",
        r["STATE_CODE"].astype(str) + "-" + r["SHRP_ID"].str[:2],
        r["STATE_CODE"].astype(str) + "-" + r["SHRP_ID"],
    )
    keep = [*KEY, "GPS_SPS", "EXPERIMENT_NO", "site", "visits", "span_yr", "iri_rate", *cols]
    counts = (len(r), r["STATE_CODE"].nunique(), r["site"].nunique())
    # SDR 40 gives these counts; a change means the release or a rule above changed.
    if counts != (360, 53, 203):
        raise ValueError(f"sections, states, sites: {counts}, expected (360, 53, 203)")
    # Five significant digits: finer than IRI's 0.01 m/km resolution for every column.
    part = out.with_name(out.name + ".part")  # written beside, then renamed: never truncated
    r.sort_values(KEY).to_csv(part, columns=keep, index=False, float_format="%.5g")
    part.replace(out)
    print(f"{out}: {counts[0]} sections, {counts[1]} states, {counts[2]} sites")


if __name__ == "__main__":
    main()
