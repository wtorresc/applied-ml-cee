#!/usr/bin/env bash
# Download five volumes of FHWA's Long-Term Pavement Performance (LTPP) Standard Data Release 40,
# export the tables CEE Lecture 8 uses, and derive one row per asphalt test section. For CEE
# Lecture 8 (decision trees, forests, boosting; explanations).
#
#   data/raw/ltpp/<volume>.zip           the release's zip files, as served (read-only)
#   data/raw/ltpp/<volume>/              their Access databases (.mdb), unzipped (read-only)
#   data/derived/ltpp/<TABLE>.csv        the tables below, exported with mdbtools' mdb-export
#   data/derived/ltpp_iri_sections.csv   one row per section (GPS-1, GPS-2, SPS-1; original
#                                        construction, CONSTRUCTION_NO = 1) with at least three
#                                        roughness visits over at least four years: the IRI
#                                        growth rate and the section's structure, traffic, and
#                                        climate (built by the Python step below)
#
# Source: LTPP InfoPave, Standard Data Release (SDR 40, released September 2026),
# https://infopave.fhwa.dot.gov/Data/StandardDataRelease ("View By: Topic"). The volumes are
# served from the CDN URLs below; the release page is the stable entry point if they change. No
# account or email is needed for these volumes.
#
# Terms: U.S. Government Works, public (data.gov record "Long-Term Pavement Performance (LTPP)");
# FHWA's disclaimer: "Information presented on this web site is considered public information
# and may be distributed or copied." Cite: Long Term Pavement Performance InfoPave, Standard Data
# Release, SDR 40, https://infopave.fhwa.dot.gov/Data/StandardDataRelease.
#
# Needs: curl, unzip, and mdbtools (in the pixi env aml-env). About 70 MB zipped, 440 MB unzipped.
# Usage: bash scripts/fetch_ltpp.sh
set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
raw="$root/data/raw/ltpp"
csv="$root/data/derived/ltpp"
base="https://du993ylnpbddg.cloudfront.net/SDR/40/By_Volume"
mkdir -p "$raw" "$csv"

# volume name | folder on the CDN | file name
volumes=(
  "ADMINISTRATION|Climate|SDR40 - ADMINISTRATION.zip"
  "MONITORING|Performance|SDR40 - MONITORING.zip"
  "TRAFFIC|Traffic|SDR40 - TRAFFIC.zip"
  "CLIMATE_SUMMARY_DATA|Climate|SDR40 - CLIMATE_SUMMARY_DATA.ZIP"
  "CONSOLIDATED|Pavement Structure and Construction|SDR40 - CONSOLIDATED.zip"
)
for entry in "${volumes[@]}"; do
  IFS="|" read -r vol folder file <<< "$entry"
  zip="$raw/$vol.zip"
  if [[ ! -f "$zip" ]]; then
    curl -sSfL -o "$zip.part" "$base/${folder// /%20}/${file// /%20}"
    mv "$zip.part" "$zip"
    chmod a-w "$zip"
  fi
  if [[ ! -d "$raw/$vol" ]]; then   # unzip beside, then rename: no half-unzipped volume
    rm -rf "$raw/$vol.part"
    unzip -q "$zip" -d "$raw/$vol.part"
    find "$raw/$vol.part" -type f -exec chmod a-w {} +
    mv "$raw/$vol.part" "$raw/$vol"
  fi
done

mdb() { find "$raw/$1" -iname "*.mdb" -print -quit; }
export_table() {   # volume table; written beside, then renamed, so a failed export is redone
  local out="$csv/$2.csv"
  if [[ ! -f "$out" ]]; then
    pixi run --manifest-path "$root/pixi.toml" -e aml-env mdb-export "$(mdb "$1")" "$2" > "$out.part"
    mv "$out.part" "$out"
  fi
}
for t in EXPERIMENT_SECTION SECTION_COORDINATES SECTION_LAYER_STRUCTURE; do export_table ADMINISTRATION "$t"; done
for t in MON_HSS_PROFILE_SECTION MON_HSS_VISIT_NO; do export_table MONITORING "$t"; done
export_table TRAFFIC TRF_TREND
for t in CLM_SITE_VWS_LINK CLM_VWS_TEMP_ANNUAL CLM_VWS_PRECIP_ANNUAL; do export_table CLIMATE_SUMMARY_DATA "$t"; done
export_table CONSOLIDATED PROJECT_HIST_AGE_EXP

# Derived: one row per section. IRI = mean of the left and right wheel paths, averaged over the
# runs of a visit; the growth rate is the least-squares slope of IRI on age (years since opening
# to traffic). SPS sections share their project's climate station (SHRP_ID "0123" -> "0100").
pixi run --manifest-path "$root/pixi.toml" -e aml-env python -I \
  "$root/scripts/derive_ltpp.py" "$csv" \
  "$root/data/derived/ltpp_iri_sections.csv"
