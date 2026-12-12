#!/usr/bin/env bash
# Download the FHWA National Bridge Inventory (NBI) for all states, 2018-2024 every two years,
# and derive one table of deck-rating transitions between consecutive files for CEE Lecture 13.
#
#   data/raw/nbi_us/<year>hwybronefiledel.zip      the zipped files as published (read-only)
#   data/derived/nbi_us_deck_transitions.csv.gz    one row per bridge and pair of consecutive
#                                                  files (2018-2020, 2020-2022, 2022-2024)
#
# Source: FHWA, National Bridge Inventory, ASCII files, "Highway Bridges for all States (in a
# single file)", delimited:
#   https://www.fhwa.dot.gov/bridge/nbi/ascii.cfm
#   https://www.fhwa.dot.gov/bridge/nbi/<year>hwybronefiledel.zip
# Each zip holds one comma-delimited text file with a single-quote text qualifier, sorted by
# state code (Item 1, FIPS) and structure number. Item numbers and codes: FHWA (1995), Recording
# and Coding Guide for the Structure Inventory and Appraisal of the Nation's Bridges,
# FHWA-PD-96-001. 2016 is published under another file name and is not used.
#
# Terms: as in fetch_nbi.sh. A work of the U.S. federal government, not subject to copyright in
# the U.S. (17 U.S.C. 105); data.gov lists the NBI under a CC0 1.0 public-domain dedication.
# FHWA's download page attaches the notice of 23 U.S.C. 409: data compiled for highway safety
# improvement may not be used as evidence in actions for damages. No account or key is needed.
#
# Size: about 53 MB per zip, 214 MB for the four; the derived table is about 25 MB.
#
# Usage: bash scripts/fetch_nbi_us.sh   (from anywhere; needs curl and the pixi env aml-env)
set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
raw="$root/data/raw/nbi_us"
derived="$root/data/derived"
mkdir -p "$raw" "$derived"

years=(2018 2020 2022 2024)
for year in "${years[@]}"; do
  file="$raw/${year}hwybronefiledel.zip"
  if [[ ! -f "$file" ]]; then
    curl -sSfL -o "$file.part" "https://www.fhwa.dot.gov/bridge/nbi/${year}hwybronefiledel.zip"
    mv "$file.part" "$file"
    chmod a-w "$file"
  fi
done

# Derived table. A transition pairs a bridge's record in one file with its record in the next,
# matched on state code and structure number. Kept: highway bridges with a deck rating (Item
# 58, 0-9) in both files, culverts (Item 43B = 19) left out; a new inspection in between (Item
# 90 moved forward by 6 to 60 months); no reconstruction in between (Item 106 did not move to a
# later year, Item 27 unchanged); a year built and an ADT; no year reconstructed after the
# first file's year (64 records); the 50 states, DC, and Puerto Rico
# (Guam and the Virgin Islands have under 50 transitions). Item 109, percent trucks, is blank
# for many bridges in some states (70% in Minnesota) and is kept blank here. A year
# reconstructed of 0, blank, or before 1800 means never. Rows keep the published order: by
# file, then state, then structure number.
pixi run --manifest-path "$root/pixi.toml" -e aml-env python -I \
  "$root/scripts/derive_nbi_us.py" "$raw" \
  "$derived/nbi_us_deck_transitions.csv.gz" "${years[@]}"
