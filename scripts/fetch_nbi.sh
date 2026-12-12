#!/usr/bin/env bash
# Download the FHWA National Bridge Inventory (NBI) for Illinois, several years, and derive one
# tidy table of bridge-year records for CEE Lecture 3.
#
#   data/raw/nbi/IL<yy>.txt            the delimited files as published (read-only; never edit)
#   data/derived/nbi_il_bridges.csv    highway bridges (culverts left out), one row per bridge and
#                                      NBI year, selected items decoded (see the Python step below)
#
# Source: FHWA, National Bridge Inventory, ASCII files, "Delimited", one file per state and year:
#   https://www.fhwa.dot.gov/bridge/nbi/ascii.cfm
#   https://www.fhwa.dot.gov/bridge/nbi/<year>/delimited/IL<yy>.txt   (highway bridges only)
# Item numbers and codes: FHWA (1995), Recording and Coding Guide for the Structure Inventory and
# Appraisal of the Nation's Bridges, FHWA-PD-96-001. 2025 is the last year in this format; later
# years use the SNBI, so the years here stop at 2024.
#
# Terms: a work of the U.S. federal government, not subject to copyright in the U.S.
# (17 U.S.C. 105); data.gov lists the NBI under a CC0 1.0 public-domain dedication. FHWA's
# download page attaches the notice of 23 U.S.C. 409: data compiled for highway safety
# improvement may not be used as evidence in actions for damages. FHWA also notes that NBI data
# must not be used for route clearance. No account, key, or contact details are needed.
#
# Size: about 11 MB per year; 6 years (2014-2024, every two years), about 66 MB raw, and a
# derived CSV of about 19 MB.
#
# Usage: bash scripts/fetch_nbi.sh   (from anywhere; needs curl and the pixi env aml-env)
set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
raw="$root/data/raw/nbi"
derived="$root/data/derived"
mkdir -p "$raw" "$derived"

# Biennial, matching the 24-month routine inspection cycle. 2012 is left out: its structure
# numbers use another layout (the 7-digit Illinois number sits at characters 4-10, not 1-7), so
# its records cannot be matched reliably to the later years.
years=(2014 2016 2018 2020 2022 2024)
for year in "${years[@]}"; do
  yy="${year:2:2}"
  file="$raw/IL$yy.txt"
  if [[ ! -f "$file" ]]; then
    curl -sSfL -o "$file.part" "https://www.fhwa.dot.gov/bridge/nbi/$year/delimited/IL$yy.txt"
    mv "$file.part" "$file"
    chmod a-w "$file"
  fi
done

# Derived table. Comma-delimited, single-quote text qualifier, Latin-1 text (FHWA's format).
# Kept: highway bridges with at least one of the deck, superstructure, and substructure ratings
# (Items 58-60) and a location inside Illinois. Culverts (Item 43B = 19) are left out; they are
# rated with Item 62 instead. `rating` is the lowest of Items 58-60, the rating that FHWA's
# good/fair/poor classification uses (poor: 4 or less). Latitude and longitude (Items 16-17,
# degrees-minutes-seconds) become decimal degrees; a year reconstructed of 0 (never) becomes
# empty.
pixi run --manifest-path "$root/pixi.toml" -e aml-env python -I \
  "$root/scripts/derive_nbi.py" "$raw" \
  "$derived/nbi_il_bridges.csv" "${years[@]}"
