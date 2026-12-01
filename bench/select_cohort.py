#!/usr/bin/env python3
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""Select a reproducible sample of released X-ray entries.

The cohort is drawn from the whole of each stratum, which `bench/downloads`
is not. That directory is conditioned on four attributes at once and cut to
a lexicographic prefix: every identifier begins with `1`, the resolution
range is 2.01 to 2.96 Angstrom with nothing outside it, and 206 of 220
entries predate 2008. A rate measured on it is conditional on all of that.

Asking a search API for the first N hits and shuffling them randomises the
order of whatever the API returned first. It does not sample the stratum.
This script therefore enumerates every identifier in each stratum, under
an explicit sort, compares the count it enumerated with the count the API
reports, and samples from the enumerated list. A cell whose enumeration is
incomplete, or which holds fewer entries than were asked for, is reported
as a problem, and the run exits 1.

Strata are resolution and deposition era. Era is included because the
requirements changed: mandatory structure-factor deposition began on
1 February 2008, so an entry released before then was accepted under
different rules and is not evidence about what blocks a deposition today.
Composition is measured and reported afterwards rather than conditioned
on, so the sample is not narrowed by it.

Usage:
  ./.venv/bin/python -I bench/select_cohort.py [--per-cell 20] [--seed N]
                                               [--dry-run]

Queries the RCSB search API, so it needs network access. Writes
bench/cohort.json: the resolution and date range of each cell, the total
the API reported, the number enumerated, a hash of the full identifier
list, the seed, and the selected identifiers. The entries themselves are
not downloaded.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import random
import sys
import time
import urllib.parse
import urllib.request

HERE = pathlib.Path(__file__).resolve().parent
UA = "depverdict-cohort/1.0"
SEARCH = "https://search.rcsb.org/rcsbsearch/v2/query"
PAGE = 10000

RESOLUTION_BINS = [(1.0, 1.5), (1.5, 2.0), (2.0, 2.5), (2.5, 3.0), (3.0, 3.5)]
# The mandate date, not a round year: it is what changed the requirements.
ERAS = [("pre_2008", "1970-01-01", "2008-01-31"),
        ("from_2008", "2008-02-01", "2099-12-31")]


def query(lo, hi, d0, d1, start, rows):
    q = {"query": {"type": "group", "logical_operator": "and", "nodes": [
            {"type": "terminal", "service": "text", "parameters": {
                "attribute": "exptl.method", "operator": "exact_match",
                "value": "X-RAY DIFFRACTION"}},
            {"type": "terminal", "service": "text", "parameters": {
                "attribute": "rcsb_entry_info.resolution_combined",
                "operator": "range",
                "value": {"from": lo, "to": hi,
                          "include_lower": True, "include_upper": False}}},
            {"type": "terminal", "service": "text", "parameters": {
                "attribute": "rcsb_accession_info.deposit_date",
                "operator": "range",
                "value": {"from": d0, "to": d1,
                          "include_lower": True, "include_upper": True}}},
         ]},
         "return_type": "entry",
         "request_options": {
             "paginate": {"start": start, "rows": rows},
             # An explicit total ordering. Without one the API's order is
             # unspecified and a paginated enumeration can repeat or skip.
             "sort": [{"sort_by": "rcsb_entry_container_identifiers.entry_id",
                       "direction": "asc"}],
             "results_content_type": ["experimental"],
             "results_verbosity": "compact"}}
    url = SEARCH + "?json=" + urllib.parse.quote(json.dumps(q))
    for attempt in range(4):
        req = urllib.request.Request(url, headers={"User-Agent": UA})
        try:
            with urllib.request.urlopen(req, timeout=120) as f:
                d = json.load(f)
            return d.get("total_count", 0), d.get("result_set", [])
        except Exception as e:
            if attempt < 3:
                time.sleep(4 * (attempt + 1))
                continue
            raise RuntimeError(f"search failed for {lo}-{hi} {d0}: {e}") from e
    return 0, []


def enumerate_cell(lo, hi, d0, d1) -> tuple[int, list]:
    """Every identifier in the cell, and the total the API reports."""
    total, ids = query(lo, hi, d0, d1, 0, 1)
    if not total:
        return 0, []
    out = []
    start = 0
    while start < total:
        _, page = query(lo, hi, d0, d1, start, min(PAGE, total - start))
        if not page:
            break
        out.extend(page)
        start += len(page)
        time.sleep(0.3)
    return total, out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-cell", type=int, default=20)
    ap.add_argument("--seed", type=int, default=20261104)
    ap.add_argument("--dry-run", action="store_true",
                    help="report cell sizes only, select nothing")
    a = ap.parse_args()

    rng = random.Random(a.seed)
    cells, selected_all, problems = {}, [], []

    print(f"{'cell':34} {'reported':>9} {'enumerated':>11} {'selected':>9}")
    for lo, hi in RESOLUTION_BINS:
        for era, d0, d1 in ERAS:
            key = f"{lo:.1f}-{hi:.1f}A_{era}"
            total, ids = enumerate_cell(lo, hi, d0, d1)
            uniq = sorted(set(ids))

            # A truncated enumeration would be a sample from a prefix, so
            # it is recorded as a problem rather than accepted as a smaller
            # cell.
            note = ""
            if total and len(uniq) != total:
                note = f"ENUMERATION INCOMPLETE: {len(uniq)} of {total}"
                problems.append(f"{key}: {note}")

            pick = []
            if not a.dry_run and uniq:
                k = min(a.per_cell, len(uniq))
                pick = sorted(rng.sample(uniq, k))
                if k < a.per_cell:
                    problems.append(
                        f"{key}: only {k} available, wanted {a.per_cell}")
                selected_all.extend(pick)

            cells[key] = {
                "resolution": [lo, hi], "era": era,
                "deposit_from": d0, "deposit_to": d1,
                "total_reported": total,
                "enumerated": len(uniq),
                "id_list_sha256_16": hashlib.sha256(
                    "\n".join(uniq).encode()).hexdigest()[:16],
                "selected": pick,
                "note": note,
            }
            print(f"{key:34} {total:9} {len(uniq):11} {len(pick):9}"
                  + (f"   {note}" if note else ""))

    out = {"seed": a.seed, "per_cell": a.per_cell,
           "sampling": "every identifier in each cell enumerated under an "
                       "explicit ascending sort on entry_id, then sampled "
                       "uniformly without replacement. No prefix is taken.",
           "strata": "resolution and deposition era. Composition is measured "
                     "afterwards and is NOT conditioned on.",
           "cells": cells,
           "selected": sorted(selected_all),
           "n_selected": len(selected_all)}
    if not a.dry_run:
        (HERE / "cohort.json").write_text(json.dumps(out, indent=1))

    print(f"\nselected {len(selected_all)} entries across {len(cells)} cells")
    if problems:
        print("PROBLEMS, and the cohort should not be used until they are "
              "resolved:")
        for pr in problems:
            print(f"  {pr}")
    print("\nWHAT THIS DOES NOT DO: it does not download the entries, and it "
          "does not establish that the sample is representative of anything "
          "beyond the strata it names. It establishes that the sample was "
          "drawn from the whole of each cell rather than from a prefix of it, "
          "and it records enough to reproduce the draw exactly.")
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
