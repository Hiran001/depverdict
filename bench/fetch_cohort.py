#!/usr/bin/env python3
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""Fetch the Cohort A entries selected by `select_cohort.py`.

Downloads the PDBx/mmCIF file for each selected identifier into
`bench/cohort_files/`, and with `--with-sf` its structure factors as well.
Files already present are not fetched again, so an interrupted run resumes.

Every outcome is recorded, including failures. An entry that could not be
fetched stays in the record with its state, so that a measurement on the
cohort can state how many of the sample it examined.

Usage:
  ./.venv/bin/python -I bench/fetch_cohort.py [--limit N] [--with-sf]

Writes bench/cohort_fetch.json.
"""
from __future__ import annotations

import argparse
import gzip
import json
import pathlib
import sys
import time
import urllib.request

HERE = pathlib.Path(__file__).resolve().parent
DEST = HERE / "cohort_files"
UA = "depverdict-cohort/1.0"
URL = "https://files.rcsb.org/download/{pdbid}.cif.gz"
SF_URL = "https://files.rcsb.org/download/{pdbid}-sf.cif.gz"


def fetch(pdbid: str, dest: pathlib.Path, kind: str = "model") -> tuple:
    """(state, detail). States: ok, exists, http_error, empty, absent.

    `kind` is "model" or "sf". A structure factor file that the archive
    does not hold is reported as `absent` rather than as an error: an entry
    released before experimental data became mandatory may genuinely have
    none, and counting that as a download failure would confuse a property
    of the archive with a property of this run.
    """
    name = f"{pdbid}.cif" if kind == "model" else f"{pdbid}-sf.cif"
    out = dest / name
    if out.exists() and out.stat().st_size > 2000:
        return "exists", ""
    url = (URL if kind == "model" else SF_URL).format(pdbid=pdbid)
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    for attempt in range(3):
        try:
            with urllib.request.urlopen(req, timeout=120) as f:
                raw = gzip.decompress(f.read())
            if len(raw) < 2000:
                return "empty", f"{len(raw)} bytes"
            out.write_bytes(raw)
            return "ok", f"{len(raw)} bytes"
        except Exception as e:
            code = getattr(e, "code", None)
            if code == 404:
                return "absent", "the archive holds no such file"
            if attempt < 2:
                time.sleep(3 * (attempt + 1))
                continue
            return "http_error", f"{type(e).__name__}: {e}"[:80]
    return "http_error", "retries exhausted"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--with-sf", action="store_true",
                    help="also fetch each entry's structure factors, which "
                         "the data family needs in order to run at all")
    a = ap.parse_args()

    cohort_path = HERE / "cohort.json"
    if not cohort_path.exists():
        print(f"missing {cohort_path}; run select_cohort.py first")
        print("NOT A PASS: nothing was fetched.")
        return 2
    cohort = json.loads(cohort_path.read_text())
    ids = cohort["selected"]
    if a.limit:
        ids = ids[:a.limit]
    DEST.mkdir(exist_ok=True)

    states, detail = {}, {}
    sf_states, sf_detail = {}, {}
    for n, pid in enumerate(ids, 1):
        st, d = fetch(pid, DEST, "model")
        states[pid] = st
        if d:
            detail[pid] = d
        if st == "ok":
            time.sleep(0.25)

        if a.with_sf:
            st2, d2 = fetch(pid, DEST, "sf")
            sf_states[pid] = st2
            if d2:
                sf_detail[pid] = d2
            if st2 == "ok":
                time.sleep(0.25)

        if n % 25 == 0 or n == len(ids):
            got = sum(1 for v in states.values() if v in ("ok", "exists"))
            sfg = sum(1 for v in sf_states.values() if v in ("ok", "exists"))
            print(f"  {n}/{len(ids)}  models {got}"
                  + (f"  structure factors {sfg}" if a.with_sf else ""))

    counts: dict = {}
    for v in states.values():
        counts[v] = counts.get(v, 0) + 1
    usable = counts.get("ok", 0) + counts.get("exists", 0)
    failed = [p for p, v in states.items() if v not in ("ok", "exists")]

    sf_counts: dict = {}
    for v in sf_states.values():
        sf_counts[v] = sf_counts.get(v, 0) + 1
    sf_usable = sf_counts.get("ok", 0) + sf_counts.get("exists", 0)

    (HERE / "cohort_fetch.json").write_text(json.dumps({
        "selected": len(ids), "usable": usable, "states": counts,
        "failed": {p: detail.get(p, "") for p in failed},
        "per_entry": states,
        "structure_factors_requested": bool(a.with_sf),
        "structure_factors_usable": sf_usable,
        "structure_factors_states": sf_counts,
        "structure_factors_per_entry": sf_states}, indent=1))

    print(f"\nselected {len(ids)}, usable {usable}, "
          f"not fetched {len(failed)}")
    if failed:
        print(f"  not fetched: {failed[:12]}"
              + (" ..." if len(failed) > 12 else ""))
        print("  These are recorded, not dropped. Any rate measured on this "
              "cohort must state the denominator it actually examined.")
    if a.with_sf:
        print(f"structure factors: {sf_usable} of {len(ids)} usable, "
              f"states {sf_counts}")
        absent = sf_counts.get("absent", 0)
        if absent:
            print(f"  {absent} entry(ies) have NO structure factors in the "
                  f"archive. That is a fact about those entries, not a "
                  f"failure of this run, and any rate measured on the data "
                  f"family must use the entries that have them as its "
                  f"denominator.")
        print("\nWHAT THIS DOES NOT DO: it does not establish that a fetched "
              "reflection file corresponds to the deposited model, only that "
              "the archive serves both under one identifier.")
    else:
        print("\nWHAT THIS DOES NOT DO: it fetched coordinate files only. "
              "No reflection data was downloaded, so the checks that compare "
              "a model against its experimental data cannot run on this "
              "cohort and will report themselves as not run. Pass --with-sf "
              "to fetch them.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
