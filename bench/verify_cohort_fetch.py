#!/usr/bin/env python3
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""Does `cohort_fetch.json` describe the files that are actually on disk?

The fetch artefact supplies the denominator for every rate the benchmark
reports, so a figure taken from it describes the cohort only if the
artefact and the filesystem agree. Each run of `fetch_cohort.py` rewrites
the artefact for the selection it was given, while the download directory
accumulates across runs, so the artefact can describe a run other than the
one that left the files on disk.

The two are read independently. The artefact is read as JSON and the
filesystem is counted with a glob, so neither count derives from the
other.

An absent structure-factor file is not a failure. An entry released before
experimental data became mandatory may have none, so `absent` is a
property of the archive and is reported separately from a download error.

Usage: python3 -I bench/verify_cohort_fetch.py [--artefact P] [--files D]

The two paths are arguments so that `check_cohort_gate.py` can point this
at an altered copy of the artefact and confirm that it is refused.

Exit status: 0 the artefact and the filesystem agree, 1 they disagree or
the run is incomplete, 2 the artefact or the download directory is absent,
so nothing was compared.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
MIN_BYTES = 2000       # the fetcher treats a file above this size as usable


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--artefact", default=str(HERE / "cohort_fetch.json"))
    ap.add_argument("--files", default=str(HERE / "cohort_files"))
    a = ap.parse_args(argv)
    ART, FILES = pathlib.Path(a.artefact), pathlib.Path(a.files)

    if not ART.exists():
        print(f"  no artefact at {ART}")
        print("NOT A PASS: nothing was compared.")
        return 2
    if not FILES.is_dir():
        print(f"  no download directory at {FILES}")
        print("NOT A PASS: nothing was compared.")
        return 2

    d = json.loads(ART.read_text())

    # The filesystem, counted without reference to the artefact.
    on_disk = [p for p in FILES.glob("*.cif") if p.stat().st_size > MIN_BYTES]
    models = sorted(p for p in on_disk if not p.stem.endswith("-sf"))
    sfs = sorted(p for p in on_disk if p.stem.endswith("-sf"))

    problems = []

    if not d.get("structure_factors_requested"):
        problems.append("the artefact records a run WITHOUT --with-sf, so "
                        "the data family cannot be measured from it")

    sel, usable = d.get("selected"), d.get("usable")
    sf_usable = d.get("structure_factors_usable")

    if usable != len(models):
        problems.append(f"the artefact reports {usable} usable model(s); "
                        f"{len(models)} are on disk above {MIN_BYTES} bytes")
    if sf_usable != len(sfs):
        problems.append(f"the artefact reports {sf_usable} usable structure "
                        f"factor file(s); {len(sfs)} are on disk")
    if usable != sel:
        problems.append(f"{usable} of {sel} selected entries were fetched, "
                        f"so the run is incomplete and its denominator is "
                        f"the download rather than the sample")

    # Every selected entry must carry a recorded outcome in both tables.
    # A cohort with unrecorded entries gives a rate an unknown denominator.
    per = d.get("per_entry") or []
    sf_per = d.get("structure_factors_per_entry") or []
    if len(per) != sel:
        problems.append(f"{len(per)} per-entry row(s) for {sel} selected")
    if len(sf_per) != sel:
        problems.append(f"{len(sf_per)} structure-factor row(s) for "
                        f"{sel} selected")

    sf_states = d.get("structure_factors_states") or {}
    absent = sf_states.get("absent", 0)
    errors = {k: v for k, v in sf_states.items()
              if k not in ("ok", "exists", "absent")}
    if errors:
        problems.append(f"structure-factor download error(s): {errors}. "
                        f"These are NOT `absent` and must be resolved before "
                        f"the data family's denominator is fixed")

    print(f"  models      : artefact {usable:>4}   on disk {len(models):>4}   "
          f"of {sel} selected")
    print(f"  struct. fac.: artefact {sf_usable:>4}   on disk {len(sfs):>4}   "
          f"of {sel} selected")
    print(f"  structure-factor states: {sf_states}")
    print(f"  entries with NO reflection data in the archive: {absent}")
    print()
    print(f"  THE DENOMINATOR for any rate on the `data` family is "
          f"{sf_usable}, not {sel}.")
    print(f"  The other {absent} entries have no structure factors to check, "
          f"so a data-family finding on them would be an artefact of the "
          f"archive's own history, not a property of the entry.")
    print()

    if problems:
        for p in problems:
            print(f"  DISAGREEMENT: {p}")
        print("\nNOT A PASS: no figure may be drawn from this artefact.")
        return 1
    print("  the artefact and the filesystem agree; figures may be drawn "
          "from this run.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
