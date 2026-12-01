#!/usr/bin/env python3
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""Does the severity rule for REQUIRED_ITEMS have OneDep-era evidence?

The severity rule in depverdict/checks/metadata.py takes a released entry
that lacks an item as evidence that the item does not block a deposition,
because that entry completed.

That inference holds only if the entry was deposited under the requirement
set being modelled. The wwPDB policy dates its own requirements: mandatory
X-ray structure factor deposition began 2008-02-01. An absence in a 1997
entry is evidence about 1997.

Every absence is therefore split by deposition era. The default directory
is the designed cohort, `bench/cohort_files`, which `bench/cohort.json`
stratifies by era: 5 resolution bands x 2 eras x 20, so 100 of its 200
entries are from 2008 or later by construction. `bench/downloads` is a
download directory with no stratification and is not the cohort.

For each item the script reports which outcome it found:

  - absences in the from_2008 stratum support the demotion for that item.
  - no absence in from_2008, with a non-empty from_2008 stratum, means the
    demotion has no evidence under the current requirement set and the
    severity is undecided rather than measured.

The deposition date is read from each entry rather than from the cohort
file, so the split does not depend on how the cohort was stratified.

Run: ./.venv/bin/python -I bench/measure_required_items_by_era.py [--dir D]

Writes bench/required_items_by_era.json.
"""
from __future__ import annotations

import argparse
import collections
import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

ONEDEP_SF_MANDATE = "2008-02-01"


def deposition_date(doc) -> str | None:
    """The entry's own deposition date, from the mmCIF."""
    import gemmi
    for b in doc:
        for item in ("_pdbx_database_status.recvd_initial_deposition_date",
                     "_database_PDB_rev.date_original"):
            v = b.find_value(item)
            if v:
                v = gemmi.cif.as_string(v).strip()
                if len(v) >= 10 and v[4] == "-":
                    return v[:10]
    return None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=str(ROOT / "bench" / "cohort_files"),
                    help="the COHORT directory; the default is the designed "
                         "cohort, not bench/downloads")
    a = ap.parse_args()
    d = pathlib.Path(a.dir)
    if not d.is_dir():
        print(f"  no such directory: {d}")
        print("  NOT A PASS: nothing was measured.")
        return 2

    import gemmi
    from depverdict.checks.metadata import REQUIRED_ITEMS
    from depverdict.run import build_context

    files = sorted(p for p in d.glob("*.cif") if "-SF" not in p.stem.upper())
    if not files:
        print(f"  no model .cif files in {d}")
        print("  NOT A PASS: nothing was measured.")
        return 2

    era = collections.Counter()
    absent = collections.defaultdict(lambda: collections.Counter())
    undated, unreadable = [], []
    # The check itself is called rather than its tag lookup being
    # reimplemented, so the counts below are the check's own answer to "is
    # this requirement satisfied" and cannot drift from it.
    from depverdict.checks import metadata as md
    for p_ in files:
        try:
            doc = gemmi.cif.read(str(p_))
        except Exception:                                   # noqa: BLE001
            unreadable.append(p_.stem)
            continue
        dt = deposition_date(doc)
        if dt is None:
            undated.append(p_.stem)
            e = "undated"
        else:
            e = "from_2008" if dt >= ONEDEP_SF_MANDATE else "pre_2008"
        era[e] += 1
        try:
            ctx = build_context(str(p_), None, None)
            for f in md.required_fields(ctx):
                # The finding's summary names the requirement it is about.
                for label in REQUIRED_ITEMS:
                    if label in f.summary:
                        absent[label][e] += 1
                        break
        except Exception as exc:                            # noqa: BLE001
            unreadable.append(f"{p_.stem} ({type(exc).__name__})")

    print(f"\n  directory : {d}")
    print(f"  entries   : {sum(era.values())}  " +
          ", ".join(f"{k}={v}" for k, v in sorted(era.items())))
    if undated:
        print(f"  undated   : {len(undated)} ({', '.join(undated[:5])}...)")
    print(f"\n  {'requirement':30} {'absent':>7} {'pre_2008':>9} "
          f"{'from_2008':>10} {'evidence under the mandate?'}")
    verdicts = {}
    for req in REQUIRED_ITEMS:
        name = req["name"] if isinstance(req, dict) else str(req)
        c = absent[name]
        tot = sum(c.values())
        modern = c.get("from_2008", 0)
        if era.get("from_2008", 0) == 0:
            v = "no from_2008 entries at all"
        elif modern > 0:
            v = f"YES, {modern} absence(s)"
        else:
            v = "NO, none in from_2008"
        verdicts[name] = (tot, c.get("pre_2008", 0), modern, v)
        print(f"  {name:30} {tot:7} {c.get('pre_2008',0):9} {modern:10}  {v}")

    out = ROOT / "bench" / "required_items_by_era.json"
    out.write_text(json.dumps({
        "directory": str(d), "onedep_sf_mandate": ONEDEP_SF_MANDATE,
        "entries_by_era": dict(era), "undated": undated,
        "absent_by_item_and_era": {k: dict(v) for k, v in absent.items()},
    }, indent=2, sort_keys=True))
    print(f"\n  written: {out}")

    # A magnitude check before any verdict. An item counted as absent from
    # every entry indicates a failed lookup rather than a property of the
    # archive: the real check reports one missing source organism in this
    # cohort, so a count equal to the whole set is not a measurement.
    n = sum(era.values())
    saturated = [k for k, v in absent.items() if sum(v.values()) >= n and n]
    if saturated:
        print(f"  NOT A PASS: {len(saturated)} item(s) are absent from every "
              f"one of {n} entries, which is a broken lookup rather than a "
              f"measurement: {', '.join(saturated)}")
        return 2
    if unreadable:
        print(f"  {len(unreadable)} entry(ies) could not be read and are "
              f"excluded from every count above: "
              f"{', '.join(unreadable[:5])}")

    # Three outcomes, each with its own message: no entry deposited under
    # the mandate, demotions with no absence from 2008 or later, or evidence
    # under the mandate for every item that has an absence.
    if era.get("from_2008", 0) == 0:
        print("  NOT A PASS: this set contains no entry deposited under the "
              "mandate, so it cannot decide any severity. That is a "
              "statement about the set, not about the items.")
        return 2
    unsupported = [k for k, v in verdicts.items() if v[2] == 0 and v[0] > 0]
    if unsupported:
        print(f"  {len(unsupported)} demotion(s) have absences but NONE from "
              f"2008 or later, so they are undecided under the current "
              f"requirement set: {', '.join(unsupported)}")
    else:
        print("  every item with any absence has at least one from a 2008+ "
              "entry, so each demotion has evidence under the mandate.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
