#!/usr/bin/env python3
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""An absent component code is a BLOCKER only from a copy young enough to say so.

`ligand.component_known` reports a code it cannot find. The archive releases
components weekly, so an absence in a copy older than that is evidence about
the copy before it is evidence about the archive, and a BLOCKER drives
`VERDICT: NOT READY`. A released component absent from a stale copy is
indistinguishable from a code that does not exist, so the severity depends
on the copy's age: BLOCKER from a copy young enough to decide the question,
WARNING otherwise. The check's `fix` text states the same limit, and the
severity carries it because a caveat beside a verdict does not change the
verdict.

The arms exercise the two quantities the severity is gated on,
`ccd.age_days` and the bar `ccd.STALE_AFTER_DAYS`. They do not run the
check itself.

The fresh arm is first. A gate on severity narrows a rule only if a young
copy still qualifies, so a copy revised yesterday is required to measure as
1 day old and to fall inside the bar.

An age that cannot be measured counts as not fresh. `ccd.build_date` falls
back to the filesystem time when no component carries a revision date, and
that fallback overstates currency, measured at 36 days on one CCP4
installation.

Run: ./.venv/bin/python -I tests/test_ccd_age_gates_severity.py
"""
from __future__ import annotations

import datetime
import pathlib
import sys
import tempfile

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from depverdict.ligand import ccd as ccdmod          # noqa: E402

results = []


def check(name: str, ok: bool, detail: str = "") -> None:
    results.append(ok)
    print(f"  {'PASS' if ok else 'FAIL'}  {name}{(': ' + detail) if detail else ''}")


def write_ccd(path: pathlib.Path, revision: str | None) -> None:
    """A minimal components.cif defining one component, LIG.

    `revision` is what every component records as its modification date;
    None omits the item entirely, which is the case that forces the
    filesystem-time fallback.
    """
    rev = (f"_chem_comp.pdbx_modified_date   {revision}\n"
           if revision else "")
    path.write_text(
        "data_LIG\n"
        "_chem_comp.id                    LIG\n"
        "_chem_comp.name                  'a component'\n"
        "_chem_comp.formula               'C1'\n"
        "_chem_comp.pdbx_release_status   REL\n"
        + rev +
        "loop_\n"
        "_chem_comp_atom.comp_id\n"
        "_chem_comp_atom.atom_id\n"
        "_chem_comp_atom.type_symbol\n"
        "LIG C1 C\n")


def main() -> int:
    today = datetime.date.today()

    with tempfile.TemporaryDirectory() as td:
        d = pathlib.Path(td)

        # 1. The fresh arm: a young copy still measures as young.
        fresh = d / "fresh.cif"
        write_ccd(fresh, (today - datetime.timedelta(days=1)).isoformat())
        age, why = ccdmod.age_days(fresh)
        check("a copy revised yesterday measures as 1 day old",
              age == 1, f"age={age} ({why})")
        check("and is inside the freshness bar, so an absence there is "
              "decidable",
              age is not None and age <= ccdmod.STALE_AFTER_DAYS,
              f"bar={ccdmod.STALE_AFTER_DAYS}")

        # 2. an old copy measures old
        old = d / "old.cif"
        write_ccd(old, (today - datetime.timedelta(days=60)).isoformat())
        age, why = ccdmod.age_days(old)
        check("a copy revised 60 days ago measures as 60 days old",
              age == 60, f"age={age}")
        check("and is outside the bar, so an absence there is not decidable",
              age is not None and age > ccdmod.STALE_AFTER_DAYS)

        # 3. A copy with no readable date is not fresh. The file's mtime
        #    is now, so a caller trusting mtime would call it current.
        nodate = d / "nodate.cif"
        write_ccd(nodate, None)
        age, why = ccdmod.age_days(nodate)
        check("a copy with no revision date reports an UNMEASURED age "
              "rather than today's",
              age is None, f"age={age} ({why})")
        check("and the reason names the filesystem time as the cause",
              "filesystem" in why or "no readable" in why, why)

        # 4. a missing file is unmeasured, not fresh
        age, why = ccdmod.age_days(d / "absent.cif")
        check("a missing dictionary reports an UNMEASURED age",
              age is None, f"age={age}")

    # 5. and the live copy, reported rather than asserted: its age decides
    #    what a depositor sees today.
    try:
        live = ccdmod.find_ccd()
        age, why = ccdmod.age_days(live)
        state = ("fresh, so an absent code is a BLOCKER"
                 if age is not None and age <= ccdmod.STALE_AFTER_DAYS
                 else "not fresh, so an absent code is a WARNING")
        print(f"\n  the copy in use: {live}")
        print(f"  {age if age is not None else 'unmeasured'} days old "
              f"({why}) -> {state}")
    except Exception as exc:                                # noqa: BLE001
        print(f"\n  no dictionary on this machine: {exc}")
        print("  that arm established nothing and is not counted.")

    print(f"\n  {sum(results)} of {len(results)} controls pass")
    print("  WHAT THIS DOES NOT CHECK: that the bar of "
          f"{ccdmod.STALE_AFTER_DAYS} days is the right one. It is the "
          "archive's release cadence, not a measurement, and it is the "
          "number to argue about.")
    return 0 if all(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
