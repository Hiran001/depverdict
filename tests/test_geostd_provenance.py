#!/usr/bin/env python3
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""Which geostd answers is reported, and an absence is not a pass.

The esd a restraint library supplies is the denominator of every
geometry Z-score. A machine carrying both CCP4 and Phenix carries two
geostd copies. Over the components they share, the two differ on bond
distance or its esd for about a thousand and on angle value or esd for
several hundred, and one holds many thousands of components the other
lacks. A sigma computed against one copy is therefore not interchangeable
with the same sigma computed against the other, and the copy that
answered is part of a verdict's provenance.

Exit 0 every control passed, 1 one or more failed, 2 could not run.
"""
from __future__ import annotations

import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

try:
    from depverdict.geometry import geostd                       # noqa: E402
except Exception as exc:                                       # noqa: BLE001
    print(f"COULD NOT RUN: {type(exc).__name__}: {exc}")
    raise SystemExit(2)

results = []


def check(name: str, ok, detail: str = "") -> None:
    results.append((name, bool(ok), detail))
    print(f"  {'PASS' if ok else 'FAIL'}  {name}"
          + (f": {detail}" if detail and not ok else ""))


def main() -> int:
    """Run every control. 0 all passed, 1 one or more failed."""
    r = geostd.report()

    # 1. The report carries the same fields whatever is installed, so a
    #    runner with no library reads a report rather than catching an
    #    exception.
    check("the report declares every field whatever is installed",
          all(k in r for k in ("found", "n", "multiple", "usable")),
          str(sorted(r)))
    check("and n agrees with the list it describes",
          r["n"] == len(r["found"]), f"n={r['n']} list={len(r['found'])}")
    check("and multiple is exactly whether there is more than one",
          r["multiple"] == (r["n"] > 1), str(r["multiple"]))

    # 2. An absence is not a pass. With no library the geometry arm
    #    cannot run. That is a different statement from it running
    #    against a known one, so `usable` is False.
    saved_roots = geostd._roots
    try:
        geostd._roots = lambda: []
        empty = geostd.report()
        check("with NO geostd installed, usable is False",
              empty["usable"] is False, str(empty))
        check("and it reports none found rather than raising",
              empty["n"] == 0 and empty["found"] == [], str(empty))
        check("and multiple is False, not merely falsy-by-accident",
              empty["multiple"] is False, str(empty["multiple"]))
    finally:
        geostd._roots = saved_roots

    # 3. The `multiple` flag is set by two copies. It is the condition
    #    for the warning that a sigma depends on which copy answered. The
    #    two roots do not exist, so each counts no components and neither
    #    is usable.
    try:
        geostd._roots = lambda: [pathlib.Path("/nonexistent/a"),
                                 pathlib.Path("/nonexistent/b")]
        two = geostd.report()
        check("two installed copies set multiple",
              two["multiple"] is True, str(two["multiple"]))
        check("and a copy with no components is not called usable",
              two["usable"] is False, str(two))
    finally:
        geostd._roots = saved_roots

    # 4. The copies are ordered by component count, so the first row
    #    does not depend on the order in which they were found.
    if len(r["found"]) > 1:
        counts = [x["components"] for x in r["found"]]
        check("the copies are ordered by component count",
              counts == sorted(counts, reverse=True), str(counts))
    else:
        print("  NOT APPLICABLE  the ordering arm: fewer than two copies "
              "are installed here, so nothing was compared. This is not "
              "a pass.")

    bad = [n for n, ok, _ in results if not ok]
    print()
    print(f"  {len(results) - len(bad)} of {len(results)} control(s) passed")
    print("  WHAT THIS DOES NOT ESTABLISH: that the copy reported is the "
          "RIGHT one, or that the judge uses it. It establishes that the "
          "choice is named, that a second copy is reported beside it, and "
          "that having none is reported as unusable rather than as a pass.")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
