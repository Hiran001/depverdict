#!/usr/bin/env python3
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""Controls for scripts/get_fixture.py.

The fetcher refuses a file that is not the entry the fixture names or not
the size the fixture recorded, so that no suite downstream reports on a
structure other than the one the record describes. Each refusal is planted
and asserted here: an atom count the file does not have, a different entry
identifier, and a truncated download.

The controls copy the fixture file into a temporary directory first, because
`verify_model` deletes what it rejects.

When the fixture data is absent the file reports NOT RUN and exits 2. The
data is not committed, so on a fresh clone there is nothing to copy, and a
control that cannot reach its input is neither a pass nor a failure. The
mutation-coverage scan records a suite exiting 2 as constraining nothing and
counts a suite exiting 0 among those that took part, so the exit status
decides whether the coverage denominator includes this suite. Run
`python3 scripts/get_fixture.py` first.

Run: python3 -I tests/test_get_fixture.py
"""
from __future__ import annotations

import json
import pathlib
import shutil
import sys
import tempfile

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT))

import get_fixture as gf          # noqa: E402


def planted(fn, what: str) -> tuple:
    """Run a call that must raise SystemExit, and say whether it did."""
    try:
        fn()
    except SystemExit as exc:
        return True, f"refused: {str(exc)[:88]}"
    return False, f"ACCEPTED {what}, which it must not"


def main() -> int:
    fixture = ROOT / "tests" / "refine_fixture.json"
    if not fixture.exists():
        # Exit 2 rather than 0: nothing was compared, and the coverage
        # scan counts a suite exiting 0 as one that took part.
        print("NOT RUN: tests/refine_fixture.json is absent. Nothing was "
              "checked, which is not a pass.")
        return 2
    rec = json.loads(fixture.read_text())["chosen"]
    model = ROOT / rec["model"]
    if not model.exists():
        print(f"NOT RUN: {model} is absent. Run "
              f"python3 scripts/get_fixture.py first. Nothing was checked, "
              f"which is not a pass.")
        return 2

    results = []
    with tempfile.TemporaryDirectory() as td:
        tmp = pathlib.Path(td)

        # 1. the real file, the real numbers: must be accepted
        a = tmp / "good.cif"
        shutil.copy2(model, a)
        try:
            msg = gf.verify_model(a, rec["entry"], int(rec["n_atoms"]))
            ok = a.exists()
            results.append((ok, f"the correct file is accepted and kept: "
                                f"{msg}"))
        except SystemExit as exc:
            results.append((False, f"the correct file was REFUSED: {exc}"))

        # 2. an atom count the file does not have: must be refused and deleted
        b = tmp / "wrong_count.cif"
        shutil.copy2(model, b)
        ok, msg = planted(
            lambda: gf.verify_model(b, rec["entry"], int(rec["n_atoms"]) + 1),
            "a file whose atom count disagrees with the record")
        results.append((ok and not b.exists(),
                        msg + ("" if not b.exists() else
                               " BUT THE FILE WAS KEPT")))

        # 3. a different entry identifier: must be refused and deleted
        c = tmp / "wrong_entry.cif"
        shutil.copy2(model, c)
        ok, msg = planted(
            lambda: gf.verify_model(c, "9XYZ", int(rec["n_atoms"])),
            "a file declaring a different entry")
        results.append((ok and not c.exists(),
                        msg + ("" if not c.exists() else
                               " BUT THE FILE WAS KEPT")))

        # 4. a truncated download: must be refused before it is kept
        d = tmp / "truncated.cif"
        d.write_bytes(b"not a structure")
        ok, msg = planted(
            lambda: gf.fetch("file://" + str(d), tmp / "dest.cif"),
            "a file far below the size a model takes")
        results.append((ok, msg))

    bad = [m for good, m in results if not good]
    for good, m in results:
        print(f"  {'ok  ' if good else 'FAIL'}  {m}")
    print(f"\n  {len(results)} control(s), {len(bad)} failed")
    print("  WHAT THESE DO NOT CHECK: that the download URL is right, that "
          "the structure-factor file is the right one, or that the entry has "
          "not been revised in a way that leaves the atom count unchanged.")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
