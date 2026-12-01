# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""A shipped docstring agrees with the measurement it refers to.

`depverdict/geometry/rotamer_lib.py` explains why the decision does not take
candidate conformations from the library snapshot, and that explanation
refers to whether the library's distributions separate the evaluator's
verdicts. `bench/measure_torsion_definitions.py` measures it and writes
`bench/torsion_definitions.json`.

A docstring and a record are two artefacts, and this control is the one
that reads both. It looks in the shipped module and in the generator for
each phrase in `CLAIMS` and compares what the phrase implies with
`separation.ranges_overlap` in the record.

On a missing record this control is SILENT and exits 0. That outcome is
not a pass for the claim. The record is gitignored and absent from a
clone, so a failure there would be raised against correct work. The
control reports that nothing was compared, names the absent file, and
prints the number of comparisons made in either case.

Scope: the control matches phrases. A sentence whose wording is not in
`CLAIMS` is not compared, and whether the record is right is not assessed.

Run: ./.venv/bin/python -I tests/test_docstring_matches_the_record.py
Exit 0 they agree or the record is absent. Exit 1 they disagree, the
record carries no `separation.ranges_overlap`, or neither file carries a
phrase in `CLAIMS`.
"""
from __future__ import annotations

import json
import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

REC = ROOT / "bench" / "torsion_definitions.json"
SHIPPED = ROOT / "depverdict" / "geometry" / "rotamer_lib.py"
GENERATOR = ROOT / "bench" / "measure_torsion_definitions.py"

#: The claim, as a phrase each document may carry, and the value of
#: `separation.ranges_overlap` it is consistent with. A document carrying
#: a phrase that implies the other value fails the control.
CLAIMS = (
    ("the ranges do not overlap", False),
    ("THE RANGES DO NOT OVERLAP", False),
    ("the ranges overlap, so it would not", True),
    ("Where the ranges overlap, no threshold\nreproduces", True),
)


def main() -> int:
    checked = 0
    bad: list[str] = []
    if not REC.exists():
        print(f"  {REC.relative_to(ROOT)} is absent, so no docstring was "
              f"compared against it. SILENT: the record is gitignored and "
              f"is not expected in a clone.")
        print(f"  0 comparison(s) made, which is not a pass for the claim.")
        return 0
    rec = json.loads(REC.read_text())
    overlap = rec.get("separation", {}).get("ranges_overlap")
    if overlap is None:
        print(f"  the record carries no `separation.ranges_overlap`, so "
              f"there is nothing to compare. NOT A PASS.")
        return 1
    print(f"  the record says ranges_overlap = {overlap}")
    for path in (SHIPPED, GENERATOR):
        if not path.exists():
            print(f"  {path.name}: absent, not compared")
            continue
        text = path.read_text()
        for phrase, implies in CLAIMS:
            if phrase in text:
                checked += 1
                ok = implies == overlap
                print(f"  {'ok  ' if ok else 'FAIL'}  {path.name}: "
                      f"{phrase!r} implies ranges_overlap = {implies}")
                if not ok:
                    bad.append(f"{path.name} carries {phrase!r}, which "
                               f"implies ranges_overlap = {implies}, while "
                               f"the record says {overlap}")
    print(f"\n  {checked} claim(s) compared, {len(bad)} contradicting the "
          f"record")
    if checked == 0:
        print("  NOT A PASS for the claim: neither file carries a phrase "
              "this control recognises, so a docstring could assert "
              "anything. Add the phrase to CLAIMS or say it in those "
              "words.")
        return 1
    for b in bad:
        print(f"  CONTRADICTION  {b}")
    print("  WHAT THIS DOES NOT CHECK: whether the record is right, or any "
          "sentence whose wording is not in CLAIMS. It matches phrases, so "
          "a docstring that says the same thing in other words is "
          "unchecked.")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
