#!/usr/bin/env python3
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""What a depositor still has to supply, divided by who can close it.

A deposition report is a verdict on a model. A depositor reading it to
answer "what do I still need?" has to assemble that list out of
findings spread across four severity sections, and the items are not
the same kind of thing: one is a file a tool can use, one is a question
only the depositor can answer, and one is a file they already have.
`needs` divides the list into those three groups.

The arms below test the division rather than the count. An item in the
wrong group sends a depositor looking for a file that does not exist,
or waiting on an answer a tool could have derived.

Exit 0 every control passed, 1 one or more failed, 2 could not run.
"""
from __future__ import annotations

import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

try:
    from depverdict import needs as N
    from depverdict.checks.metadata import PROVENANCE, REQUIRED_ITEMS
except Exception as exc:                                   # noqa: BLE001
    print(f"COULD NOT RUN: {type(exc).__name__}: {exc}")
    raise SystemExit(2)

results = []


def check(name, ok, detail=""):
    results.append((name, bool(ok), detail))
    print(f"  {'PASS' if ok else 'FAIL'}  {name}"
          + (f": {detail}" if detail and not ok else ""))


def f(check_name, summary="", severity="WARNING"):
    """A finding shaped like the registry's own.

    The fixture always carries a severity. The registry produces no
    finding without one, and `_lists` treats an unrecognised severity
    as listing: a severity outside the closed enumeration means the
    finding was built by hand or by something that does not agree with
    the registry, and neither establishes that nothing is needed. A
    fixture with no severity would therefore match every row's
    severity gate, including rows that apply only at `UNCHECKED`, and
    `density.unsupported_atoms` would ask for the map at a severity
    where it is a verdict. The default of `WARNING` keeps these
    fixtures on the path a real finding takes.
    """
    return {"check": check_name, "summary": summary,
            "severity": severity}


def main() -> int:
    """Run every control. 0 all passed, 1 one or more failed."""

    # 1. Every required item has a declared provenance. Without one an
    #    item added later would be absent from the list a depositor
    #    works from, or would land in the wrong group.
    missing = sorted(set(REQUIRED_ITEMS) - set(PROVENANCE))
    check("every required metadata item declares who can supply it",
          not missing, f"no provenance declared for: {missing}")
    unknown = sorted(set(PROVENANCE) - set(REQUIRED_ITEMS))
    check("and the provenance table names no item that does not exist",
          not unknown, f"declared but not required: {unknown}")

    # 2. The division. A sequence is a file; an organism is a question.
    d = N.needs([f("entity.seqres_present"),
                 f("metadata.required_fields", "source organism is not recorded"),
                 f("metadata.required_fields", "wavelength is not recorded")])
    check("a sequence lands in SUPPLY A FILE",
          any("sequence" in r["item"] for r in d["supply_a_file"]),
          str(d["supply_a_file"]))
    check("an organism lands in ANSWER A QUESTION",
          any("organism" in r["item"] for r in d["answer_a_question"]),
          str(d["answer_a_question"]))
    check("a wavelength lands in FIND A FILE",
          any("wavelength" in r["item"] for r in d["find_a_file"]),
          str(d["find_a_file"]))
    check("and the total equals the three groups",
          d["n"] == sum(len(d[k]) for k in
                        ("supply_a_file", "answer_a_question",
                         "find_a_file")))

    # 3. Every row says what raised it, so a depositor who disputes an
    #    item can go to the check that asked for it.
    rows = (d["supply_a_file"] + d["answer_a_question"] + d["find_a_file"])
    check("every row names the check that raised it",
          all(r.get("raised_by") for r in rows), str(rows))

    # 4. A judgement on the model is not an item to supply. Atoms at
    #    zero occupancy and unsupported residues are not things to fetch.
    d2 = N.needs([f("format.occupancy", "88 atom(s) at occupancy 0"),
                  f("density.unsupported_atoms", "9 residue(s)")])
    check("a judgement on the model does not enter the list",
          d2["n"] == 0, str(d2))

    # 5. ON NOTHING: an empty finding set gives an empty list, and the
    #    text says that the list is not a verdict.
    d3 = N.needs([])
    check("an empty finding set produces an empty list", d3["n"] == 0)
    t = N.text(d3)
    check("and the empty list says it is NOT a verdict",
          "not a verdict" in t.lower(), t[:80])

    # 6. An item with no declared provenance is not dropped. It stays
    #    in the list and says that its provenance is unrecorded.
    saved = dict(PROVENANCE)
    try:
        PROVENANCE.pop("wavelength", None)
        d4 = N.needs([f("metadata.required_fields",
                        "wavelength is not recorded")])
        check("an item with no declared provenance still appears",
              d4["n"] == 1, str(d4))
        check("and it says the provenance is unrecorded",
              any("no provenance" in r["why"]
                  for r in d4["answer_a_question"]),
              str(d4["answer_a_question"]))
    finally:
        PROVENANCE.clear()
        PROVENANCE.update(saved)

    # 7. The text names all three groups when all three are present.
    t2 = N.text(d)
    for head in ("SUPPLY A FILE", "ANSWER A QUESTION", "FIND A FILE"):
        check(f"the text names {head}", head in t2)

    bad = [n for n, ok, _ in results if not ok]
    print()
    print(f"  {len(results) - len(bad)} of {len(results)} control(s) passed")
    print("  WHAT THIS DOES NOT ESTABLISH: that the list is complete. It "
          "covers items a depositor supplies, and a model that supplies "
          "every one of them can still be refused on its own merits.")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
