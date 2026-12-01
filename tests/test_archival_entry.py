#!/usr/bin/env python3
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""`format.archival_entry` fires on a real accession, not on a placeholder.

The check fires on an issued accession or a real release date, not on the
presence of `_database_2.database_code` or a `_database_PDB_rev` date. A
file prepared by `pdb_extract` for a new deposition carries
`_database_2.database_code XXXX`, `pdbx_database_accession pdb_0000xxxx`
and `_database_PDB_rev.date ?`. Those placeholders are present because
no accession has been issued, so such a file is not reported as an entry
already in the PDB archive and its readiness verdict is not
`ALREADY_DEPOSITED`.

The placeholder and a real accession have the same shape in the extended
form, `pdb_0000xxxx` against `pdb_00001abc`, so a pattern over the whole
string accepts both. The test reaches the four characters that are the
id and requires the first to be a digit 1 to 9.

ON AN EMPTY OR PLACEHOLDER-ONLY INPUT: SILENT. A file carrying
placeholders alone is the ordinary input to this package, so the check
says nothing on it. The arm below demonstrates the silence.

Exit 0 all arms pass, 1 an arm failed.
"""
from __future__ import annotations

import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from depverdict.checks.format import _real_accession, archival_entry  # noqa
from depverdict.report import verdict                                 # noqa

results = []


def check(label, got, want):
    ok = got == want
    results.append(ok)
    print(f"  {'PASS' if ok else 'FAIL'}  {label}"
          f"{'' if ok else f': got {got!r}, expected {want!r}'}")


class FakeCif:
    """Only what the check reads: a column lookup over a dict."""

    def __init__(self, cols):
        self._cols = cols

    def column(self, category, tag):
        return self._cols.get((category, tag), [])


class Ctx:
    def __init__(self, cols):
        self.cif = FakeCif(cols)
        self.model_path = "fake.cif"


def main() -> int:
    # 1. The placeholder forms, each of which is refused.
    for bad in ("XXXX", "xxxx", "pdb_0000xxxx", "PDB_0000XXXX", "?", ".",
                "", "   ", "0ABC", "abcd"):
        check(f"{bad!r} is not an accession", _real_accession(bad), False)
    # `0ABC` is refused because a PDB id does not begin with zero, and
    # `abcd` because it does not begin with a digit at all.

    # 2. The real forms, each of which is accepted. Without this arm a
    # function that always returned False would satisfy the refusals above.
    for good in ("1ABC", "7xyz", "4HHB", "pdb_00001abc", "PDB_00004HHB"):
        check(f"{good!r} is an accession", _real_accession(good), True)

    # 3. The check itself, on a file shaped like pdb_extract's output.
    placeholder = Ctx({
        ("_database_2", "database_code"): ["XXXX"],
        ("_database_2", "pdbx_database_accession"): ["pdb_0000xxxx"],
        ("_database_PDB_rev", "date"): ["?"],
    })
    check("a pdb_extract file for a NEW deposition is silent",
          archival_entry(placeholder), [])

    # 4. A released entry still fires. This arm separates the placeholder
    # rule from a check that never fires.
    released = Ctx({
        ("_database_2", "database_code"): ["4HHB"],
        ("_pdbx_audit_revision_history", "revision_date"):
            ["1989-10-15", "2009-02-24"],
    })
    out = archival_entry(released)
    check("a released entry still raises exactly one finding", len(out), 1)
    if out:
        check("at INFO", out[0].severity.name
              if hasattr(out[0].severity, "name") else out[0].severity,
              "INFO")
        check("naming the EARLIEST release date",
              "1989-10-15" in out[0].summary, True)
        check("and the accession", "4HHB" in out[0].summary, True)
        check("and not the word 'unknown' in place of the release date",
              "unknown" in out[0].summary, False)

    # 5. A date alone is enough, because a released entry is released
    # whatever its id column holds.
    date_only = Ctx({
        ("_database_2", "database_code"): ["XXXX"],
        ("_database_PDB_rev", "date"): ["2001-07-04"],
    })
    check("a real release date alone still fires",
          len(archival_entry(date_only)), 1)

    # 6. The verdict follows: with a blocker present and no archival
    # finding the state is NOT_READY and not ALREADY_DEPOSITED.
    from depverdict.checks.registry import REQUIRED
    res = {"findings": [{"check": "metadata.required_fields",
                         "severity": "REQUIRED", "summary": "x"}],
           "counts": {"REQUIRED": 1}, "inputs_intact": True}
    check("with no archival finding the state is NOT_READY",
          verdict(res)["state"], "NOT_READY")
    res2 = {"findings": [
        {"check": "format.archival_entry", "severity": "INFO",
         "summary": "this is an entry already in the PDB archive "
                    "(first released 1989-10-15), accession 4HHB"},
        {"check": "metadata.required_fields", "severity": "REQUIRED",
         "summary": "x"}],
        "counts": {"INFO": 1, "REQUIRED": 1}, "inputs_intact": True}
    check("and with one it is ALREADY_DEPOSITED",
          verdict(res2)["state"], "ALREADY_DEPOSITED")

    passed = sum(1 for r in results if r)
    print(f"\n  {passed} of {len(results)} controls pass")
    print("  WHAT THIS DOES NOT CHECK: that an accession shaped like a PDB "
          "id is one the archive actually holds, which needs the archive. "
          "It separates an issued id from the placeholder written before "
          "one exists, which is the distinction the verdict turns on.")
    return 0 if passed == len(results) else 1


if __name__ == "__main__":
    sys.exit(main())
