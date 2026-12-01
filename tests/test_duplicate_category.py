#!/usr/bin/env python3
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""`format.duplicate_category` reports a split category and no look-alike.

The check looks for a category whose items are not contiguous within a data
block, which happens when successive tools each append their own items. It
reads raw text, because a CIF parser merges the runs and the phenomenon
disappears.

Reading raw text admits false positives. Three shapes are held here as arms
on which the check stays silent at any severity:

  - an ordinary multi-block mmCIF carrying its own `_cell` in each block.
    Categories are counted per data block, because counting across blocks
    would report one finding per shared category on every such file;
  - a `;`-delimited value whose lines begin with underscores, which are part
    of the value and not items;
  - a loop header declaring the items of one category.

CIF imposes no ordering on tag-value pairs inside a data block, so a single
`_struct.title` between two `_cell` items is legal and gemmi reads the cell
back correctly. That shape is a category in two runs inside one block, the
same as the non-contiguous case, so it is reported, at the same severity.

The severity is BLOCKER, and the controls assert it. The deposition system
refuses a coordinate file carrying a split `_chem_comp` on upload, with
"Read file failed: Warning - Duplicate category name chem_comp", and the
upload reports "File upload failed", so the file does not reach validation.
A finding of this severity on a valid file leads a depositor to discount
the report, so the silent arms belong to the same control.

Scope: one rejection has been observed, for a split `_chem_comp` that a
refinement appended to its own output. Whether the deposition system
refuses every non-contiguous category is not established.

Run: ./.venv/bin/python -I tests/test_duplicate_category.py
"""
from __future__ import annotations

import pathlib
import sys
import tempfile

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from depverdict.checks.format import duplicate_category      # noqa: E402
from depverdict.checks.registry import Context, BLOCKER       # noqa: E402

results = []


def check(name: str, ok: bool, detail: str = "") -> None:
    results.append(ok)
    print(f"  {'PASS' if ok else 'FAIL'}  {name}{(': ' + detail) if detail else ''}")


def run(text: str):
    """The check's findings, and whether gemmi parses the same bytes.

    Both are returned, because a BLOCKER on a file that does not parse is
    not a false positive. Each arm confirms that its fixture parses before
    it reads the findings.
    """
    import gemmi
    with tempfile.TemporaryDirectory() as td:
        p = pathlib.Path(td) / "m.cif"
        p.write_text(text)
        try:
            gemmi.cif.read(str(p))
            parses = True
        except Exception:                                   # noqa: BLE001
            parses = False
        ctx = Context()
        ctx.raw_model = text
        ctx.model_path = str(p)
        return parses, duplicate_category(ctx)


LEGAL_INTERLEAVE = """data_test
_entry.id                TEST
_cell.length_a           60.0
_cell.angle_alpha        90.0
_struct.title            'a legal item between two cell items'
_cell.angle_beta         90.0
"""

TWO_BLOCKS = """data_one
_entry.id        ONE
_cell.length_a   60.0
data_two
_entry.id        TWO
_cell.length_a   70.0
"""

TEXT_FIELD = """data_test
_entry.id   TEST
_cell.length_a  60.0
_struct.title
;a value whose lines begin with underscores
_refine.foo 1
_cell.bar 2
;
"""

LOOP_HEADER = """data_test
_entry.id  TEST
loop_
_atom_site.id
_atom_site.type_symbol
1 C
2 N
_cell.length_a 60.0
"""

NON_CONTIGUOUS = """data_test
_cell.length_a 60.0
loop_
_atom_site.id
1
_cell.length_b 68.0
"""


def main() -> int:
    # --- the arms on which the check stays silent ----------------------
    # Tag-value interleaving inside one data block is not in this set. It
    # is structurally the same as the NON_CONTIGUOUS fixture below, `_cell`
    # in two runs inside one block, so an implementation cannot be silent
    # on one and report the other. Non-contiguity inside a block is
    # reported at BLOCKER, with text quoting the upload rejection that
    # establishes the consequence.
    for label, text in (("an ordinary multi-block mmCIF", TWO_BLOCKS),
                        ("a ';' value whose lines begin with underscores",
                         TEXT_FIELD),
                        ("a loop header declaring one category's items",
                         LOOP_HEADER)):
        parses, out = run(text)
        check(f"gemmi parses the fixture: {label}", parses)
        check(f"and the check says nothing about it", not out,
              "; ".join(f"[{f.severity}] {f.summary}" for f in out))

    # --- interleaving is reported, at BLOCKER ------------------------
    parses, out = run(LEGAL_INTERLEAVE)
    check("gemmi parses the interleaved fixture", parses)
    check("and interleaving is reported, since it is the same shape as a "
          "non-contiguous category", bool(out))
    if out:
        check("at BLOCKER, on the observed upload rejection", out[0].severity == BLOCKER,
              str(out[0].severity))

    # --- the arm on which the check reports. Without it the silent arms
    #     above would be satisfied by a check that never reports anything.
    parses, out = run(NON_CONTIGUOUS)
    check("gemmi parses the non-contiguous fixture", parses)
    check("and the check DOES report it", bool(out),
          "a check silent on every fixture would satisfy the arms above")
    if out:
        f = out[0]
        # BLOCKER, because the deposition system refuses such a file on
        # upload. The severity follows that measured consequence.
        check("at BLOCKER, on the observed upload rejection",
              f.severity == BLOCKER, str(f.severity))
        check("and it names the rejection rather than speculating",
              "Duplicate category name" in f.evidence
              or "refuses" in f.evidence, f.evidence[:120])
        check("and the fix names the real remedy for a refinement's "
              "appended dictionary",
              "supplied separately" in f.fix, f.fix[:120])
        check("and the summary says non-contiguous rather than split into "
              "separate blocks",
              "non-contiguous" in f.summary, f.summary)

    print(f"\n  {sum(results)} of {len(results)} controls pass")
    print("  WHAT THIS DOES NOT CHECK: every shape the deposition system "
          "refuses. ONE rejection has been observed, for a split "
          "_chem_comp a refinement appended to its own output, and the "
          "severity rests on it. Whether every non-contiguous category is "
          "refused is not established, so a file flagged here is known to "
          "be worth fixing and is not known to be that same case.")
    return 0 if all(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
