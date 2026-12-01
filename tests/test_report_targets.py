#!/usr/bin/env python3
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""The report selects the targets, and says what it could not select.

`geometry.fix.propose` takes an outlier list and does not decide it. The
restraint library's measurement answers "what does the library call an
outlier". `targets_from_report` supplies the other list, what the archive
flagged.

The accounting is the denominator. A count of converted rows alone would
hide every row that was dropped, so each reason for skipping one is counted
separately and the parts sum to the rows read. A row is skipped where:

* the model gives its residue more than one conformation. A row names no
  alternate conformation, so such a residue cannot be targeted from the
  row alone;
* the model has no residue at the position the row names;
* the model's residue type at that position differs from the row's.

A planarity row is converted and counted separately. It names a group
rather than atoms, so it becomes a whole-component idealisation, a larger
move than the row describes.

Exit status: 0 every control passed, 1 one or more failed.

Run: ./.venv/bin/python -I tests/test_report_targets.py
"""
from __future__ import annotations

import pathlib
import sys
import tempfile

import gemmi

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from depverdict.diagnose import valreport_pdf as vp       # noqa: E402
from depverdict.geometry import fix as F                  # noqa: E402

results = []


def check(name: str, ok, detail: str = "") -> None:
    results.append(bool(ok))
    print(f"  {'PASS' if ok else 'FAIL'}  {name}"
          + (f": {detail}" if detail else ""))


def model_with(spec) -> gemmi.Structure:
    """spec: (chain, seqid, resname, [(atom, altloc), ...])."""
    st = gemmi.Structure()
    st.cell = gemmi.UnitCell(50, 50, 50, 90, 90, 90)
    st.spacegroup_hm = "P 1"
    m = gemmi.Model("1")
    chains: dict = {}
    for i, (cname, seqid, resname, atoms) in enumerate(spec):
        ch = chains.setdefault(cname, gemmi.Chain(cname))
        r = gemmi.Residue()
        r.name, r.seqid = resname, gemmi.SeqId(seqid, " ")
        for j, (nm, alt) in enumerate(atoms):
            a = gemmi.Atom()
            a.name, a.element = nm, gemmi.Element("C")
            a.altloc = alt
            a.pos = gemmi.Position(float(i) * 5, float(j), 0.0)
            a.occ, a.b_iso = 1.0, 20.0
            r.add_atom(a)
        ch.add_residue(r)
    for ch in chains.values():
        m.add_chain(ch)
    st.add_model(m)
    st.setup_entities()
    return st


#: gemmi stores "no alternative conformation" as the NUL character and
#: refuses the empty string, so the fixture writes what gemmi writes.
NONE = "\0"
PLAIN = [("N", NONE), ("CA", NONE), ("C", NONE), ("O", NONE), ("CB", NONE)]
TWO_CONFORMERS = [("N", NONE), ("CA", NONE), ("C", NONE), ("O", NONE),
                  ("CB", "A"), ("CB", "B")]


def _targets(report_text: str, st):
    real = vp.to_text
    vp.to_text = lambda _p: report_text
    try:
        return F.targets_from_report("<r>", st)
    finally:
        vp.to_text = real


BOND_ROW = ("All (1) bond length outliers are listed below:\n\n"
            " Mol Chain Res Type Atoms Z Observed Ideal\n"
            "  1   A   1   ALA  CA-CB  -8.99  1.16  1.51\n")


def a_bond_row_becomes_a_bond_operation() -> None:
    st = model_with([("A", 1, "ALA", PLAIN)])
    rows, acc = _targets(BOND_ROW, st)
    check("one row read and one converted",
          acc["rows_read"] == 1 and acc["converted"] == 1, acc)
    check("the atom string is split into the pair the row names",
          rows and rows[0]["atoms"] == ["CA", "CB"],
          rows[0] if rows else rows)
    ops = F.propose(rows)
    check("and it proposes a bond operation at that residue",
          len(ops) == 1 and ops[0]["op"] == "bond"
          and ops[0]["chain"] == "A" and ops[0]["seqid"] == 1, ops)


def an_angle_row_becomes_an_angle_operation() -> None:
    text = ("All (1) bond angle outliers are listed below:\n\n"
            " Mol Chain Res Type Atoms Z Observed Ideal\n"
            "  1   A   1   ALA  N-CA-C  5.13  116.95  109.26\n")
    st = model_with([("A", 1, "ALA", PLAIN)])
    rows, acc = _targets(text, st)
    ops = F.propose(rows)
    check("a three-atom row is split into three",
          rows and rows[0]["atoms"] == ["N", "CA", "C"],
          rows[0] if rows else rows)
    check("and N-CA-C is proposed as tau rather than a general angle",
          len(ops) == 1 and ops[0]["op"] == "tau", ops)


def an_alternate_conformation_is_skipped_and_counted() -> None:
    """A row names no conformer. Choosing one would move atoms the report
    did not identify, so the row is counted and no operation is made."""
    st = model_with([("A", 1, "ALA", TWO_CONFORMERS)])
    rows, acc = _targets(BOND_ROW, st)
    check("the row is read", acc["rows_read"] == 1, acc)
    check("and it is not converted",
          acc["converted"] == 0 and rows == [], (acc["converted"], rows))
    check("and the reason is counted as the alternate conformation",
          acc["skipped_alternate_conformation"] == 1, acc)
    check("and the example names the conformers found",
          any("'A'" in e and "'B'" in e for e in acc["examples_alternate"]),
          acc["examples_alternate"])


def a_residue_absent_from_the_model_is_skipped_and_counted() -> None:
    st = model_with([("A", 2, "ALA", PLAIN)])      # the row names A/1
    rows, acc = _targets(BOND_ROW, st)
    check("a row naming a residue the model lacks is not converted",
          acc["converted"] == 0, acc)
    check("and it is counted as absent from the model",
          acc["skipped_residue_not_in_model"] == 1, acc)


def a_planarity_row_is_a_whole_component_and_says_so() -> None:
    text = ("All (1) planarity outliers are listed below:\n\n"
            " Mol Chain Res Type Group\n"
            "  1   A   1   ALA  Peptide\n")
    st = model_with([("A", 1, "ALA", PLAIN)])
    rows, acc = _targets(text, st)
    check("a planarity row converts", acc["converted"] == 1, acc)
    check("and names no atoms, because the row names a group",
          rows and rows[0]["atoms"] is None, rows[0] if rows else rows)
    check("and it is counted as a whole-component idealisation",
          acc["planarity_as_whole_component"] == 1, acc)
    check("and the report's group is carried as the plane type",
          rows and rows[0].get("plane_type") == "peptide",
          rows[0] if rows else rows)
    # A PEPTIDE PLANE spans two residues and is left for a person, so no
    # operation is proposed. A side-chain plane of a protein residue is
    # projected onto its plane.
    ops = F.propose(rows)
    check("and a peptide plane gets no operation", ops == [], ops)
    side = F.propose([{**rows[0], "plane_type": "sidechain"}]) if rows else []
    check("and a protein side-chain plane is projected",
          [o["op"] for o in side] == ["plane"], side)


def a_row_naming_another_residue_type_is_refused() -> None:
    """A report row naming GLY where the model holds ALA describes another
    model, and converting it would produce a target for atoms the residue
    does not have. A match on position is not evidence that the two files
    are the same structure, and a row whose residue type disagrees is the
    case in which that can be refuted here."""
    text = ("All (1) bond length outliers are listed below:\n\n"
            " Mol Chain Res Type Atoms Z Observed Ideal\n"
            "  1   A   1   GLY  CA-CB  -8.99  1.16  1.51\n")
    st = model_with([("A", 1, "ALA", PLAIN)])
    rows, acc = _targets(text, st)
    check("the row is not converted", not rows, rows)
    check("and it is counted under its own reason",
          acc["skipped_residue_type_differs"] == 1, acc)
    check("with the two names in the example",
          any("GLY" in x and "ALA" in x
              for x in acc.get("examples_type_differs", [])),
          acc.get("examples_type_differs"))
    # The converse, so that the rule is not satisfied by refusing everything.
    text_ok = text.replace("GLY", "ALA")
    rows, acc = _targets(text_ok, st)
    check("the same row naming the model's own residue is converted",
          len(rows) == 1 and acc["skipped_residue_type_differs"] == 0, acc)


def the_accounting_sums_to_the_rows_read() -> None:
    """The parts sum to the rows read, so no row is dropped uncounted."""
    text = ("All (3) bond length outliers are listed below:\n\n"
            " Mol Chain Res Type Atoms Z Observed Ideal\n"
            "  1   A   1   ALA  CA-CB  -8.99  1.16  1.51\n"
            "  1   B   1   ALA  CA-CB  -8.50  1.17  1.51\n"
            "  1   C   9   ALA  CA-CB  -8.10  1.18  1.51\n")
    st = model_with([("A", 1, "ALA", PLAIN),
                     ("B", 1, "ALA", TWO_CONFORMERS)])
    rows, acc = _targets(text, st)
    total = (acc["converted"] + acc["skipped_alternate_conformation"]
             + acc["skipped_residue_not_in_model"]
             + acc["skipped_residue_type_differs"])
    check("every row read is converted or counted under a reason",
          total == acc["rows_read"] == 3, (total, acc["rows_read"]))
    check("one converted, one for a conformer, one absent from the model",
          (acc["converted"], acc["skipped_alternate_conformation"],
           acc["skipped_residue_not_in_model"]) == (1, 1, 1), acc)


def a_converted_row_says_it_came_from_the_report() -> None:
    """A consumer can tell which list an operation came from.

    The two lists can disagree, so an operation is read with its source.
    The source is marked on the row itself rather than inferred from the
    call that made it.

    No restraint library is read here, so the control runs without CCP4.
    Not assessed: the comparison of the report's list with the library's,
    which needs the library.
    """
    st = model_with([("A", 1, "ALA", PLAIN)])
    rows, _ = _targets(BOND_ROW, st)
    check("a row taken from the report is marked as such",
          rows and rows[0].get("from_report") is True,
          rows[0] if rows else rows)
    check("and it carries the report's own Z and observed value, not the "
          "library's",
          rows and rows[0]["z"] == "-8.99" and rows[0]["observed"] == "1.16",
          rows[0] if rows else rows)
    check("and the component is the residue the row names",
          rows and rows[0]["comp"] == "ALA", rows[0] if rows else rows)


def main() -> int:
    for fn in (a_bond_row_becomes_a_bond_operation,
               an_angle_row_becomes_an_angle_operation,
               an_alternate_conformation_is_skipped_and_counted,
               a_residue_absent_from_the_model_is_skipped_and_counted,
               a_planarity_row_is_a_whole_component_and_says_so,
               a_row_naming_another_residue_type_is_refused,
    the_accounting_sums_to_the_rows_read,
               a_converted_row_says_it_came_from_the_report):
        try:
            fn()
        except Exception as e:                               # noqa: BLE001
            check(f"{fn.__name__} ran without an unhandled error", False,
                  f"{type(e).__name__}: {e}")
    bad = [i for i, x in enumerate(results) if x is not True]
    print(f"\n  {len(results) - len(bad)} of {len(results)} report-target "
          f"controls passed")
    print("  WHAT THIS DOES NOT ESTABLISH: that an operation proposed from "
          "a report's row is the right correction, which the acceptance "
          "conditions decide when it is applied. It establishes which rows "
          "become targets, which do not, and that the reasons sum to the "
          "rows read.")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
