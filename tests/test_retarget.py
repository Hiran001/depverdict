#!/usr/bin/env python3
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""Controls for retargeting a dictionary onto a model's atom names.

The atom count is checked as well as the atom names. A postcondition
asserting "every atom id in the output is one the reference defines" is
satisfied vacuously by an empty loop, so on its own it would pass over an
output that had lost its atoms.
"""
from __future__ import annotations

import pathlib
import sys
import tempfile

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))
from depverdict.ligand import reference as R  # noqa: E402
from depverdict.ligand.retarget import retarget, CannotRetarget  # noqa: E402
from test_reference_disagreement import write, ATOMS, BONDS_OWN, ANGLES_OWN  # noqa: E402

results = []


def check(name, ok, detail=""):
    results.append(bool(ok))
    print(f"  {'PASS' if ok else 'FAIL'}  {name}{(': ' + detail) if detail else ''}")


def main():
    with tempfile.TemporaryDirectory() as td:
        # the model's dictionary: four heavy atoms, no hydrogens
        ref = write(td, "ref.cif",
                    [("C01", "C"), ("C02", "C"), ("N03", "N"), ("S04", "S")],
                    [("C01", "C02", 1.530, 0.015),
                     ("C02", "N03", 1.470, 0.012),
                     ("N03", "S04", 1.725, 0.015)],
                    [("C01", "C02", "N03", 110.5, 1.8)])
        # the candidate: same molecule, different names, plus hydrogens
        cand = write(td, "cand.cif",
                     [("CA", "C"), ("CB", "C"), ("NX", "N"), ("SY", "S"),
                      ("HA1", "H"), ("HA2", "H")],
                     [("CA", "CB", 1.486, 0.010),
                      ("CB", "NX", 1.471, 0.009),
                      ("NX", "SY", 1.616, 0.011),
                      ("CA", "HA1", 0.970, 0.020),
                      ("CA", "HA2", 0.970, 0.020)],
                     [("CA", "CB", "NX", 117.05, 1.2),
                      ("HA1", "CA", "CB", 109.0, 2.0)])
        out = pathlib.Path(td) / "out.cif"

        r = retarget(cand, ref, out, comp_id="A1XYZ")
        check("the output declares exactly the reference's atoms",
              r["atoms_in_output"] == 4, str(r["atoms_in_output"]))
        check("and the same bonds, bond for bond",
              r["bonds_in_output"] == 3, str(r["bonds_in_output"]))
        check("the hydrogens and their rows are dropped and counted",
              r["rows_dropped"].get("_chem_comp_atom.") == 2
              and r["rows_dropped"].get("_chem_comp_bond.") == 2
              and r["rows_dropped"].get("_chem_comp_angle.") == 1,
              str(r["rows_dropped"]))

        # the names are the model's, so no mapping is needed downstream
        check("every atom name is the model's",
              set(R.graph(out)[0]) == set(R.graph(ref)[0]),
              str(sorted(R.graph(out)[0])))
        # The candidate's target values are unchanged by the rename. A
        # changed value would not show in the names, so the values are
        # compared.
        b = R.bonds(out)
        check("and the candidate's targets are preserved exactly",
              b[frozenset(("N03", "S04"))][0] == 1.616
              and b[frozenset(("C01", "C02"))][0] == 1.486,
              str({"-".join(sorted(k)): v[0] for k, v in b.items()}))
        a = R.angles(out)
        check("including the angles",
              a[("C02", frozenset(("C01", "N03")))][0] == 117.05)
        # the component id, in every place it is written
        import gemmi
        doc = gemmi.cif.read(str(out))
        ids = {gemmi.cif.as_string(row[0])
               for blk in doc for row in blk.find("_chem_comp.", ["id"])}
        blocks = {blk.name for blk in doc}
        check("the component id is set, and the block name agrees with it",
              ids == {"A1XYZ"} and "comp_A1XYZ" in blocks,
              f"{ids}, blocks {sorted(blocks)}")

        # strict mode refuses rather than dropping rows
        try:
            retarget(cand, ref, pathlib.Path(td) / "s.cif",
                     comp_id="A1XYZ", strict=True)
            check("strict refuses when rows would be dropped", False,
                  "it wrote a file")
        except CannotRetarget as e:
            check("strict refuses when rows would be dropped",
                  "nothing is written" in str(e))

        # a different molecule cannot be retargeted
        other = write(td, "other.cif",
                      [("C1", "C"), ("O1", "O")],
                      [("C1", "O1", 1.43, 0.01)])
        try:
            retarget(other, ref, pathlib.Path(td) / "o.cif", comp_id="A1XYZ")
            check("a different molecule refuses", False, "it wrote a file")
        except R.CannotCompare as e:
            check("a different molecule refuses rather than part-mapping",
                  "same molecule" in str(e) or "isomorphism" in str(e))

        # The vacuous-postcondition arm, reached through `verify_output`
        # rather than through `retarget`. `map_atoms` refuses a composition
        # mismatch before `retarget` can produce a short atom loop, so no
        # input to `retarget` reaches the count check. Calling
        # `verify_output` on a crafted file exercises it.
        from depverdict.ligand.retarget import verify_output
        short = write(td, "short.cif",
                      [("C01", "C"), ("C02", "C")],
                      [("C01", "C02", 1.486, 0.010)])
        try:
            verify_output(short, ref)
            check("a short atom loop is refused on the COUNT", False,
                  "it passed, which is the vacuous postcondition")
        except CannotRetarget as e:
            check("a short atom loop is refused on the COUNT, not passed "
                  "because every surviving name is valid",
                  "declares 2 atom(s)" in str(e)
                  and "vacuously" in str(e), str(e)[:100])
        # and the same function accepts the real output, so it can pass too
        v = verify_output(out, ref)
        check("and the same check accepts a correct file",
              v["atoms_in_output"] == 4 and v["bonds_in_output"] == 3)

    print(f"\n  {sum(results)} of {len(results)} controls pass")
    print("  WHAT THIS DOES NOT CHECK: that a refinement accepts the file. "
          "It checks the file names what the model names and carries the "
          "candidate's targets; whether REFMAC reads it is a separate "
          "question and needs REFMAC.")
    return 0 if all(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
