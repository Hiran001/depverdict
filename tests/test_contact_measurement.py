#!/usr/bin/env python3
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""A contact is measured per pair, by connectivity, and zero distance is a clash.

Three properties of what the clash measure can see, each with its own case
here. They are tested on constructed geometry rather than on a model, so
the result does not depend on whether a real structure happens to exercise
them.

  per pair       Acceptance compares each contact before and after, keyed
                 by the pair. An operation that removes one deep contact
                 and creates a different shallower one is declined, even
                 though the maximum overlap falls.
  connectivity   A sequence-adjacent residue is excluded only across a
                 peptide bond recognised from the coordinates, and then
                 only for backbone pairs and pairs fewer than four bonds
                 apart. Any other contact with the next residue's side
                 chain is measured, and so is every contact with a residue
                 that carries the next number across a chain break.
  zero distance  Two distinct atoms at one position measure the full
                 overlap of their van der Waals radii.

Run: ./.venv/bin/python -I tests/test_contact_measurement.py
Exit 0 every case holds, 1 any fails.
"""
from __future__ import annotations

import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import gemmi                                                # noqa: E402

failures: list[str] = []
checked = 0


def check(name: str, cond: bool, detail: str = "") -> None:
    global checked
    checked += 1
    print(f"  {'ok  ' if cond else 'FAIL'}  {name}"
          + (f"   [{detail}]" if detail and not cond else ""))
    if not cond:
        failures.append(f"{name}: {detail}")


def atom(name: str, el: str, xyz) -> gemmi.Atom:
    a = gemmi.Atom()
    a.name = name
    a.element = gemmi.Element(el)
    a.pos = gemmi.Position(*xyz)
    a.occ = 1.0
    return a


def residue(name: str, num: int, atoms) -> gemmi.Residue:
    r = gemmi.Residue()
    r.name = name
    r.seqid = gemmi.SeqId(str(num))
    for a in atoms:
        r.add_atom(a)
    return r


def structure(chains: dict) -> gemmi.Structure:
    """A P1 box big enough that symmetry plays no part."""
    st = gemmi.Structure()
    st.spacegroup_hm = "P 1"
    st.cell = gemmi.UnitCell(80, 80, 80, 90, 90, 90)
    model = gemmi.Model("1")
    for cname, residues in chains.items():
        ch = gemmi.Chain(cname)
        for r in residues:
            ch.add_residue(r)
        model.add_chain(ch)
    st.add_model(model)
    st.setup_entities()
    return st


def main() -> int:
    from depverdict.geometry import fix

    # ------------------------------------------------ zero distance
    # Two carbons of different residues at the same coordinates. Their van
    # der Waals sum is 3.40 A, so the overlap is the whole of it.
    r1 = residue("ALA", 10, [atom("CB", "C", (10, 10, 10))])
    r2 = residue("ALA", 40, [atom("CB", "C", (10, 10, 10))])
    st = structure({"A": [r1], "B": [r2]})
    m = fix._overlaps(st, list(st[0]["A"][0]), st[0]["A"][0],
                      chain_name="A")
    worst = max(m.values(), default=0.0)
    check("two distinct atoms at one position are the deepest clash there "
          "is, not an absent one",
          worst > 3.0, f"worst overlap {worst}")

    # ------------------------------------------------- connectivity
    # Residues 10 and 11 of one chain, not linked: their C and N are 6 A
    # apart, which is a chain break. A side-chain contact between them is
    # measured.
    a10 = residue("ALA", 10, [atom("N", "N", (0, 0, 0)),
                              atom("CA", "C", (1.5, 0, 0)),
                              atom("C", "C", (2.4, 1.1, 0)),
                              atom("O", "O", (2.0, 2.2, 0)),
                              atom("CB", "C", (1.9, -0.8, 1.2))])
    a11 = residue("ALA", 11, [atom("N", "N", (8.4, 1.1, 0)),
                              atom("CA", "C", (9.4, 2.1, 0)),
                              atom("C", "C", (10.4, 1.6, 1.0)),
                              atom("O", "O", (10.2, 0.5, 1.5)),
                              # 2.0 A from residue 10's CB: a real clash.
                              atom("CB", "C", (1.9, -0.8, 3.2))])
    st = structure({"A": [a10, a11]})
    res = st[0]["A"][0]
    m = fix._overlaps(st, [a for a in res if a.name == "CB"], res,
                      chain_name="A")
    check("a contact with the next-numbered residue is measured when no "
          "peptide bond links them",
          max(m.values(), default=0.0) > 1.0,
          f"overlaps {m}")

    # With a genuine peptide bond, the backbone pairs are excluded and a
    # side-chain contact is still measured.
    b11 = residue("ALA", 11, [atom("N", "N", (3.7, 1.0, 0)),
                              atom("CA", "C", (4.6, 2.1, 0)),
                              atom("C", "C", (5.6, 1.6, 1.0)),
                              atom("O", "O", (5.4, 0.5, 1.5)),
                              atom("CB", "C", (1.9, -0.8, 3.2))])
    st = structure({"A": [a10, b11]})
    res = st[0]["A"][0]
    linked = fix._peptide_linked(st[0]["A"][0], st[0]["A"][1])
    check("the link is recognised from the coordinates", linked,
          "C of 10 to N of 11 is within the peptide bound")
    m_back = fix._overlaps(st, [a for a in res if a.name in ("C", "O")],
                           res, chain_name="A")
    check("backbone pairs across a real peptide bond stay excluded",
          max(m_back.values(), default=0.0) == 0.0, f"{m_back}")
    m_side = fix._overlaps(st, [a for a in res if a.name == "CB"], res,
                           chain_name="A")
    check("and a side-chain contact across that same bond is measured",
          max(m_side.values(), default=0.0) > 1.0, f"{m_side}")

    # ----------------------------------------------------- per pair
    # The per-pair acceptance comparison, written out with the module's
    # `CLASH` and `CLASH_TOLERANCE`: a new pair appearing while the maximum
    # falls is declined.
    before = {("CB", "", "O", "", 0): 1.100}
    after = {("CB", "", "O", "", 0): 1.046,
             ("CB", "", "NZ", "", 0): 0.700}
    worsened = [k for k, now in after.items()
                if now > fix.CLASH and now > before.get(k, 0.0)
                + fix.CLASH_TOLERANCE]
    check("a new contact appearing while the maximum falls is caught by a "
          "per-pair comparison",
          worsened == [("CB", "", "NZ", "", 0)], str(worsened))
    check("and the maximum-only comparison would have accepted it",
          max(after.values()) <= max(before.values()) + fix.CLASH_TOLERANCE,
          f"{max(after.values())} against {max(before.values())}")

    # The converse: an operation that only improves is not declined.
    better = {("CB", "", "O", "", 0): 0.400}
    still = [k for k, now in better.items()
             if now > fix.CLASH and now > before.get(k, 0.0)
             + fix.CLASH_TOLERANCE]
    check("an operation that only reduces a contact is not declined",
          not still, str(still))

    print(f"\n  {checked - len(failures)} of {checked} check(s) passed")
    if failures:
        for f in failures:
            print(f"    {f}")
        return 1
    print("  WHAT THIS DOES NOT ESTABLISH: the clash measure's agreement "
          "with MolProbity, which places hydrogens where this does not, so "
          "every overlap here is a lower bound.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
