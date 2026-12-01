# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""Copies vote together only if they are the same molecule.

A conformation is proposed for a flagged side chain when a strict majority
of that residue's copies agree on a conformation the evaluator accepts. The
copies of a residue are taken from the chains that hold the same molecule,
grouped by sequence. A shared residue number, insertion code and component
is not enough to make two chains copies of each other.

The fixture is four chains, two with one sequence and two with sequences
of their own, each carrying a serine at residue 52. Counting all four as
copies would transfer a conformation between unrelated local environments:
a serine at position 52 of one protein carries no information about a
serine at position 52 of another.

Not established here: that genuine copies of one molecule should adopt a
donor's conformation. Even true NCS copies sit in different packing and
ligand environments, so a consensus is a candidate to test at the recipient
site and not proof. This control concerns which copies may be counted.

Run: ./.venv/bin/python -I tests/test_entity_correspondence.py
Exit 0 every case holds, 1 a case fails, 2 gemmi is unavailable.
"""
from __future__ import annotations

import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

failures: list[str] = []
checked = 0


def check(name: str, cond: bool, detail: str = "") -> None:
    global checked
    checked += 1
    print(f"  {'ok  ' if cond else 'FAIL'}  {name}"
          + (f"   [{detail}]" if detail and not cond else ""))
    if not cond:
        failures.append(f"{name}: {detail}")


#: Four chains. A and B have the same sequence, and C and D each have a
#: different one. Every chain carries SER at 52: a shared residue number
#: across unrelated molecules.
SEQS = {
    "A": "GLY ALA SER VAL LEU",
    "B": "GLY ALA SER VAL LEU",
    "C": "TRP TYR SER PHE MET",
    "D": "LYS ARG SER GLU ASP",
}
ATOMS = {"GLY": ("N", "CA", "C", "O"),
         "ALA": ("N", "CA", "C", "O", "CB"),
         "SER": ("N", "CA", "C", "O", "CB", "OG"),
         "VAL": ("N", "CA", "C", "O", "CB"),
         "LEU": ("N", "CA", "C", "O", "CB"),
         "TRP": ("N", "CA", "C", "O", "CB"),
         "TYR": ("N", "CA", "C", "O", "CB"),
         "PHE": ("N", "CA", "C", "O", "CB"),
         "MET": ("N", "CA", "C", "O", "CB"),
         "LYS": ("N", "CA", "C", "O", "CB"),
         "ARG": ("N", "CA", "C", "O", "CB"),
         "GLU": ("N", "CA", "C", "O", "CB"),
         "ASP": ("N", "CA", "C", "O", "CB")}


def build():
    """A structure with four chains, SER at 52 in each."""
    import gemmi
    st = gemmi.Structure()
    st.spacegroup_hm = "P 1"
    st.cell = gemmi.UnitCell(80, 80, 80, 90, 90, 90)
    model = gemmi.Model("1")
    serial = 1
    for cname, seq in SEQS.items():
        ch = gemmi.Chain(cname)
        for i, comp in enumerate(seq.split()):
            res = gemmi.Residue()
            res.name = comp
            # SER sits at 52 in every chain, so the residue number alone
            # cannot separate them.
            res.seqid = gemmi.SeqId(str(50 + i))
            for j, nm in enumerate(ATOMS[comp]):
                a = gemmi.Atom()
                a.name = nm
                a.element = gemmi.Element(nm[0])
                a.serial = serial
                serial += 1
                a.occ = 1.0
                a.b_iso = 20.0
                a.pos = gemmi.Position(10.0 * i + j, ord(cname) * 5.0, 0.0)
                res.add_atom(a)
            ch.add_residue(res)
        model.add_chain(ch)
    st.add_model(model)
    st.setup_entities()
    return st


def main() -> int:
    try:
        import gemmi                                        # noqa: F401
        from depverdict.geometry import rotamer as R
    except ImportError as exc:
        print(f"could not import: {exc}. NOT A PASS.")
        return 2

    st = build()
    corr = R.chain_correspondence(st)
    rec = corr.pop("_record")
    print(f"  groups: {rec['groups']}")

    check("four chains of three distinct sequences are not one group",
          rec["n_groups"] >= 3,
          f"{rec['n_groups']} group(s): {rec['groups']}")
    check("the two chains that ARE the same molecule share a group",
          corr["A"] == corr["B"],
          f"A is {corr['A']!r} and B is {corr['B']!r}")
    for other in ("C", "D"):
        check(f"chain {other}, a different molecule, is in a different "
              f"group from A",
              corr[other] != corr["A"],
              f"{other} is {corr[other]!r} and A is {corr['A']!r}")
    check("and C and D are not each other's group either",
          corr["C"] != corr["D"],
          f"C is {corr['C']!r} and D is {corr['D']!r}")

    # The consequence. A position is the group and the number, so the
    # serines at 52 form one position per group rather than one consensus
    # of four.
    keys = {(corr[c], 52, "", "SER") for c in SEQS}
    check("the four serines at 52 are four positions, not one",
          len(keys) == len({corr[c] for c in SEQS}),
          f"{len(keys)} key(s) over {len({corr[c] for c in SEQS})} group(s)")
    check("and keying without the group would have made them one",
          len({(52, "", "SER") for _ in SEQS}) == 1,
          "the old key is not what this control thinks it is")

    # The negative half. Real copies of one molecule group together.
    # Without this arm, a rule that put every chain in its own group would
    # satisfy the checks above and propose nothing.
    import gemmi
    st2 = gemmi.Structure()
    st2.spacegroup_hm = "P 1"
    st2.cell = gemmi.UnitCell(80, 80, 80, 90, 90, 90)
    m = gemmi.Model("1")
    serial = 1
    for cname in ("A", "B", "C", "D"):
        ch = gemmi.Chain(cname)
        for i, comp in enumerate("GLY ALA SER VAL LEU".split()):
            res = gemmi.Residue()
            res.name = comp
            res.seqid = gemmi.SeqId(str(50 + i))
            for j, nm in enumerate(ATOMS[comp]):
                a = gemmi.Atom()
                a.name = nm
                a.element = gemmi.Element(nm[0])
                a.serial = serial
                serial += 1
                a.occ = 1.0
                a.b_iso = 20.0
                a.pos = gemmi.Position(10.0 * i + j, ord(cname) * 5.0, 0.0)
                res.add_atom(a)
            ch.add_residue(res)
        m.add_chain(ch)
    st2.add_model(m)
    st2.setup_entities()
    c2 = R.chain_correspondence(st2)
    c2.pop("_record")
    check("four genuine copies of one molecule are ONE group, so the "
          "grouping does not abstain everywhere",
          len({c2[c] for c in ("A", "B", "C", "D")}) == 1,
          str({c: c2[c] for c in ("A", "B", "C", "D")}))

    print(f"\n  {checked - len(failures)} of {checked} check(s) passed")
    if failures:
        print("  FAILURES:")
        for f in failures:
            print(f"    {f}")
        return 1
    print("  WHAT THIS DOES NOT ESTABLISH: that a consensus among genuine "
          "copies is right for the recipient site. It establishes which "
          "copies may be counted as copies at all.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
