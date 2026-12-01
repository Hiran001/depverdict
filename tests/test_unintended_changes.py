#!/usr/bin/env python3
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""A refinement's changes outside the declared work are reported, and a
name flip is not counted as one.

What this guards. A refinement is given permission by what its parameter
file says and also by what it does not say. A run whose strategy line is
omitted takes the program's default, which may refine quantities outside
the intended work. `compare` therefore reports every change outside the
declared component: atoms moved, occupancies changed, with waters counted
on their own, and B factors changed.

The flip arm. The aromatic rings of phenylalanine and tyrosine carry atom
pairs that are chemically indistinguishable, and a refinement may swap
their names freely. That reads as two atoms moving about 2.4 A while the
ring occupies the same volume. A name flip is reported in its own count
and kept out of the moved count, so that the moved count holds only
motion.

Exit 0 every control passed, 1 one or more failed, 2 could not run.
"""
from __future__ import annotations

import pathlib
import sys
import tempfile

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

try:
    import gemmi                                            # noqa: E402
    from depverdict.refine import unintended as U             # noqa: E402
except Exception as exc:                                     # noqa: BLE001
    print(f"COULD NOT RUN: {type(exc).__name__}: {exc}")
    raise SystemExit(2)

results = []


def check(name: str, ok, detail: str = "") -> None:
    results.append((name, bool(ok), detail))
    print(f"  {'PASS' if ok else 'FAIL'}  {name}"
          + (f": {detail}" if detail and not ok else ""))


def build(tmp: pathlib.Path, name: str, spec) -> str:
    """A tiny model: one PHE, one LIG, one water."""
    st = gemmi.Structure()
    st.spacegroup_hm = "P 1"
    st.cell = gemmi.UnitCell(50, 50, 50, 90, 90, 90)
    model = gemmi.Model("1")
    ch = gemmi.Chain("A")
    for resname, seq, atoms in spec:
        res = gemmi.Residue()
        res.name, res.seqid = resname, gemmi.SeqId(seq, " ")
        res.het_flag = "H" if resname in ("LIG", "HOH") else "A"
        for aname, (x, y, z), occ, *_b in atoms:
            a = gemmi.Atom()
            a.name = aname
            a.element = gemmi.Element(
                "O" if aname.startswith("O") else
                "N" if aname.startswith("N") else "C")
            a.pos = gemmi.Position(x, y, z)
            a.occ, a.b_iso = occ, (_b[0] if _b else 20.0)
            res.add_atom(a)
        ch.add_residue(res)
    model.add_chain(ch)
    st.add_model(model)
    p = tmp / name
    st.make_mmcif_document().write_file(str(p))
    return str(p)


PHE_BEFORE = [("CG", (0.0, 0.0, 0.0), 1.0),
              ("CD1", (1.4, 0.0, 0.0), 1.0),
              ("CD2", (-1.4, 0.0, 0.0), 1.0),
              ("CE1", (2.1, 1.2, 0.0), 1.0),
              ("CE2", (-2.1, 1.2, 0.0), 1.0)]
#: The same ring with CD1/CD2 and CE1/CE2 names exchanged. Every atom
#: sits where an atom already was.
PHE_FLIPPED = [("CG", (0.0, 0.0, 0.0), 1.0),
               ("CD1", (-1.4, 0.0, 0.0), 1.0),
               ("CD2", (1.4, 0.0, 0.0), 1.0),
               ("CE1", (-2.1, 1.2, 0.0), 1.0),
               ("CE2", (2.1, 1.2, 0.0), 1.0)]
#: A genuine rotation: the atoms land where neither was.
PHE_ROTATED = [("CG", (0.0, 0.0, 0.0), 1.0),
               ("CD1", (0.0, 1.4, 0.0), 1.0),
               ("CD2", (0.0, -1.4, 0.0), 1.0),
               ("CE1", (1.2, 2.1, 0.0), 1.0),
               ("CE2", (1.2, -2.1, 0.0), 1.0)]

LIG = [("C01", (10.0, 0.0, 0.0), 1.0), ("C02", (11.5, 0.0, 0.0), 1.0)]
LIG_MOVED = [("C01", (10.2, 0.0, 0.0), 0.75),
             ("C02", (11.7, 0.0, 0.0), 0.75)]
WAT = [("O", (20.0, 0.0, 0.0), 1.0)]
WAT_OCC = [("O", (20.0, 0.0, 0.0), 0.5)]

#: A glutamate whose carboxylate exchanged and also shifted, as a
#: refinement produces: each oxygen lands near where the other was, not
#: exactly there. Separation 1.8 A, landing 0.5 A off, so it is outside
#: SAME_POSITION_A and inside NEAR_FLIP_RATIO.
GLU_BEFORE = [("CD", (0.0, 0.0, 0.0), 1.0),
              ("OE1", (1.1, 0.9, 0.0), 1.0),
              ("OE2", (1.1, -0.9, 0.0), 1.0)]
GLU_NEAR_FLIP = [("CD", (0.0, 0.0, 0.0), 1.0),
                 ("OE1", (1.1, -0.9, 0.5), 1.0),
                 ("OE2", (1.1, 0.9, 0.5), 1.0)]


td = pathlib.Path(tempfile.mkdtemp())
BEFORE = build(td, "before.cif",
               [("PHE", 1, PHE_BEFORE), ("LIG", 2, LIG), ("HOH", 3, WAT)])

def main() -> int:
    """Run every control. 0 all passed, 1 one or more failed."""
    # 1. A name flip is not a move.
    after = build(td, "flip.cif",
                  [("PHE", 1, PHE_FLIPPED), ("LIG", 2, LIG), ("HOH", 3, WAT)])
    r = U.compare(BEFORE, after, intended="LIG")
    check("a ring name flip is not counted as a move",
          r["moved_unintended"] == 0, f"moved {r['moved_unintended']}")
    check("and the flip is REPORTED rather than silently dropped",
          r["n_name_flips"] == 1 and r["n_atoms_in_flips"] == 4,
          f"{r['n_name_flips']} residue(s), {r['n_atoms_in_flips']} atom(s)")

    # 2. The negative control. A genuine rotation is still reported, which
    #    separates the flip arm from one that ignores every aromatic ring.
    after = build(td, "rot.cif",
                  [("PHE", 1, PHE_ROTATED), ("LIG", 2, LIG), ("HOH", 3, WAT)])
    r = U.compare(BEFORE, after, intended="LIG")
    check("a genuine ring rotation IS counted as a move",
          r["moved_unintended"] >= 2, f"moved {r['moved_unintended']}")
    check("and it is not reported as a flip",
          r["n_name_flips"] == 0, f"{r['n_name_flips']} flip(s)")

    # 3. The declared work is separated from the rest.
    after = build(td, "lig.cif",
                  [("PHE", 1, PHE_BEFORE), ("LIG", 2, LIG_MOVED),
                   ("HOH", 3, WAT)])
    r = U.compare(BEFORE, after, intended="LIG")
    check("an occupancy change inside the declared work is intended",
          r["occupancy_changed_intended"] == 2 and
          r["occupancy_changed_unintended"] == 0,
          f"intended {r['occupancy_changed_intended']}, "
          f"unintended {r['occupancy_changed_unintended']}")

    # 4. A water occupancy change is unintended and is counted separately.
    after = build(td, "wat.cif",
                  [("PHE", 1, PHE_BEFORE), ("LIG", 2, LIG),
                   ("HOH", 3, WAT_OCC)])
    r = U.compare(BEFORE, after, intended="LIG")
    check("a water occupancy change is reported as unintended",
          r["occupancy_changed_unintended"] == 1, str(r))
    check("and water is counted on its own",
          r["water_occupancy_changed"] == 1, str(r["water_occupancy_changed"]))

    # 5. With no declared component, everything is unintended, so that an
    #    undeclared run does not read as "only the right things changed".
    r = U.compare(BEFORE, after, intended=None)
    check("with no component declared every change is unintended",
          r["occupancy_changed_unintended"] == 1 and
          r["occupancy_changed_intended"] == 0, str(r))
    check("and the summary says so rather than implying a clean result",
          "NO INTENDED COMPONENT DECLARED" in U.summarise(r),
          U.summarise(r)[:120])

    # 5b. A declared component that is in neither model.
    #     `split` partitions on the residue name, so a component that
    #     matches nothing leaves the intended side empty and the
    #     unintended side holding whatever else changed. With nothing
    #     else changed both counts are 0, so the absence is reported in
    #     its own field and leads the summary. Every fixture above names
    #     its residue LIG and passes intended="LIG", so this is the arm
    #     in which the lookup misses.
    r = U.compare(BEFORE, BEFORE, intended="NOPE")
    check("a component in neither model is reported as not found",
          r["intended_component_absent"] is True, str(r.get(
              "intended_component_absent")))
    check("and the summary LEADS with it rather than reading clean",
          "DECLARED COMPONENT NOT FOUND" in U.summarise(r),
          U.summarise(r)[:140])
    check("and the counts are not quietly zero-and-clean",
          r["intended_atoms_before"] == 0 and r["intended_atoms_after"] == 0,
          f"{r['intended_atoms_before']}/{r['intended_atoms_after']}")

    # The negative control: a component that is present is not reported
    # absent, so the arm above does not fire on every call.
    r = U.compare(BEFORE, BEFORE, intended="LIG")
    check("a component that is present is NOT reported absent",
          r["intended_component_absent"] is False,
          str(r.get("intended_component_absent")))
    check("and its atoms are counted on both sides",
          r["intended_atoms_before"] == 2 and r["intended_atoms_after"] == 2,
          f"{r['intended_atoms_before']}/{r['intended_atoms_after']}")

    # 6. An identical model reports nothing.
    r = U.compare(BEFORE, BEFORE, intended="LIG")
    check("a model compared against itself reports no change",
          r["moved_unintended"] == 0 and r["occupancy_changed_unintended"] == 0
          and r["n_name_flips"] == 0, str(r))


    # 7. The thresholds. Each arm below places a case either side of the
    #    value, so a threshold satisfies all of them only between the two
    #    cases.
    def two(dz_before, dz_after, occ_b=1.0, occ_a=1.0, b_b=20.0, b_a=20.0):
        """A one-atom LIG at two positions, for threshold probing."""
        spec_b = [("LIG", 2, [("C01", (0.0, 0.0, dz_before), occ_b, b_b)])]
        spec_a = [("LIG", 2, [("C01", (0.0, 0.0, dz_after), occ_a, b_a)])]
        return (build(td, f"tb{dz_before}_{dz_after}_{occ_b}_{occ_a}_"
                          f"{b_b}_{b_a}.cif",
                      spec_b),
                build(td, f"ta{dz_before}_{dz_after}_{occ_b}_{occ_a}_"
                          f"{b_b}_{b_a}.cif", spec_a))

    # MOVED_A: 0.9 A must not count, 1.1 A must.
    b, a = two(0.0, 0.9)
    check("a 0.9 A move is under the threshold",
          U.compare(b, a)["moved_unintended"] == 0, "0.9 A counted")
    b, a = two(0.0, 1.1)
    check("a 1.1 A move is over it",
          U.compare(b, a)["moved_unintended"] == 1, "1.1 A not counted")

    # And the band report must see the 0.9 A one, or a count of zero is
    # indistinguishable from nothing having moved.
    b, a = two(0.0, 0.9)
    check("and the 0.9 A move appears in the sub-threshold bands",
          U.compare(b, a)["moved_unintended_bands"]["0.75-1.00"] == 1,
          str(U.compare(b, a)["moved_unintended_bands"]))

    # OCC_DELTA at the float32 boundary: an edit of one unit in the
    # second decimal, such as 1.00 -> 0.99, is seen.
    for _ob, _oa in ((1.0, 0.99), (0.75, 0.74), (0.5, 0.49), (0.8, 0.79)):
        b, a = two(0.0, 0.0, occ_b=_ob, occ_a=_oa)
        check(f"an occupancy edit {_ob:.2f} -> {_oa:.2f} is seen",
              U.compare(b, a)["occupancy_changed_unintended"] == 1,
              "missed at the float32 boundary")
    # And the negative side: a change far below the threshold must not
    # register, or the tolerance has swallowed the threshold.
    b, a = two(0.0, 0.0, occ_b=1.0, occ_a=0.999)
    check("an occupancy change of 0.001 is NOT reported",
          U.compare(b, a)["occupancy_changed_unintended"] == 0,
          "0.001 counted, so the tolerance has eaten the threshold")

    # B_DELTA.
    b, a = two(0.0, 0.0, b_b=20.0, b_a=20.0)
    check("identical B factors report no B change",
          U.compare(b, a)["n_b_changed"] == 0,
          str(U.compare(b, a)["n_b_changed"]))
    # The positive arm. The arm above passes under every threshold, so
    # this one and the next are what bound B_DELTA.
    b, a = two(0.0, 0.0, b_b=20.0, b_a=25.0)
    check("a 5 A^2 B change IS reported",
          U.compare(b, a)["n_b_changed"] == 1,
          str(U.compare(b, a)["n_b_changed"]))
    b, a = two(0.0, 0.0, b_b=20.0, b_a=20.5)
    check("a 0.5 A^2 B change is under the threshold",
          U.compare(b, a)["n_b_changed"] == 0,
          str(U.compare(b, a)["n_b_changed"]))


    # 8. NEAR_FLIP_RATIO and SAME_POSITION_A, on an exchange that also
    #    shifted.
    before = build(td, "glu_b.cif", [("GLU", 5, GLU_BEFORE),
                                     ("LIG", 2, LIG)])
    after = build(td, "glu_nf.cif", [("GLU", 5, GLU_NEAR_FLIP),
                                     ("LIG", 2, LIG)])
    r = U.compare(before, after, intended="LIG")
    check("an exchange that also shifted is reported as a near-flip",
          r["n_near_flips"] >= 1, f"{r['n_near_flips']} near-flip(s)")
    check("and it is NOT exempted from the moved count",
          r["moved_unintended"] >= 2,
          f"moved {r['moved_unintended']}, so it was exempted")
    check("and it is not counted as a true nomenclature flip",
          r["n_name_flips"] == 0, f"{r['n_name_flips']} flip(s)")

    # SAME_POSITION_A: the exchange above lands 0.5 A off, so at the
    # shipped 0.3 A it is not a true flip. A threshold above 0.5 would
    # make it one and remove the move from the count.
    check("a 0.5 A landing is outside the true-flip threshold",
          U.SAME_POSITION_A < 0.5,
          f"SAME_POSITION_A is {U.SAME_POSITION_A}, so a 0.5 A landing "
          f"is called an exact flip and its motion disappears")

    bad = [n for n, ok, _ in results if not ok]
    print()
    print(f"  {len(results) - len(bad)} of {len(results)} control(s) passed")
    print("  WHAT THIS DOES NOT ESTABLISH: that an unintended change is "
          "wrong. It establishes that changes outside the declared set are "
          "counted, that a chemically equivalent name swap is not counted "
          "as a move while still being reported, that a genuine rotation "
          "is, and that declaring no component reports everything rather "
          "than nothing.")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
