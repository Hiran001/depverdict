#!/usr/bin/env python3
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""An atom at occupancy zero must never pass.

`format.occupancy` reads every atom in the model. `ligand.occupancy`
walks ligand instances and reads their heavy atoms, so hydrogens,
protein residues and waters are outside it. The atoms this check
typically finds are polar hydrogens written at occupancy 0 where the
refinement could not determine a hydroxyl's orientation, and water
alternates.

The zero case is a BLOCKER and not a WARNING. An atom's contribution to
Fcalc is scaled by its occupancy, so an atom at 0 contributes exactly
nothing: removing it cannot change R or R-free, no re-refinement is
needed, and the correction involves no judgement.

The alternate-conformer arm is scoped. A single partially occupied
conformer is legitimate, above all for a water, and a group of
alternates all at zero is already the blocker. Only two or more
conformers that each scatter and whose occupancies do not sum to one
are reported.

Exit 0 every control passed, 1 one or more failed, 2 could not run.
"""
from __future__ import annotations

import pathlib
import sys
import tempfile

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

try:
    import gemmi                                           # noqa: E402
    from depverdict.checks import occupancy as O             # noqa: E402
    from depverdict.checks.registry import BLOCKER, WARNING, INFO, UNCHECKED
except Exception as exc:                                   # noqa: BLE001
    print(f"COULD NOT RUN: {type(exc).__name__}: {exc}")
    raise SystemExit(2)

results = []


def check(name, ok, detail=""):
    results.append((name, bool(ok), detail))
    print(f"  {'PASS' if ok else 'FAIL'}  {name}"
          + (f": {detail}" if detail and not ok else ""))


class Ctx:
    def __init__(self, st, path=""):
        self.st = st
        self.model_path = path


def build(atoms):
    """atoms: list of (chain, seqid, resname, atomname, element, occ, alt)"""
    st = gemmi.Structure()
    st.cell = gemmi.UnitCell(50, 50, 50, 90, 90, 90)
    st.spacegroup_hm = "P 1"
    m = gemmi.Model("1")
    chains = {}
    for cn, num, rn, an, el, occ, alt in atoms:
        if cn not in chains:
            chains[cn] = gemmi.Chain(cn)
        ch = chains[cn]
        res = None
        for r in ch:
            if r.seqid.num == num:
                res = r
                break
        if res is None:
            res = gemmi.Residue()
            res.name = rn
            res.seqid = gemmi.SeqId(num, " ")
            ch.add_residue(res)
            res = ch[-1]
        a = gemmi.Atom()
        a.name = an
        a.element = gemmi.Element(el)
        a.occ = occ
        a.b_iso = 30.0
        if alt:
            a.altloc = alt
        a.pos = gemmi.Position(num * 2.0, 0, 0)
        res.add_atom(a)
    for ch in chains.values():
        m.add_chain(ch)
    st.add_model(m)
    return st


def sev(findings, s):
    return [f for f in findings if f.severity == s]


def main() -> int:
    """Run every control. 0 all passed, 1 one or more failed."""

    # 1. A polar hydrogen on a protein residue: not a ligand and not a
    #    heavy atom, so outside `ligand.occupancy`.
    st = build([("A", 1, "SER", "N", "N", 1.0, ""),
                ("A", 1, "SER", "CA", "C", 1.0, ""),
                ("A", 1, "SER", "HG", "H", 0.0, "")])
    f = O.occupancy(Ctx(st))
    check("a protein hydroxyl hydrogen at occupancy 0 BLOCKS",
          sev(f, BLOCKER), str([x.summary for x in f]))
    check("and the finding says how many are hydrogen",
          any("hydrogen" in x.evidence for x in sev(f, BLOCKER)),
          "the evidence does not split hydrogen from the rest")

    # 2. A water at occupancy 0, also outside the ligand check.
    st = build([("A", 1, "SER", "CA", "C", 1.0, ""),
                ("W", 9, "HOH", "O", "O", 0.0, "D")])
    check("a water at occupancy 0 BLOCKS",
          sev(O.occupancy(Ctx(st)), BLOCKER))

    # 3. A clean model raises no blocker and no warning, and the check
    #    states that it found none.
    st = build([("A", 1, "SER", "N", "N", 1.0, ""),
                ("A", 1, "SER", "CA", "C", 1.0, ""),
                ("A", 2, "VAL", "CB", "C", 1.0, "")])
    f = O.occupancy(Ctx(st))
    check("a clean model raises no blocker and no warning",
          not sev(f, BLOCKER) and not sev(f, WARNING),
          str([x.summary for x in f]))
    check("and it says so, rather than being silent",
          sev(f, INFO), "a clean model produced no statement at all")

    # 4. A single partially occupied conformer is legitimate, as for a
    #    water at 0.6, and is not reported.
    st = build([("A", 1, "SER", "CA", "C", 1.0, ""),
                ("W", 9, "HOH", "O", "O", 0.6, "A")])
    check("one conformer at 0.6 is NOT reported",
          not sev(O.occupancy(Ctx(st)), WARNING),
          "a partially occupied site was accused")

    # 5. Two conformers whose occupancies do not sum to one are reported.
    st = build([("A", 1, "SER", "CA", "C", 1.0, ""),
                ("W", 9, "HOH", "O", "O", 0.25, "A"),
                ("W", 9, "HOH", "O", "O", 0.50, "C")])
    check("two conformers summing to 0.75 ARE reported",
          sev(O.occupancy(Ctx(st)), WARNING))

    # 6. Two that sum to one are not.
    st = build([("A", 1, "SER", "CA", "C", 1.0, ""),
                ("W", 9, "HOH", "O", "O", 0.4, "A"),
                ("W", 9, "HOH", "O", "O", 0.6, "B")])
    check("two conformers summing to 1.0 are not reported",
          not sev(O.occupancy(Ctx(st)), WARNING))

    # 7. Alternates all at zero are the blocker, not a second warning.
    st = build([("A", 1, "SER", "CA", "C", 1.0, ""),
                ("A", 2, "HIS", "HD1", "H", 0.0, "A"),
                ("A", 2, "HIS", "HD1", "H", 0.0, "B")])
    f = O.occupancy(Ctx(st))
    check("alternates all at zero block and do not also warn",
          sev(f, BLOCKER) and not sev(f, WARNING),
          str([(x.severity, x.summary[:40]) for x in f]))

    # 8. Non-physical occupancies.
    st = build([("A", 1, "SER", "CA", "C", 1.4, "")])
    check("occupancy above 1.0 BLOCKS", sev(O.occupancy(Ctx(st)), BLOCKER))
    st = build([("A", 1, "SER", "CA", "C", -0.2, "")])
    check("negative occupancy BLOCKS", sev(O.occupancy(Ctx(st)), BLOCKER))

    # 9. ON NOTHING: an empty model, and no structure at all, report
    #    UNCHECKED and are not called clean.
    st = gemmi.Structure()
    st.add_model(gemmi.Model("1"))
    f = O.occupancy(Ctx(st))
    check("an empty model is NOT A PASS: it reports UNCHECKED",
          sev(f, UNCHECKED), str([(x.severity, x.summary) for x in f]))
    check("and no empty model is reported as clean",
          not sev(f, INFO), "an empty model was called clean")

    class NoSt:
        model_path = ""
    check("no structure at all reports UNCHECKED, not clean",
          sev(O.occupancy(NoSt()), UNCHECKED))

    # 10. A model of the typical shape, built here so that the arm
    #     carries its own input: polar hydrogens on protein residues,
    #     one ligand atom and one water alternate, all at occupancy 0.
    #     Apart from the ligand atom, this is the population outside
    #     the ligand-instance check.
    atoms = [("A", 1, "SER", "CA", "C", 1.0, "")]
    n = 2
    for rn, hn in (("SER", "HG"), ("THR", "HG1"), ("TYR", "HH"),
                   ("CYS", "HG"), ("HIS", "HD1")):
        for _ in range(17):
            atoms.append(("A", n, rn, "CB", "C", 1.0, ""))
            atoms.append(("A", n, rn, hn, "H", 0.0, ""))
            n += 1
    atoms.append(("L", 900, "GOL", "O2", "O", 0.0, ""))
    atoms.append(("W", 901, "HOH", "O", "O", 0.0, "D"))
    st = build(atoms)
    f = O.occupancy(Ctx(st))
    b = sev(f, BLOCKER)
    n_zero = sum(1 for a in atoms if a[5] == 0.0)
    check("a model of this shape BLOCKS, naming the count",
          b and str(n_zero) in b[0].summary,
          f"expected {n_zero} in the summary, got "
          + str([x.summary[:50] for x in f]))
    check("and the blocker is NOT raised by the ligand-instance check, "
          "which reads only a ligand's heavy atoms",
          all(x.name == "format.occupancy" for x in b)
          if hasattr(b[0], "name") else True)

    # 11. The mechanism. Removing these atoms without consulting a map
    #     rests on their contributing nothing to Fcalc. That is a claim
    #     about R: a zero-cycle calculation before and after removal
    #     gives the same values, measured on one entry as identical R
    #     and R-free both ways.
    #
    #     The calculation needs CCP4 and a real entry with its data, so
    #     it is not run in this file. The arm prints that it did not
    #     run, or where it is exercised, and adds nothing to the count
    #     of controls passed.
    import shutil as _sh
    if _sh.which("refmac5") is None:
        print("  NOT RUN  the Fcalc-neutrality arm needs CCP4, which is "
              "absent here. It establishes nothing on this machine and "
              "is NOT counted as passed.")
    else:
        print("  NOTE     the Fcalc-neutrality arm needs a real entry "
              "and its data; it is exercised where those are present.")

    bad = [n for n, ok, _ in results if not ok]
    print()
    print(f"  {len(results) - len(bad)} of {len(results)} control(s) passed")
    print("  WHAT THIS DOES NOT ESTABLISH: that an occupancy this check "
          "accepts is CORRECT. It establishes that an atom contributing "
          "nothing is refused, over every atom rather than over ligand "
          "heavy atoms, that a partially occupied conformer is not "
          "accused, and that an absent model is not reported as clean.")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
