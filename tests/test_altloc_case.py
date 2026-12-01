# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""A conformer is found whatever case the model writes its altloc in.

The per-conformer density lookup keys on the altloc the evaluator reports,
which is upper-cased when it is split off the residue-name field. The
conformer map is built from the model's `label_alt_id`, which a depositor
may write in either case. The map is therefore keyed on the upper-cased
altloc, so that a model written with lower-case altlocs is matched.

A lookup that matches nothing returns None, and the decision then reports
that the density was not read. Without the normalisation the route would
abstain, with that reason, on every copy of every alternate-conformation
residue in such a model.

Run: ./.venv/bin/python -I tests/test_altloc_case.py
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


def residue(altlocs):
    """A SER with one CB per alternate conformation, altlocs as given."""
    import gemmi
    res = gemmi.Residue()
    res.name = "SER"
    res.seqid = gemmi.SeqId("52")
    for i, al in enumerate(altlocs):
        for nm in ("N", "CA", "CB", "OG"):
            a = gemmi.Atom()
            a.name = nm
            # gemmi refuses an empty altloc, whose default is already
            # blank, so only a non-blank one is assigned.
            if al:
                a.altloc = al
            a.occ = 0.5
            a.b_iso = 20.0
            a.pos = gemmi.Position(float(i), 0.0, 0.0)
            res.add_atom(a)
    return res


def main() -> int:
    try:
        import gemmi                                        # noqa: F401
        from depverdict.diagnose import density as D
    except ImportError as exc:
        print(f"could not import: {exc}. NOT A PASS.")
        return 2

    upper = D._conformers(residue(["A", "B"]))
    lower = D._conformers(residue(["a", "b"]))
    print(f"  upper-case altlocs give keys {sorted(upper)}")
    print(f"  lower-case altlocs give keys {sorted(lower)}")
    check("an upper-case altloc is keyed upper-case",
          sorted(upper) == ["A", "B"], str(sorted(upper)))
    check("and a LOWER-case altloc is keyed upper-case too, so the "
          "evaluator's upper-cased altloc finds it",
          sorted(lower) == ["A", "B"],
          f"{sorted(lower)}, so a model written with lower-case altlocs "
          f"abstains on every copy")
    check("a residue with no alternates has the single blank conformer",
          sorted(D._conformers(residue([""]))) == [""],
          str(sorted(D._conformers(residue([""])))))
    # The negative half: two conformers must stay two, so the
    # normalisation is not collapsing them.
    check("two conformers remain two after normalisation",
          len(lower) == 2, str(lower))
    check("and each carries its own atoms rather than the union",
          all(len(v) == 4 for v in lower.values()),
          {k: len(v) for k, v in lower.items()})
    # A mixed-case model is the case that would collapse if the
    # normalisation were a lower-casing on one side only.
    mixed = D._conformers(residue(["A", "b"]))
    check("a model mixing cases still gives one key per conformation",
          sorted(mixed) == ["A", "B"] and len(mixed) == 2, str(sorted(mixed)))

    # The per-conformer density lookup. `_min_sidechain_sigma` scores one
    # conformer, the one named by `altloc`. A residue with alternates has
    # no blank conformer, so an empty altloc on such a residue returns
    # None rather than the density of whichever conformer sorts first.
    # Conditions 2 and 3 of the torsion decision are comparisons on this
    # value.
    from depverdict.geometry import rotamer as RT

    class FakeMaps:
        """A map that returns a fixed sigma per (atom name, altloc).

        Stubbed at `sidechain_support` rather than at the map, because the
        quantity under test is which conformer's atoms are read and not
        how a sigma is computed.
        """

    def support_for(sigmas):
        def f(res, maps, threshold=1.2):
            confs = {}
            for al, atoms in D._conformers(res).items():
                confs[al] = {"atoms": [
                    {"name": a.name, "altloc": a.altloc,
                     "map_2fofc_sigma": sigmas[(a.name, al)]}
                    for a in atoms if a.name not in ("N", "CA")]}
            return {"residue": res.name, "conformers": confs}
        return f

    res = residue(["A", "B"])
    # Conformer A is weak at CB, conformer B is strong everywhere.
    sig = {}
    for nm in ("N", "CA", "CB", "OG"):
        sig[(nm, "A")] = 0.4 if nm == "CB" else 3.0
        sig[(nm, "B")] = 5.0
    real_support = D.sidechain_support
    D.sidechain_support = support_for(sig)
    try:
        a = RT._min_sidechain_sigma(res, FakeMaps(), altloc="A")
        b = RT._min_sidechain_sigma(res, FakeMaps(), altloc="B")
        print(f"  conformer A gives {a}, conformer B gives {b}")
        check("each conformer is scored on its OWN atoms",
              a == 0.4 and b == 5.0,
              f"A={a} B={b}, expected 0.4 and 5.0. Equal values mean one "
              f"conformer's density is being used for both")
        check("and a lower-case altloc finds its conformer too",
              RT._min_sidechain_sigma(residue(["a", "b"]), FakeMaps(),
                                      altloc="A") == 0.4,
              str(RT._min_sidechain_sigma(residue(["a", "b"]), FakeMaps(),
                                          altloc="A")))
        check("a conformer that is not present returns None rather than "
              "another conformer's number",
              RT._min_sidechain_sigma(res, FakeMaps(), altloc="Z") is None,
              str(RT._min_sidechain_sigma(res, FakeMaps(), altloc="Z")))
        check("and an empty altloc on a residue WITH alternates returns "
              "None rather than whichever conformer sorts first",
              RT._min_sidechain_sigma(res, FakeMaps(), altloc="") is None,
              f"{RT._min_sidechain_sigma(res, FakeMaps(), altloc='')}, so "
              f"a copy with no altloc is being given one conformer's "
              f"density")
        # The ordinary case: a residue with no alternates has one
        # conformer under the blank key and is scored on it.
        solo = residue([""])
        sig2 = {(nm, ""): (0.7 if nm == "OG" else 3.0)
                for nm in ("N", "CA", "CB", "OG")}
        D.sidechain_support = support_for(sig2)
        check("a residue with no alternates is scored on its single "
              "conformer",
              RT._min_sidechain_sigma(solo, FakeMaps(), altloc="") == 0.7,
              str(RT._min_sidechain_sigma(solo, FakeMaps(), altloc="")))
    finally:
        D.sidechain_support = real_support

    print(f"\n  {checked - len(failures)} of {checked} check(s) passed")
    if failures:
        print("  FAILURES:")
        for f in failures:
            print(f"    {f}")
        return 1
    print("  WHAT THIS DOES NOT ESTABLISH: that the density read for a "
          "conformer is right. It establishes that the conformer is found, "
          "whatever case its altloc is written in.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
