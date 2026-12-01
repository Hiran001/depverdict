#!/usr/bin/env python3
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""Synthetic positive control for water triage.

The benchmark over 26 deposited entries measures specificity: on well-refined
structures the rule rarely calls for a removal. This control measures the
complementary property, sensitivity. It plants waters that are wrong by
construction and requires every one of them to be flagged:

  clash  placed 1.4 Angstrom from a protein backbone carbon, far inside the
         van der Waals sum, where the contact cannot be a hydrogen bond.
  void   placed in bulk solvent far from any atom, where an ordered water
         would not be modelled.

Run:
    python3 tests/test_water_sensitivity.py <refined.pdb> [maps.mtz]

With no arguments the model and maps are built from the cohort entry recorded
in tests/refine_fixture.json, with REFMAC at zero cycles. The pytest functions
at the end of the file build a synthetic structure and need neither.
"""
from __future__ import annotations
import pathlib, sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
import gemmi                                                    # noqa: E402
from depverdict.refine import contacts, waters                    # noqa: E402

N_CLASH, N_VOID = 12, 12


def plant(st):
    """Return a copy with known-bad waters added, and their identities."""
    st = st.clone()
    st.remove_hydrogens()
    model = st[0]
    prot = [(ch, r, a) for ch in model for r in ch
            for a in r if a.name == "CA" and r.name not in ("HOH", "DOD", "WAT")]
    assert len(prot) > N_CLASH, "not enough protein to plant against"

    ch = gemmi.Chain("Z")
    planted = {"clash": [], "void": []}
    step = max(1, len(prot) // N_CLASH)

    for i in range(N_CLASH):
        _, _, ca = prot[i * step]
        res = gemmi.Residue()
        res.name = "HOH"
        res.seqid = gemmi.SeqId(9000 + i, " ")
        at = gemmi.Atom()
        at.name = "O"
        at.element = gemmi.Element("O")
        at.occ, at.b_iso = 1.0, 30.0
        # 1.4 A along x from a backbone carbon: far inside 1.52 + 1.70.
        at.pos = gemmi.Position(ca.pos.x + 1.4, ca.pos.y, ca.pos.z)
        res.add_atom(at)
        ch.add_residue(res)
        planted["clash"].append(("Z", 9000 + i))

    # Void waters are placed in a solvent channel: on a fractional grid, at
    # positions with no atom within 6 A, symmetry copies included. The search
    # is periodic because a crystallographic map is. A position outside the
    # bounding box of the model can lie on the density of a neighbouring
    # molecule, and a water placed there does not belong to the void class.
    ns_sym = gemmi.NeighborSearch(model, st.cell, 8.0).populate()
    placed = 0
    rng = [(x / 24.0) for x in range(1, 24)]
    for fx in rng:
        if placed >= N_VOID:
            break
        for fy in rng:
            if placed >= N_VOID:
                break
            for fz in rng:
                if placed >= N_VOID:
                    break
                pos = st.cell.orthogonalize(gemmi.Fractional(fx, fy, fz))
                marks = ns_sym.find_atoms(pos, "\0", radius=6.0)
                if marks:
                    continue                      # something is near, incl. symmetry
                res = gemmi.Residue()
                res.name = "HOH"
                res.seqid = gemmi.SeqId(9500 + placed, " ")
                at = gemmi.Atom()
                at.name = "O"
                at.element = gemmi.Element("O")
                at.occ, at.b_iso = 1.0, 30.0
                at.pos = pos
                res.add_atom(at)
                ch.add_residue(res)
                planted["void"].append(("Z", 9500 + placed))
                placed += 1
    assert placed > 0, ("no solvent channel found with a 6 A clearance; the "
                        "void arm of this control cannot run on this crystal")
    if placed < N_VOID:
        print(f"  note: only {placed} of {N_VOID} void sites had 6 A clearance")

    model.add_chain(ch)
    return st, planted


def main(argv) -> int:
    if len(argv) < 2:
        print(__doc__)
        return 2
    st = gemmi.read_structure(argv[1])
    st.setup_entities()
    spiked, planted = plant(st)

    maps = None
    if len(argv) > 2:
        from depverdict.diagnose.density import Maps
        maps = Maps(argv[2])
        # The map's crystal frame is compared with the model before any
        # density is sampled. `Maps.at` raises `UncheckedFrame` until that
        # comparison has been made, and the row builder passes the exception
        # on. `spiked` carries the fixture's cell.
        maps.assert_matches_model(spiked)

    rows = contacts.as_report_residues(spiked, maps=maps)
    lookup = None
    if maps is not None:
        by_key = {(r["chain"], r["resnum"]): r for r in rows}

        def lookup(chain, resnum):                               # noqa: E306
            r = by_key.get((chain, int(resnum)), {})
            return r.get("_map_2fofc"), r.get("_map_fofc")

    v = waters.triage(rows, maps_lookup=lookup)
    by_key = {(x["chain"], int(x["resnum"])): x for x in v}

    fails = []
    print(f"  planted {len(planted['clash'])} clashing and "
          f"{len(planted['void'])} void waters into {len(rows)} total\n")
    for kind, keys in planted.items():
        caught = 0
        for k in keys:
            x = by_key.get(k)
            if x and x["verdict"] in ("REMOVE", "REVIEW"):
                caught += 1
        pct = 100 * caught / len(keys)
        status = "PASS" if caught == len(keys) else "FAIL"
        if caught != len(keys):
            fails.append(f"{kind}: only {caught}/{len(keys)} flagged")
        print(f"  {status}  {kind:6}: {caught}/{len(keys)} flagged ({pct:.0f}%)")
        ex = by_key.get(keys[0])
        if ex:
            print(f"         example verdict {ex['verdict']}, "
                  f"reasons {ex['reasons']}")

    # Specificity on the spiked model: at most 10% of the model's own waters
    # may come back REMOVE.
    real = [x for x in v if not x["chain"] == "Z"]
    removed_real = sum(1 for x in real if x["verdict"] == "REMOVE")
    print(f"\n  real waters condemned: {removed_real}/{len(real)} "
          f"({100*removed_real/max(len(real),1):.1f}%)")
    if removed_real > 0.10 * len(real):
        fails.append(f"specificity lost: {removed_real} real waters condemned")

    if maps is None:
        print("\n  NOTE: run without maps, so VOID waters have no density "
              "evidence and can only be caught if they happen to clash. "
              "Pass a map MTZ as the second argument for the real test.")
    print("\n" + ("all checks passed" if not fails else "FAILURES:\n  - "
                  + "\n  - ".join(fails)))
    return 1 if fails else 0


def _fixture_argv() -> list:
    """A refined model and maps for the planted-water control, built from the
    cohort entry tests/refine_fixture.json names under its `water_rule`.

    A bare invocation therefore runs the control. The maps come from REFMAC
    at zero cycles. The record's model and reflection paths are relative to
    the repository root and are passed on as written, so the control is run
    from that directory. An empty list is returned, after the reason is
    printed, where the fixture record, an entry satisfying the water rule, or
    REFMAC is absent. The caller then exits with status 3 rather than 0.
    """
    import json
    import tempfile
    root = pathlib.Path(__file__).resolve().parent.parent
    fx = root / "tests" / "refine_fixture.json"
    if not fx.exists():
        print("tests/refine_fixture.json is missing. Run "
              "tests/pick_refine_fixture.py, or pass a refined model and map "
              "on the command line.")
        return []
    chosen = json.loads(fx.read_text()).get("chosen_for_waters")
    if chosen is None:
        print("no cohort entry satisfied the water rule, so this control has "
              "no input. That is a fact about the cohort, not a pass.")
        return []
    from depverdict.refine import refmac
    try:
        refmac.find_refmac()
    except refmac.RefmacNotFound as e:
        print(f"NOT RUN: {e}\nThis control needs map coefficients, and "
              f"without them the density criteria are not applied at all.")
        return []
    # Kept for the life of the process: the control reads these files.
    _fixture_argv.tmp = tempfile.TemporaryDirectory()
    out = pathlib.Path(_fixture_argv.tmp.name) / "maps"
    # Zero cycles: map coefficients with no atom refined.
    r = refmac.run(chosen["model"], chosen["sf"], str(out), ncyc=0)
    print(f"  fixture {chosen['entry']}: {chosen['n_waters']} waters, maps "
          f"from refmac5 at 0 cycles")
    return [sys.argv[0], r["xyzout"], r["hklout"]]


if __name__ == "__main__":
    argv = sys.argv
    if len(argv) < 2:
        argv = _fixture_argv()
        if not argv:
            sys.exit(3)        # not run is not a pass
    sys.exit(main(argv))


# ---------------------------------------------------------------- pytest arm
# The __main__ path above needs a refined model and a map, which a continuous
# integration runner does not have. The functions below build their own
# structure, so pytest collects a clash case, a hydrogen-bond case and a
# small-sample case from this file without either.

def _synthetic_structure():
    """A small box of protein-like atoms plus some well-placed waters."""
    st = gemmi.Structure()
    st.cell = gemmi.UnitCell(40.0, 40.0, 40.0, 90, 90, 90)
    st.spacegroup_hm = "P 1"
    model = gemmi.Model("1")
    ch = gemmi.Chain("A")
    # A short run of glycine-like residues along x.
    for i in range(12):
        res = gemmi.Residue()
        res.name = "GLY"
        res.seqid = gemmi.SeqId(i + 1, " ")
        for name, el, dx in (("N", "N", 0.0), ("CA", "C", 1.45),
                             ("C", "C", 2.45), ("O", "O", 3.10)):
            a = gemmi.Atom()
            a.name, a.element = name, gemmi.Element(el)
            a.occ, a.b_iso = 1.0, 20.0
            a.pos = gemmi.Position(10.0 + i * 3.6 + dx, 20.0, 20.0)
            res.add_atom(a)
        ch.add_residue(res)
    # Waters at sensible hydrogen-bonding distance from the carbonyl oxygens.
    w = gemmi.Chain("W")
    for i in range(10):
        res = gemmi.Residue()
        res.name = "HOH"
        res.seqid = gemmi.SeqId(100 + i, " ")
        a = gemmi.Atom()
        a.name, a.element = "O", gemmi.Element("O")
        a.occ, a.b_iso = 1.0, 25.0
        a.pos = gemmi.Position(10.0 + i * 3.6 + 3.10, 22.8, 20.0)
        res.add_atom(a)
        w.add_residue(res)
    model.add_chain(ch)
    model.add_chain(w)
    st.add_model(model)
    st.setup_entities()
    return st


def test_clashing_waters_are_all_flagged():
    """A water placed 1.3 A from an alpha carbon is never returned as KEEP."""
    st = _synthetic_structure()
    model = st[0]
    z = gemmi.Chain("Z")
    bad = []
    cas = [a for r in model["A"] for a in r if a.name == "CA"]
    for i, ca in enumerate(cas[:6]):
        res = gemmi.Residue()
        res.name = "HOH"
        res.seqid = gemmi.SeqId(900 + i, " ")
        a = gemmi.Atom()
        a.name, a.element = "O", gemmi.Element("O")
        a.occ, a.b_iso = 1.0, 25.0
        a.pos = gemmi.Position(ca.pos.x + 1.3, ca.pos.y, ca.pos.z)
        res.add_atom(a)
        z.add_residue(res)
        bad.append(("Z", 900 + i))
    model.add_chain(z)

    rows = contacts.as_report_residues(st)
    verdicts = {(v["chain"], int(v["resnum"])): v
                for v in waters.triage(rows)}
    missed = [k for k in bad if verdicts.get(k, {}).get("verdict") == "KEEP"]
    assert not missed, f"clashing waters returned as KEEP: {missed}"
    # At least 8 of the 10 well-placed waters are kept, so the rule
    # discriminates between the two classes.
    kept = [k for k in verdicts if k[0] == "W"
            and verdicts[k]["verdict"] == "KEEP"]
    assert len(kept) >= 8, (
        f"only {len(kept)} of 10 well-placed waters kept; specificity lost")


def test_hydrogen_bonded_water_is_not_called_a_clash():
    """A water hydrogen-bonded to a carbonyl oxygen is not counted as a clash.

    Contacts with a polar atom within `contacts.HBOND_MAX` are treated as
    bonds. On this fixture the deciding quantity is `contacts.CLASH_FLOOR`:
    the water sits 2.87 A from the carbonyl carbon, and that overlap of
    0.35 A is below the 0.4 A floor.
    """
    st = _synthetic_structure()
    cl = contacts.water_clashes(st)
    clashing = [k for k, v in cl.items() if v["n_clashes"]]
    assert not clashing, (
        f"hydrogen-bonded waters counted as clashes: {clashing[:5]}")


def test_triage_skips_density_criterion_when_too_few_waters():
    """Below 20 waters there is no distribution to compare against, so the
    relative density rule is not applied."""
    rows = [{"chain": "W", "resnum": 1, "resname": "HOH", "ediam": 0.01,
             "n_clashes": 0, "worst_clash": 0.0, "rscc": None, "rsrz": None,
             "owab": None}]
    v = waters.triage(rows)
    assert v[0]["verdict"] == "KEEP", (
        "a single water with no distribution behind it was judged on density "
        f"anyway: {v[0]}")
