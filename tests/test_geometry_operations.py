#!/usr/bin/env python3
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""Geometry is corrected by rigid operations, and each one is checked.

The operations exist because reciprocal-space refinement does not reliably
recover a strained side-chain angle at moderate resolution: the weak density
mildly prefers the strained geometry, so a corrected angle drifts back. A
rigid correction reaches the ideal value in one step and preserves every
bond length inside the fragment it moves.

The operation controls come in pairs. A case the operation corrects sits
beside a case it declines, because an operation that cannot decline would
correct the restraint it was pointed at and could break others.

The restraint library supplies every ideal value and every standard
deviation. Where the library or the fixture is absent, no control is
exercised, the run prints NOT A PASS and the exit status is 2. An absent
library is not a finding that the geometry is correct.

Not established here: that a corrected model fits the data better. Every
operation is run with `geometry_only=True` and judged against the restraint
library and a clash measure, and neither consults the map. The clash measure
is a lower bound, because no hydrogens are placed.

Exit status: 0 every control passed, 1 one or more failed, 2 could not run.

Run: ./.venv/bin/python -I tests/test_geometry_operations.py
"""
from __future__ import annotations

import math
import pathlib
import shutil
import sys
import tempfile

import gemmi

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from depverdict.geometry import fix, library, measure      # noqa: E402

FIXTURE = ROOT / "tests" / "portable" / "portable_ligand.cif"

results = []


def check(name: str, ok, detail: str = "") -> None:
    ok = bool(ok)
    results.append(ok)
    print(f"  {'PASS' if ok else 'FAIL'}  {name}"
          f"{(': ' + str(detail)) if detail else ''}")


def _case(root: pathlib.Path, name: str):
    f = root / name
    inp, out = f / "input", f / "output"
    inp.mkdir(parents=True)
    out.mkdir()
    model = inp / "model.cif"
    shutil.copy2(FIXTURE, model)
    return model, out


def _perturb(model: pathlib.Path, chain: str, seqid: int, atom: str,
             dx: float, dy: float = 0.0, dz: float = 0.0) -> None:
    """Move one atom, so a known outlier exists to be corrected."""
    doc = gemmi.cif.read(str(model))
    b = doc.sole_block()
    tags = ["auth_asym_id", "auth_seq_id", "label_atom_id",
            "Cartn_x", "Cartn_y", "Cartn_z"]
    n = 0
    for row in b.find("_atom_site.", tags):
        if row[0] == chain and row[1] == str(seqid) and row[2] == atom:
            row[3] = f"{float(row[3]) + dx:.3f}"
            row[4] = f"{float(row[4]) + dy:.3f}"
            row[5] = f"{float(row[5]) + dz:.3f}"
            n += 1
    assert n == 1, f"perturbing {chain}/{seqid}/{atom} matched {n} rows"
    doc.write_file(str(model))


def _geom(path, chain, seqid, names):
    st = gemmi.read_structure(str(path))
    res = next(r for c in st[0] if c.name == chain
               for r in c if r.seqid.num == seqid)
    at = {a.name: a for a in res}
    if len(names) == 2:
        return at[names[0]].pos.dist(at[names[1]].pos)
    return measure._angle_deg(at[names[0]].pos, at[names[1]].pos,
                              at[names[2]].pos)


# ------------------------------------------------------------- the library

def the_library_is_located_and_described() -> bool:
    d = library.describe()
    check("the restraint library reports whether it is available",
          "available" in d, str(d)[:120])
    if not d["available"]:
        check("and an absent library is NOT a geometry verdict", True,
              "controls needing it report NOT RUN below")
        return False
    check("and names the path it chose", bool(d["path"]), d.get("path"))
    check("and the component count it defines", d["components"] > 1000,
          d["components"])
    check("and reports the candidates it passed over rather than hiding "
          "the choice", isinstance(d["declined"], list),
          f"{len(d['declined'])} declined")
    return True


def a_code_the_library_does_not_define_is_absent() -> None:
    r = library.restraints(["ALA", "ZZZQ"])
    check("a code the library does not define is absent from the result, "
          "not given empty restraints", "ZZZQ" not in r and "ALA" in r,
          sorted(r))


# ------------------------------------------------------- the measurement

def the_measurement_accounts_for_what_it_skipped(root) -> None:
    st = gemmi.read_structure(str(FIXTURE))
    d = measure.measure(st)
    s = d["restraints_skipped"]
    check("the measurement reports restraints evaluated",
          d["restraints_evaluated"] > 0, d["restraints_evaluated"])
    check("and counts every restraint it could not evaluate, by reason",
          set(s) >= {"missing_atom", "undefined_component", "zero_esd"},
          s)
    check("and a fixture with no hydrogens skips the restraints on them "
          "rather than reporting them as satisfied",
          s["missing_atom"] > 0, s)
    check("and says its counts are not a validation report's",
          "not comparable" in d["counts_are_not_a_report"].lower(),
          d["counts_are_not_a_report"][:80])


def an_outlier_is_found_where_one_was_put(root) -> None:
    model, _ = _case(root, "measure_outlier")
    _perturb(model, "A", 1, "CB", 0.30)
    st = gemmi.read_structure(str(model))
    d = measure.measure(st)
    hit = [o for o in d["outliers"]
           if o["seqid"] == 1 and "CB" in o["atoms"]]
    check("moving one atom 0.30 A produces an outlier on its bonds",
          bool(hit), d["counts"])
    check("and the outlier carries the observed value, the ideal and the Z",
          all(k in hit[0] for k in ("observed", "ideal", "esd", "z"))
          if hit else False, hit[0] if hit else None)


# ------------------------------------------------------- the operations

def a_stretched_bond_is_corrected(root) -> None:
    model, out = _case(root, "bond_fix")
    _perturb(model, "A", 1, "CB", 0.25)
    before = _geom(model, "A", 1, ("CA", "CB"))
    rec = fix.apply(str(model), [{"chain": "A", "seqid": 1, "op": "bond",
                                  "atoms": ["CA", "CB"]}], str(out), geometry_only=True)
    after = _geom(rec["output"], "A", 1, ("CA", "CB"))
    op = rec["operations_applied"][0]
    check("a stretched bond is brought to its ideal length",
          abs(after - op["ideal"]) < 0.005,
          f"{before:.3f} -> {after:.3f}, ideal {op['ideal']}")
    check("and the Z is reported before and after",
          abs(op["z_after"]) < abs(op["z_before"]),
          f"Z {op['z_before']} -> {op['z_after']}")
    check("and the input is unchanged", rec["inputs_unchanged"]["intact"],
          rec["inputs_unchanged"])
    check("and no mmCIF category was lost",
          rec["mmcif_categories_lost"] == [],
          rec["mmcif_categories_lost"])


def a_bent_angle_is_corrected_rigidly(root) -> None:
    model, out = _case(root, "angle_fix")
    _perturb(model, "A", 1, "CB", 0.0, 0.35, 0.0)
    rec = fix.apply(str(model), [{"chain": "A", "seqid": 1, "op": "angle",
                                  "atoms": ["N", "CA", "CB"]}], str(out), geometry_only=True)
    if not rec["operations_applied"]:
        check("a bent angle is corrected", False,
              str(rec["operations_declined"])[:200])
        return
    op = rec["operations_applied"][0]
    after = _geom(rec["output"], "A", 1, ("N", "CA", "CB"))
    check("a bent angle is brought to its ideal value",
          abs(after - op["ideal"]) < 0.1,
          f"{op['angle_before']} -> {after:.3f}, ideal {op['ideal']}")
    # The rigid invariant. A rotation cannot change a distance inside the
    # fragment it moves, so this asserts a property of the implementation
    # and is not a tolerance on the result.
    d_before = _geom(model, "A", 1, ("CA", "CB"))
    d_after = _geom(rec["output"], "A", 1, ("CA", "CB"))
    check("and the bond at the apex is unchanged, which a rotation "
          "guarantees", abs(d_after - d_before) < 0.002,
          f"{d_before:.4f} -> {d_after:.4f}")


def an_operation_that_would_break_a_ring_is_declined(root) -> None:
    """A rotation about a bond inside a ring cannot preserve the ring."""
    st = gemmi.read_structure(str(FIXTURE))
    lib = library.restraints(["GOL", "SO4"])
    rt = lib.get("SO4")
    if rt is None:
        check("a ring bond is declined", False,
              "NOT A PASS: SO4 is not in the library")
        return
    graph = fix.bond_graph(rt.rt)
    frag = fix.fragment_beyond(graph, "S", "O1", {"S", "O1", "O2", "O3",
                                                  "O4"})
    check("a terminal fragment is found", frag == {"O1"}, frag)
    # A ring is simulated by closing the graph, which is what a ring does.
    closed = {k: set(v) for k, v in graph.items()}
    closed["O1"].add("O2")
    closed["O2"].add("O1")
    frag2 = fix.fragment_beyond(closed, "S", "O1",
                                {"S", "O1", "O2", "O3", "O4"})
    check("and a hinge reachable by another path is reported as a ring, "
          "which is a different answer from an empty fragment",
          frag2 is None, frag2)
    absent = fix.fragment_beyond(graph, "S", "O1", {"S"})
    check("while a fragment none of whose atoms is modelled is an empty "
          "SET, so the caller can tell the two apart",
          absent == set(), absent)


def a_flip_is_declined_on_a_component_without_one(root) -> None:
    model, out = _case(root, "flip_wrong_comp")
    try:
        fix.apply(str(model), [{"chain": "A", "seqid": 1, "op": "flip"}],
                  str(out), geometry_only=True)
        check("a flip on a residue that has none is declined", False,
              "it was applied")
    except fix.GeometryError as e:
        check("a flip on a residue that has none is declined", True)
        check("and the refusal names the components a flip is defined for",
              "ASN" in str(e) and "GLN" in str(e) and "HIS" in str(e),
              str(e)[:160])


def an_empty_operation_list_is_not_a_pass(root) -> None:
    model, out = _case(root, "empty_ops")
    try:
        fix.apply(str(model), [], str(out), geometry_only=True)
        check("an empty operation list does not write a model and does not "
              "report success", False, "it returned a record")
    except fix.GeometryError as e:
        check("an empty operation list does not write a model and does not "
              "report success", True)
        check("and says the list was empty rather than that nothing needed "
              "doing", "empty" in str(e).lower(), str(e)[:140])
        # Nothing examined is distinct from everything refused. An empty
        # request raises `NothingProposed` and not `AllDeclined`, so a
        # caller does not report it as a set of declines.
        check("and it is NOT the all-declined result, which means every "
              "proposal was examined and refused",
              isinstance(e, fix.NothingProposed)
              and not isinstance(e, fix.AllDeclined),
              f"{type(e).__name__}")
        check("and the record it carries says nothing was proposed",
              (getattr(e, "record", {}) or {}).get("state")
              == "nothing_proposed",
              str((getattr(e, "record", {}) or {}).get("state")))
        check("and it carries no declines, there having been none",
              not (getattr(e, "record", {}) or {})
              .get("operations_declined"),
              str((getattr(e, "record", {}) or {})
                  .get("operations_declined")))
    check("and no model was written", not list(out.glob("*.cif")),
          [p.name for p in out.glob("*")])


def an_unsafe_output_directory_is_refused(root) -> None:
    model, _ = _case(root, "unsafe_out")
    try:
        fix.apply(str(model), [{"chain": "A", "seqid": 1, "op": "bond",
                                "atoms": ["CA", "CB"]}],
                  str(model.parent), geometry_only=True)
        check("an output directory holding an input is refused", False,
              "it wrote beside the input")
    except Exception as e:                                   # noqa: BLE001
        check("an output directory holding an input is refused", True,
              type(e).__name__)


def a_pdb_input_is_refused(root) -> None:
    model, out = _case(root, "pdb_in")
    pdb = model.parent / "model.pdb"
    gemmi.read_structure(str(model)).write_pdb(str(pdb))
    try:
        fix.apply(str(pdb), [{"chain": "A", "seqid": 1, "op": "bond",
                              "atoms": ["CA", "CB"]}], str(out), geometry_only=True)
        check("a PDB input is refused, because row edits need mmCIF", False,
              "it was accepted")
    except fix.GeometryError as e:
        check("a PDB input is refused, because row edits need mmCIF", True)
        check("and the refusal says what to do instead",
              "gemmi convert" in str(e), str(e)[:140])


# ------------------------------------------------------------ the proposal

def the_proposal_collapses_a_group_with_several_outliers() -> None:
    many = [{"chain": "Z", "seqid": 9, "icode": "", "comp": "PO4",
             "kind": "angle", "atoms": ["O1", "P", "O2"], "observed": 80.0,
             "ideal": 109.5, "z": -19.0} for _ in range(4)]
    ops = fix.propose(many)
    check("four angle outliers in one group become one idealise, not four "
          "rotations",
          len(ops) == 1 and ops[0]["op"] == "idealise",
          [o["op"] for o in ops])
    check("and the proposal says why",
          "collapsed" in (ops[0].get("because") or ""),
          ops[0].get("because"))
    one = [{"chain": "Z", "seqid": 9, "icode": "", "comp": "ALA",
            "kind": "angle", "atoms": ["N", "CA", "C"], "observed": 100.0,
            "ideal": 111.0, "z": -7.0}]
    ops2 = fix.propose(one)
    check("a single N-CA-C outlier becomes a tau operation, which checks "
          "the peptide bond", [o["op"] for o in ops2] == ["tau"],
          [o["op"] for o in ops2])


def a_move_that_tilts_the_peptide_plane_is_declined(root) -> None:
    """The peptide-plane condition, which the restraint library does not
    cover.

    The peptide plane runs CA(i) C(i) O(i) N(i+1) CA(i+1), across the link
    between two residues, so no per-monomer restraint covers it, and the
    library's planarity count can stay unchanged across an edit the
    archive's report scores as worse.

    The control drives the condition directly rather than through an
    operation. Whether a particular perturbation tilts a plane past the
    tolerance depends on the fixture's geometry, and the control is built
    so that it does not depend on that.
    """
    import gemmi
    st = gemmi.Structure()
    st.cell = gemmi.UnitCell(40, 40, 40, 90, 90, 90)
    st.spacegroup_hm = "P 1"
    m, ch = gemmi.Model("1"), gemmi.Chain("A")
    # Two residues with a flat peptide plane between them.
    coords = {
        (1, "N"): (0.0, 0.0, 0.0), (1, "CA"): (1.5, 0.0, 0.0),
        (1, "C"): (2.2, 1.3, 0.0), (1, "O"): (1.6, 2.4, 0.0),
        (2, "N"): (3.5, 1.3, 0.0), (2, "CA"): (4.3, 2.5, 0.0),
        (2, "C"): (5.8, 2.3, 0.0), (2, "O"): (6.4, 1.2, 0.0),
    }
    for num in (1, 2):
        r = gemmi.Residue()
        r.name, r.seqid = "ALA", gemmi.SeqId(num, " ")
        for nm in ("N", "CA", "C", "O"):
            a = gemmi.Atom()
            a.name, a.element = nm, gemmi.Element("C")
            x, y, z = coords[(num, nm)]
            a.pos, a.occ, a.b_iso = gemmi.Position(x, y, z), 1.0, 20.0
            r.add_atom(a)
        ch.add_residue(r)
    m.add_chain(ch); st.add_model(m); st.setup_entities()

    # A real restraint table is used. `_check` measures the residue's own
    # restraints first, so a null table would make the control fail for a
    # reason unrelated to the condition under test.
    from depverdict.geometry import library
    comp = library.restraints({"ALA"}).get("ALA")
    if comp is None:
        check("the library defines ALA, which this control needs", False,
              "it does not, so the condition was not exercised")
        return
    rt = comp.rt

    res = st[0]["A"][0]
    flat = fix._peptide_planes(st, "A", 1)
    check("a flat peptide plane measures near zero",
          flat and max(flat.values()) < 0.01, flat)

    # Lift O(1) out of the plane. before_positions carries where it was.
    o = res["O"][0]
    was = gemmi.Position(o.pos.x, o.pos.y, o.pos.z)
    o.pos = gemmi.Position(o.pos.x, o.pos.y, o.pos.z + 0.6)
    why = fix._check(st, rt, res, "", None, {}, None, [o], {},
                     before_positions=[was], chain_name="A")
    check("a move that tilts the peptide plane is declined",
          "peptide plane" in why, why[:110] or "(accepted)")
    check("and the decline names the reason the library cannot see it",
          "spans two residues" in why, why[:110])

    # The negative control. The same routine accepts a move that leaves
    # the plane alone, so the condition does not refuse every move.
    o.pos = gemmi.Position(was.x, was.y, was.z)
    cb = gemmi.Atom()
    cb.name, cb.element = "CB", gemmi.Element("C")
    cb.pos, cb.occ, cb.b_iso = gemmi.Position(1.5, -1.5, 0.0), 1.0, 20.0
    res.add_atom(cb)
    held = res["CB"][0]
    was_cb = gemmi.Position(held.pos.x, held.pos.y, held.pos.z)
    held.pos = gemmi.Position(held.pos.x, held.pos.y - 0.4, held.pos.z)
    why2 = fix._check(st, rt, res, "", None, {}, None, [held], {},
                      before_positions=[was_cb], chain_name="A")
    check("a side-chain move that leaves the plane alone is NOT declined "
          "by this condition",
          "peptide plane" not in (why2 or ""), (why2 or "(accepted)")[:110])

    # The check leaves the atom where the operation put it. gemmi's
    # `atom.pos` is a reference, so a check that captured it without
    # copying would hold a live alias, and restoring from that alias would
    # put the atom back at its position before the move.
    check("the check leaves the moved atom where the operation put it",
          abs(held.pos.y - (was_cb.y - 0.4)) < 1e-9,
          f"y {held.pos.y} against {was_cb.y - 0.4}")


def main() -> int:
    if not FIXTURE.is_file():
        print(f"{FIXTURE} is absent. NOT A PASS: this control did not run.")
        return 2
    try:
        have_library = the_library_is_located_and_described()
    except Exception as e:                                   # noqa: BLE001
        print(f"  the restraint library could not be consulted: "
              f"{type(e).__name__}: {e}")
        print("NOT A PASS: without a restraint library there is no ideal "
              "value and no standard deviation, so nothing here was "
              "established. This is not a finding that the geometry is "
              "correct.")
        return 2
    if not have_library:
        print("NOT A PASS: no restraint library on this machine, so every "
              "control below would have nothing to measure against. Set "
              "CLIBD_MON or source a CCP4 setup script.")
        return 2

    with tempfile.TemporaryDirectory(prefix="depverdict_geometry_") as t:
        root = pathlib.Path(t)
        for fn in (a_code_the_library_does_not_define_is_absent,
                   the_proposal_collapses_a_group_with_several_outliers):
            try:
                fn()
            except Exception as e:                           # noqa: BLE001
                check(f"{fn.__name__} ran without an unhandled error", False,
                      f"{type(e).__name__}: {e}")
        for fn in (the_measurement_accounts_for_what_it_skipped,
                   an_outlier_is_found_where_one_was_put,
                   a_stretched_bond_is_corrected,
                   a_bent_angle_is_corrected_rigidly,
                   an_operation_that_would_break_a_ring_is_declined,
                   a_flip_is_declined_on_a_component_without_one,
                   an_empty_operation_list_is_not_a_pass,
                   an_unsafe_output_directory_is_refused,
                   a_pdb_input_is_refused,
                   a_move_that_tilts_the_peptide_plane_is_declined):
            try:
                fn(root)
            except Exception as e:                           # noqa: BLE001
                check(f"{fn.__name__} ran without an unhandled error", False,
                      f"{type(e).__name__}: {e}")

    bad = [i for i, x in enumerate(results) if x is not True]
    print(f"\n  {len(results) - len(bad)} of {len(results)} geometry "
          f"controls passed")
    print("  WHAT THIS DOES NOT ESTABLISH: that a corrected model fits the "
          "data better. Every operation here is judged against a restraint "
          "library and a clash measure, and neither consults the map. "
          "Whether a correction improves the fit needs a refinement and a "
          "new validation report, and the clash measure is a LOWER bound "
          "because no hydrogens are placed.")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
