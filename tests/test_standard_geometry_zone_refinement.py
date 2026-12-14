# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""Standard bond and angle geometry is corrected by a zone refinement.

At a standard amino acid inside a polymer, a bond or angle operation run
against a map is a real-space refinement of the residues within
`fix.ZONE_HALF_WIDTH` of it, stopping short of a residue that is not a
standard amino acid, by coot-mini-rsr at `fix.ZONE_WEIGHT`. On a driver
cycle (`fix.apply(judged=True)`) the result is applied wherever the
engine ran and returned the zone atom for atom, and the cycle's judge
decides (criteria version 12): every targeted restraint's |Z| against
the library lower on the result, no restraint of the zone and no
peptide-link restraint pushed from inside `fix.COLLATERAL_Z` to past it,
and at most `cycle.ZONE_CONTACT_BAR` contacts at the moved atoms,
symmetry mates included, new or deeper by more than
`cycle.ZONE_CONTACT_DEEPEN_A` (`cycle.zone_contacts`), beside the
clashscore and the rotamer outliers. On a call no judge follows, the
default and what both transports make, the operation refuses a zone
whose target does not reach `fix.TARGET_Z`, which pushes a restraint or
a peptide-link restraint past `fix.COLLATERAL_Z`, or which worsens a
contact past the clash bar, and restores it. A ligand keeps the rigid
operation and its density condition. Where the engine cannot run, or an
atom of a zone residue takes part in a declared covalent, disulfide,
metal or unknown-type link, whatever the partner, the operation is not
run, the writer raises `fix.ZoneRefinementFailed` where nothing else was
applied, and no rigid operation stands in for it.

The fixtures are built here. For the standard residue, the synthetic
package of `tests/make_synthetic.py` is regularised by the same engine at
a low map weight, its chain A tyrosine has N-CA-CB opened by
`OPEN_DEG`, and map coefficients are computed from that opened model,
so the map supports the distorted geometry and the correction moves
atoms out of their density. The portable fixture of
`tests/make_portable_ligand_fixture.py` supplies a glycerol whose
C2-C1-O1 angle is opened here, with a map computed from the opened model
for the same reason.

The arms that refine need the CCP4 monomer library and coot-mini-rsr, and
report NOT RUN where either is absent. The arms on the routing and on
the failure need the library only.

On nothing: an engine that cannot be located is not a geometry verdict,
and the arm asserting the visible failure checks that no model and no
rigid move resulted.
"""
from __future__ import annotations

import json
import math
import pathlib
import subprocess
import sys

import gemmi
import numpy as np
import pytest

from depverdict import ccp4
from depverdict.geometry import coot_rsr, evidence, fix, library, measure

TESTS = pathlib.Path(__file__).resolve().parent


def _library_or_skip(codes):
    try:
        return library.restraints(set(codes))
    except library.LibraryUnavailable as exc:
        pytest.skip(f"NOT RUN, not a pass: no CCP4 monomer library here "
                    f"({exc})")


def _engine_or_skip():
    try:
        return coot_rsr.find_mini_rsr()
    except coot_rsr.MiniRsrUnavailable as exc:
        pytest.skip(f"NOT RUN, not a pass: coot-mini-rsr is not available "
                    f"here ({exc})")


def _synthetic(tmp_path):
    """The synthetic package in `tmp_path/in`, and its tyrosine."""
    subprocess.run([sys.executable, str(TESTS / "make_synthetic.py"),
                    str(tmp_path / "in")], check=True, capture_output=True)
    model = tmp_path / "in" / "synthetic.cif"
    st = gemmi.read_structure(str(model))
    tyr = next(r for r in st[0]["A"] if r.name == "TYR")
    return model, tmp_path / "in" / "synthetic_maps.mtz", tyr.seqid.num


#: How far the tyrosine's N-CA-CB is opened, in degrees. At this size the
#: correction costs the moved atoms more density than the restraint rule
#: of `depverdict.geometry.evidence` permits, which the arm asserts
#: before relying on it.
OPEN_DEG = 40.0


def _maps_from(st, path, d_min=2.0):
    """FWT/PHWT computed from `st` itself, written to `path`."""
    sm = st.clone()
    sm.setup_cell_images()
    calc = gemmi.StructureFactorCalculatorX(sm.cell)
    mtz = gemmi.Mtz(with_base=True)
    mtz.spacegroup = gemmi.find_spacegroup_by_name(sm.spacegroup_hm)
    mtz.set_cell_for_all(sm.cell)
    mtz.add_dataset("maps")
    for lbl, typ in (("FWT", "F"), ("PHWT", "P")):
        mtz.add_column(lbl, typ)
    rows = []
    for hkl in gemmi.make_miller_array(sm.cell, mtz.spacegroup, d_min,
                                       30.0):
        sf = calc.calculate_sf_from_model(sm[0],
                                          tuple(int(x) for x in hkl))
        rows.append([*hkl, abs(sf),
                     math.degrees(math.atan2(sf.imag, sf.real))])
    mtz.set_data(np.array(rows, dtype="float32"))
    mtz.write_to_file(str(path))


def _regularised(tmp_path):
    """The synthetic model regularised by the engine at a low map weight,
    as a structure with entities set up, and its tyrosine."""
    _model, maps0, _n = _synthetic(tmp_path)
    work = tmp_path / "regularise"
    work.mkdir()
    cur = work / "in.pdb"
    coot_rsr.polymer_pdb(str(_model), cur)
    # The engine is called directly, so the fixture does not depend on the
    # interface the arms test.
    exe = coot_rsr.find_mini_rsr()
    for ch in ("A", "B"):
        nxt = work / f"{ch}.pdb"
        ccp4.run([exe, "--pdbin", str(cur), "--pdbout", str(nxt),
                  "--hklin", str(maps0), "--f", "FWT", "--phi", "PHWT",
                  "--chain-id", ch, "--resno-start", "1",
                  "--resno-end", "38", "--weight", "1.0"], timeout=600)
        assert nxt.is_file(), f"the engine wrote no {nxt.name}"
        cur = nxt
    st = gemmi.read_structure(str(cur))
    st.setup_entities()
    assert measure.measure(st)["counts"]["angle_outliers"] == 0
    tyr = next(r for r in st[0]["A"] if r.name == "TYR")
    return st, tyr


def _opened_tyrosine(tmp_path):
    """A regularised synthetic model with one tyrosine's N-CA-CB opened by
    `OPEN_DEG`, and maps computed from it. Returns (model, maps, seqid)."""
    st, tyr = _regularised(tmp_path)
    at = {a.name: a for a in tyr}
    was = measure._angle_deg(at["N"].pos, at["CA"].pos, at["CB"].pos)
    axis = fix.angle_normal(at["N"].pos, at["CA"].pos, at["CB"].pos)
    side = [a for a in tyr if a.name not in ("N", "CA", "C", "O")]
    fix.rotate_atoms(side, at["CA"].pos, axis, OPEN_DEG)
    if measure._angle_deg(at["N"].pos, at["CA"].pos, at["CB"].pos) < was:
        fix.rotate_atoms(side, at["CA"].pos, axis, -2 * OPEN_DEG)
    (tmp_path / "opened").mkdir()
    model = tmp_path / "opened" / "model.cif"
    st.make_mmcif_document().write_file(str(model))
    maps = tmp_path / "opened" / "maps.mtz"
    _maps_from(st, maps, d_min=2.5)
    return model, maps, tyr.seqid.num


def _op(chain, seqid, atoms, kind="angle"):
    return {"op": kind, "chain": chain, "seqid": seqid, "icode": "",
            "altloc": "", "atoms": list(atoms)}


def _positions(path):
    st = gemmi.read_structure(str(path))
    return {(ch.name, r.seqid.num, a.name, a.altloc):
            gemmi.Position(a.pos.x, a.pos.y, a.pos.z)
            for ch in st[0] for r in ch for a in r}


def test_a_standard_angle_is_corrected_where_its_atoms_lose_density(
        tmp_path, monkeypatch):
    _library_or_skip({"TYR"})
    _engine_or_skip()
    model, maps, n = _opened_tyrosine(tmp_path)
    calls = []
    real = coot_rsr.refine_one

    def counted(*a, **k):
        calls.append(k.get("resno_end"))
        return real(*a, **k)

    monkeypatch.setattr(coot_rsr, "refine_one", counted)
    ops = [_op("A", n, ("N", "CA", "CB")), _op("A", n, ("CB", "CA", "C"))]
    rec = fix.apply(str(model), ops, str(tmp_path / "out"), sf=str(maps))

    # Both rows at the residue are judged on one refinement of the zone.
    assert len(calls) == 1, calls
    assert len(rec["operations_applied"]) == 2, rec["operations_declined"]
    for row in rec["operations_applied"]:
        assert row["correction_route"] == "zone_real_space_refinement"
        assert abs(row["z_after"]) <= fix.TARGET_Z, row
        assert abs(row["z_after"]) < abs(row["z_before"]), row
        assert row["refinement"]["weight"] == fix.ZONE_WEIGHT
        assert row["residues_refined"][0].startswith(f"A/{n - 2} ")
        assert row["residues_refined"][-1].startswith(f"A/{n + 2} ")
        d = row["density"]
        assert d["decides"] is False
        # Every moved atom carries its 2mFo-DFc before and after.
        sampled = {(p["residue"], x["atom"]) for p in d["per_residue"]
                   for x in p["atoms"]}
        heavy = {(" ".join(m.split()[:2]), m.split()[2])
                 for m in row["atoms_moved"]}
        assert sampled and sampled == heavy, (sampled ^ heavy)
        for p in d["per_residue"]:
            for x in p["atoms"]:
                assert x["sigma_before"] is not None
                assert x["sigma_after"] is not None
        # The move costs density that the restraint rule refuses, which is
        # what makes this arm a test of the rule's removal.
        assert d["largest_fall_sigma"] > evidence.MAX_FALL_SIGMA, d
        assert d["residues_the_restraint_rule_would_have_refused"], d
        # The target is recorded as reaching the library's bar, and the
        # atoms the refinement moved are named by their full identity.
        assert row["reaches_target_z"] is True, row
        assert row["moved_atom_keys"] and all(
            len(k) == 5 for k in row["moved_atom_keys"])
        # The peptide-link restraints are measured across every peptide
        # bond of the zone and at its two junctions with fixed residues.
        links = row["collateral"]["peptide_link_restraints"]
        bonds = {x["peptide_bond"] for x in links}
        assert f"A/{n - 3}-{n - 2}" in bonds and f"A/{n + 2}-{n + 3}" in bonds, \
            bonds
        assert any(x["restraint"] == "bond C-N" and x["z_after"] is not None
                   for x in links), links
        assert "what_decides" in row and "judge" in row["what_decides"]

    # The file holds the refined zone: atoms moved at the residue and at
    # least one neighbour, and none outside the zone.
    before, after = _positions(model), _positions(rec["output"])
    moved = {k[:2] for k in before
             if k in after and before[k].dist(after[k]) > 1e-3}
    assert ("A", n) in moved, moved
    assert moved - {("A", n)}, "no neighbour of the residue was written"
    assert all(k[0] == "A" and n - 2 <= k[1] <= n + 2 for k in moved), moved
    on_disk = json.loads(pathlib.Path(rec["record"]).read_text())
    assert on_disk["operations_applied"][0]["density"]["per_residue"]


def test_a_refinement_that_leaves_the_report_s_flag_is_applied_and_recorded(
        tmp_path):
    """The library's bar is reached and the report's own figures are not.
    On a call no judge follows the operation declines it; on a driver
    cycle (`judged=True`) it is applied and the miss is recorded."""
    _library_or_skip({"TYR"})
    _engine_or_skip()
    model, maps, n = _opened_tyrosine(tmp_path)
    op = {**_op("A", n, ("N", "CA", "CB")), "report_mean": 150.0,
          "report_stdev": 1.0}
    exc = _raised(lambda: fix.apply(str(model), [op],
                                    str(tmp_path / "direct"), sf=str(maps)))
    assert type(exc).__name__ == "AllDeclined", repr(exc)
    (d,) = exc.record["operations_declined"]
    assert "did not correct the target" in d["declined"], d["declined"]
    assert "report's own mean and sigma" in d["declined"]
    rec = fix.apply(str(model), [op], str(tmp_path / "out"), sf=str(maps),
                    judged=True)
    (row,) = rec["operations_applied"]
    assert row["correction_route"] == "zone_real_space_refinement"
    assert abs(row["z_after"]) <= fix.TARGET_Z, row
    assert row["clears_the_report_threshold"] is False, row
    assert any("report's own mean and sigma" in w
               for w in row["recorded_not_deciding"]), row
    assert row["atoms_moved"]
    assert pathlib.Path(rec["output"]).is_file()


def test_a_ligand_angle_keeps_the_rigid_operation_and_its_density_condition(
        tmp_path, monkeypatch):
    _library_or_skip({"GOL"})
    sys.path.insert(0, str(TESTS))
    import make_portable_ligand_fixture as P
    st = P.build()
    gol = next(r for c in st[0] for r in c if r.name == "GOL")
    at = {a.name: a for a in gol}
    axis = fix.angle_normal(at["C2"].pos, at["C1"].pos, at["O1"].pos)
    was = measure._angle_deg(at["C2"].pos, at["C1"].pos, at["O1"].pos)
    fix.rotate_atoms([at["O1"]], at["C1"].pos, axis, 15.0)
    if measure._angle_deg(at["C2"].pos, at["C1"].pos, at["O1"].pos) < was:
        fix.rotate_atoms([at["O1"]], at["C1"].pos, axis, -30.0)
    (tmp_path / "in").mkdir()
    model = tmp_path / "in" / "model.cif"
    st.make_mmcif_document().write_file(str(model))
    maps = tmp_path / "in" / "maps.mtz"
    _maps_from(st, maps)

    def engine_must_not_run(*a, **k):
        raise AssertionError("the zone refinement ran for a ligand")

    monkeypatch.setattr(coot_rsr, "refine_one", engine_must_not_run)
    with pytest.raises(fix.AllDeclined) as caught:
        fix.apply(str(model), [_op("B", 102, ("C2", "C1", "O1"))],
                  str(tmp_path / "out"), sf=str(maps))
    (row,) = caught.value.record["operations_declined"]
    assert "density" in row["declined"], row["declined"]
    assert "correction_route" not in row
    assert "attempted_rotation_deg" in row, sorted(row)


def _rigid_must_not_run(monkeypatch):
    def rigid(*a, **k):
        raise AssertionError("a rigid operation stood in for the refinement")

    monkeypatch.setitem(fix._DISPATCH, "angle", rigid)
    monkeypatch.setattr(fix, "op_angle", rigid)


def _raised(call):
    """What `call` raised, or None. Read by type name, so the arm states
    its expectation even where the type does not exist."""
    try:
        call()
    except Exception as exc:                                  # noqa: BLE001
        return exc
    return None


def test_an_engine_that_cannot_run_is_a_visible_failure(tmp_path,
                                                         monkeypatch):
    _library_or_skip({"TYR"})
    model, maps, n = _synthetic(tmp_path)

    def absent():
        raise coot_rsr.MiniRsrUnavailable(
            "coot-mini-rsr is not on PATH (planted by this control)")

    monkeypatch.setattr(coot_rsr, "find_mini_rsr", absent)
    _rigid_must_not_run(monkeypatch)
    out = tmp_path / "out"
    exc = _raised(lambda: fix.apply(str(model),
                                    [_op("A", n, ("N", "CA", "CB"))],
                                    str(out), sf=str(maps)))
    assert type(exc).__name__ == "ZoneRefinementFailed", repr(exc)
    assert not isinstance(exc, fix.AllDeclined)
    rec = exc.record
    assert rec["operations_applied"] == [] and rec["output"] is None
    (row,) = rec["operations_not_run"]
    assert "planted by this control" in row["could_not_run"]
    assert "planted by this control" in str(exc)
    assert not list(out.glob("*.cif")) and not list(out.glob(".candidate*"))
    assert json.loads((out / "geometry_edits.json").read_text())[
        "state"] == "zone_refinement_did_not_run"


def test_an_engine_that_writes_nothing_is_a_visible_failure(tmp_path,
                                                            monkeypatch):
    _library_or_skip({"TYR"})
    model, maps, n = _synthetic(tmp_path)
    monkeypatch.setattr(coot_rsr, "find_mini_rsr", lambda: "/planted/engine")
    monkeypatch.setattr(coot_rsr, "refine_one", lambda *a, **k: {
        "ran": False, "returncode": -11,
        "why": "coot-mini-rsr exited -11 and wrote no output (planted)"})
    _rigid_must_not_run(monkeypatch)
    exc = _raised(lambda: fix.apply(str(model),
                                    [_op("A", n, ("N", "CA", "CB"))],
                                    str(tmp_path / "out"), sf=str(maps)))
    assert type(exc).__name__ == "ZoneRefinementFailed", repr(exc)
    (row,) = exc.record["operations_not_run"]
    assert "wrote no output (planted)" in row["could_not_run"]


def _planted_engine(monkeypatch, edit):
    """Stand in for the engine: copy its input to its output, applying
    `edit(structure)` first, and report that it ran."""
    def fake(pdb_in, pdb_out, mtz, chain, resno, **k):
        st = gemmi.read_structure(str(pdb_in))
        edit(st)
        st.write_pdb(str(pdb_out))
        return {"ran": True, "returncode": 0, "argv": ["planted"],
                "entered_ccp4_by": "planted"}

    monkeypatch.setattr(coot_rsr, "find_mini_rsr", lambda: "/planted/engine")
    monkeypatch.setattr(coot_rsr, "refine_one", fake)


def _ideal_angle(code, names):
    rt = library.restraints({code})[code].rt
    a, b, c = names
    return next(x.value for x in rt.angles
                if {x.id1.atom, x.id3.atom} == {a, c} and x.id2.atom == b)


def _correct_the_target(st, n, chain="A"):
    """Rotate residue `n`'s side chain about CA, in the N-CA-CB plane,
    until N-CA-CB sits at the library's ideal. No bond changes and the
    backbone does not move."""
    res = next(r for r in st[0][chain] if r.seqid.num == n)
    at = {a.name: a for a in res}
    ideal = _ideal_angle(res.name, ("N", "CA", "CB"))

    def now():
        return measure._angle_deg(at["N"].pos, at["CA"].pos, at["CB"].pos)

    turn = ideal - now()
    axis = fix.angle_normal(at["N"].pos, at["CA"].pos, at["CB"].pos)
    side = [a for a in res if a.name not in ("N", "CA", "C", "O")]
    fix.rotate_atoms(side, at["CA"].pos, axis, turn)
    if abs(now() - ideal) > 1e-3:
        fix.rotate_atoms(side, at["CA"].pos, axis, -2 * turn)
    assert abs(now() - ideal) < 1e-3


def _stretch(st, n, a1, a2, by, chain="A"):
    """Move atom `a2` of residue `n` away from `a1` along their bond by
    `by` Angstrom. The angles at `a1` and the plane do not change."""
    res = next(r for r in st[0][chain] if r.seqid.num == n)
    p1, p2 = res[a1][0].pos, res[a2][0].pos
    v = p2 - p1
    s = (v.length() + by) / v.length()
    res[a2][0].pos = gemmi.Position(p1.x + v.x * s, p1.y + v.y * s,
                                    p1.z + v.z * s)


def _nudge(st, n, chain="A"):
    """Lengthen the CA-CB bond of the residue after `n` by 0.04 A, about
    two library sigmas, from a bond inside `fix.TARGET_Z` on the
    synthetic chain: one atom moves, no restraint leaves
    `fix.COLLATERAL_Z`, and residue `n` is untouched."""
    _stretch(st, n + 1, "CA", "CB", 0.04, chain=chain)


def _a_satisfied_angle(model, n):
    """An angle of the tyrosine already inside `fix.TARGET_Z`, so that
    an arm can isolate a refusal that is not about the target."""
    st = gemmi.read_structure(str(model))
    tyr = next(r for r in st[0]["A"] if r.seqid.num == n)
    rt = library.restraints({"TYR"})["TYR"].rt
    z = fix._residue_restraints(rt, tyr, "")
    key = next(k for k, v in sorted(z.items())
               if k[0] == "angle" and abs(v) <= fix.TARGET_Z)
    return list(key[1])


def test_an_atom_moved_outside_the_zone_is_a_visible_failure(tmp_path,
                                                             monkeypatch):
    _library_or_skip({"TYR"})
    model, maps, n = _synthetic(tmp_path)

    def outside(st):
        a = next(r for r in st[0]["A"] if r.seqid.num == n + 4)[0]
        a.pos = gemmi.Position(a.pos.x + 0.5, a.pos.y, a.pos.z)

    _planted_engine(monkeypatch, outside)
    _rigid_must_not_run(monkeypatch)
    exc = _raised(lambda: fix.apply(str(model),
                                    [_op("A", n, ("N", "CA", "CB"))],
                                    str(tmp_path / "out"), sf=str(maps)))
    assert type(exc).__name__ == "ZoneRefinementFailed", repr(exc)
    (row,) = exc.record["operations_not_run"]
    assert "outside the zone" in row["could_not_run"], row


def test_a_zone_atom_the_engine_drops_is_a_visible_failure(tmp_path,
                                                           monkeypatch):
    _library_or_skip({"TYR"})
    model, maps, n = _synthetic(tmp_path)

    def drop(st):
        r = next(r for r in st[0]["A"] if r.seqid.num == n + 1)
        r.remove_atom(r[len(r) - 1].name, r[len(r) - 1].altloc)

    _planted_engine(monkeypatch, drop)
    exc = _raised(lambda: fix.apply(str(model),
                                    [_op("A", n, ("N", "CA", "CB"))],
                                    str(tmp_path / "out"), sf=str(maps)))
    assert type(exc).__name__ == "ZoneRefinementFailed", repr(exc)
    (row,) = exc.record["operations_not_run"]
    assert "missing" in row["could_not_run"], row


def test_a_refinement_that_creates_a_clash_is_applied_and_recorded(
        tmp_path, monkeypatch):
    """The per-pair contact comparison runs over the zone, symmetry mates
    included. On a call no judge follows it declines the operation and
    the zone is restored; on a driver cycle it is recorded and the
    cycle's judge decides on the contacts at the moved atoms."""
    _library_or_skip({"TYR"})
    model, maps, n = _synthetic(tmp_path)
    target = _a_satisfied_angle(model, n)

    def collide(st):
        # The zone's last residue is translated rigidly until its CA sits
        # 1.0 A from the nearest atom it is not bonded to, so no
        # restraint of the zone changes and only a contact does.
        res = next(r for r in st[0]["A"] if r.seqid.num == n + 2)
        ca = res["CA"][0].pos
        others = [a.pos for ch in st[0] for r in ch for a in r
                  if not (ch.name == "A" and n + 1 <= r.seqid.num <= n + 3)]
        near = min(others, key=lambda p: p.dist(ca))
        d = near.dist(ca)
        f = (d - 1.0) / d
        dx, dy, dz = ((near.x - ca.x) * f, (near.y - ca.y) * f,
                      (near.z - ca.z) * f)
        for a in res:
            a.pos = gemmi.Position(a.pos.x + dx, a.pos.y + dy,
                                   a.pos.z + dz)

    _planted_engine(monkeypatch, collide)
    exc = _raised(lambda: fix.apply(str(model), [_op("A", n, target)],
                                    str(tmp_path / "direct"), sf=str(maps)))
    assert type(exc).__name__ == "AllDeclined", repr(exc)
    (d,) = exc.record["operations_declined"]
    assert "would create a clash" in d["declined"], d["declined"]
    assert d["atoms_moved"] == [] and not list(
        (tmp_path / "direct").glob("*.cif"))
    rec = fix.apply(str(model), [_op("A", n, target)], str(tmp_path / "out"),
                    sf=str(maps), judged=True)
    (row,) = rec["operations_applied"]
    assert row["correction_route"] == "zone_real_space_refinement"
    assert row["contacts_worsened"], row
    assert any("clash bar" in w for w in row["recorded_not_deciding"]), row
    assert pathlib.Path(rec["output"]).is_file()


def test_a_refinement_that_breaks_a_satisfied_restraint_is_applied_and_recorded(
        tmp_path):
    """Measured on the unregularised synthetic chain, whose strained
    backbone the refinement relieves by stretching a satisfied bond. On a
    call no judge follows the operation declines it. On a driver cycle
    the pushed restraint is recorded on the operation, where the judge
    reads it (`cycle.zone_geometry`), and in the final pass, which does
    not refuse the write on a restraint inside an applied zone."""
    from depverdict.refine import cycle
    _library_or_skip({"TYR"})
    _engine_or_skip()
    model, maps, n = _synthetic(tmp_path)
    op = _op("A", n, ("N", "CA", "CB"))
    exc = _raised(lambda: fix.apply(str(model), [op],
                                    str(tmp_path / "direct"), sf=str(maps)))
    assert type(exc).__name__ == "AllDeclined", repr(exc)
    (d,) = exc.record["operations_declined"]
    assert "would push restraints" in d["declined"], d["declined"]
    rec = fix.apply(str(model), [_op("A", n, ("N", "CA", "CB"))],
                    str(tmp_path / "out"), sf=str(maps), judged=True)
    (row,) = rec["operations_applied"]
    pushed = row["collateral"]["restraints_of_the_zone_pushed_past_collateral_z"]
    assert pushed, row["collateral"]
    assert any("past it on the result" in w
               for w in row["for_the_cycle_judge"]), row["for_the_cycle_judge"]
    geometry = cycle.zone_geometry(rec)
    assert set(pushed) <= set(geometry["pushed"]), geometry
    in_zone = rec["final_pass"][
        "inside_an_applied_zone_refinement_recorded_not_refusing"]
    assert in_zone and all(n - 2 <= d["seqid"] <= n + 2 for d in in_zone)
    assert rec["final_pass"]["satisfied_before_and_violated_after"] == 0
    assert pathlib.Path(rec["output"]).is_file()


def test_a_geometry_only_run_keeps_the_rigid_operation(tmp_path,
                                                       monkeypatch):
    """With no map there is nothing to refine against, so a declared
    geometry-only run keeps the rigid operation and says so."""
    _library_or_skip({"TYR"})
    model, _maps, n = _synthetic(tmp_path)

    def engine_must_not_run(*a, **k):
        raise AssertionError("the zone refinement ran without a map")

    monkeypatch.setattr(coot_rsr, "refine_one", engine_must_not_run)
    try:
        rec = fix.apply(str(model), [_op("A", n, ("N", "CA", "CB"))],
                        str(tmp_path / "out"), geometry_only=True)
    except fix.GeometryError as exc:
        rec = exc.record
    assert rec["density_assessed"] is False
    rows = rec["operations_applied"] + rec["operations_declined"]
    assert rows and all("correction_route" not in r for r in rows)
    assert "geometry_only" in rec["zone_refinement"]["not_used_because"]


def test_the_engine_is_asked_for_the_zone(tmp_path, monkeypatch):
    """`refine_one` passes the zone's last residue as `--resno-end`."""
    seen = {}

    class Done:
        returncode, stdout, stderr = 0, "", ""

    def fake_run(argv, timeout=0, cwd=None):
        seen["argv"] = argv
        # The engine runs in a directory of its own under fixed relative
        # names, so its output path is relative to `cwd`.
        pathlib.Path(cwd, argv[argv.index("--pdbout") + 1]).write_text(
            "END\n")
        return Done(), "planted"

    monkeypatch.setattr(coot_rsr.ccp4, "run", fake_run)
    (tmp_path / "in.pdb").write_text("END\n")
    coot_rsr.refine_one(tmp_path / "in.pdb", tmp_path / "out.pdb", "m.mtz",
                        "A", 12, resno_end=16, weight=18.0, exe="engine")
    argv = seen["argv"]
    assert argv[argv.index("--pdbin") + 1] == coot_rsr.CALL_INPUT
    assert argv[argv.index("--hklin") + 1] == coot_rsr.CALL_MAP
    assert (tmp_path / "out.pdb").read_text() == "END\n"
    assert argv[argv.index("--resno-start") + 1] == "12"
    assert argv[argv.index("--resno-end") + 1] == "16"
    assert argv[argv.index("--weight") + 1] == "18.0"
    coot_rsr.refine_one(tmp_path / "in.pdb", tmp_path / "out.pdb", "m.mtz",
                        "A", 12, exe="engine")
    argv = seen["argv"]
    assert argv[argv.index("--resno-end") + 1] == "12"


def _policy_row(resname, standard_polymer_residue=None):
    row = {"kind": "angle", "index": 0, "where": "B/100",
            "resname": resname, "atoms": ["N", "CA", "CB"],
            "observed": 100.0, "z": -6.0, "report_mean": 110.0,
            "report_stdev": 1.7, "ceiling_against_report": 0.9,
            "library_ideal": 111.53, "library_sigma": 3.0,
            "spans_a_peptide_bond": False, "source": "standard_geometry",
            "outlier_bar_abs_z": 5.0, "library_correction_applicable": True,
            "density": {"verdict": "not_supported",
                        "worst_fall_sigma": 0.53}}
    if standard_polymer_residue is not None:
        row["standard_polymer_residue"] = standard_polymer_residue
    return row


@pytest.mark.parametrize("resname, stamp, standard", [
    ("VAL", True, True), ("MSE", False, False),
    # The writer's classification decides, not the name: a standard
    # amino acid the writer does not treat as standard, and a row that
    # carries no classification, keep the density's say.
    ("VAL", False, False), ("VAL", None, False)])
def test_the_policy_weighs_density_only_away_from_a_standard_residue(
        resname, stamp, standard):
    """A measured fall in density refuses the correction where the writer
    takes the rigid route and decides nothing where it refines a zone."""
    from depverdict.orchestrate import policy as P
    state = {"maps_used": {"status": "MEASURED", "value": "maps.mtz"}}
    row = _policy_row(resname, stamp)
    r14 = P.BRANCHES["R14_the_density_refuses_this_correction"].fn(
        row, state, {})
    r15 = P.BRANCHES["R15_geometry_correction_is_indicated"].fn(
        row, state, {})
    if standard:
        assert r14 is None, r14
        assert r15 is not None and r15["catalogue_id"] == "geometry.angle"
        assert "is not a condition" in r15["because"], r15["because"]
        assert "judge keeps it only where" in r15["because"], r15["because"]
        assert "new or deeper by more than 0.1 A" in r15["because"]
        assert "13 of 13" not in r15["because"]
    else:
        assert r14 is not None and "density" in r14["because"], r14
        assert r15 is None, r15



# --------------------------------------------------------------- the bond


def test_a_standard_bond_is_corrected_by_the_zone_refinement(tmp_path):
    """A bond at a standard amino acid goes through the zone refinement,
    not the rigid translation, and is applied with the bond recorded."""
    _library_or_skip({"TYR"})
    _engine_or_skip()
    st, tyr = _regularised(tmp_path)
    at = {a.name: a for a in tyr}
    ca, cb = at["CA"].pos, at["CB"].pos
    v = cb - ca
    s = (v.length() + 0.25) / v.length()
    at["CB"].pos = gemmi.Position(ca.x + v.x * s, ca.y + v.y * s,
                                  ca.z + v.z * s)
    (tmp_path / "stretched").mkdir()
    model = tmp_path / "stretched" / "model.cif"
    st.make_mmcif_document().write_file(str(model))
    maps = tmp_path / "stretched" / "maps.mtz"
    _maps_from(st, maps, d_min=2.5)
    rec = fix.apply(str(model), [_op("A", tyr.seqid.num, ("CA", "CB"),
                                     kind="bond")],
                    str(tmp_path / "out"), sf=str(maps))
    (row,) = rec["operations_applied"]
    assert row["correction_route"] == "zone_real_space_refinement", row
    assert abs(row["z_after"]) < abs(row["z_before"]), row
    assert abs(row["length_after"] - row["ideal"]) < abs(
        row["length_before"] - row["ideal"]), row
    assert "attempted_translation_A" not in row


# ------------------------------------------------- the zone stops short


def test_the_zone_stops_short_of_a_modified_residue(tmp_path, monkeypatch):
    """A residue that is not a standard amino acid is not refined: the
    zone shrinks at it, and the engine is asked for the shorter range."""
    _library_or_skip({"TYR", "MSE"})
    model, maps, n = _synthetic(tmp_path)
    st = gemmi.read_structure(str(model))
    next(r for r in st[0]["A"] if r.seqid.num == n + 1).name = "MSE"
    st.setup_entities()
    chain = st[0]["A"]
    tyr = next(r for r in chain if r.seqid.num == n)
    assert [r.seqid.num for r in fix.zone_of(chain, tyr)] == [n - 2, n - 1, n]
    mod = tmp_path / "in" / "with_mse.cif"
    st.make_mmcif_document().write_file(str(mod))
    seen = []

    def fake(pdb_in, pdb_out, mtz, ch, resno, **k):
        seen.append((resno, k.get("resno_end")))
        s = gemmi.read_structure(str(pdb_in))
        r = next(r for r in s[0][ch] if r.seqid.num == n)
        r["CB"][0].pos = gemmi.Position(r["CB"][0].pos.x + 0.05,
                                        r["CB"][0].pos.y, r["CB"][0].pos.z)
        s.write_pdb(str(pdb_out))
        return {"ran": True, "returncode": 0, "argv": ["planted"]}

    monkeypatch.setattr(coot_rsr, "find_mini_rsr", lambda: "/planted/engine")
    monkeypatch.setattr(coot_rsr, "refine_one", fake)
    rec = fix.apply(str(mod), [_op("A", n, ("N", "CA", "CB"))],
                    str(tmp_path / "out"), sf=str(maps), judged=True)
    assert seen == [(n - 2, n)], seen
    (row,) = rec["operations_applied"]
    held = row["refinement"][
        "residues_held_outside_the_zone_short_of_a_non_standard_residue"]
    assert held[0].startswith(f"A/{n + 1} MSE"), held
    assert not any(r.startswith(f"A/{n + 1}")
                   for r in row["residues_refined"])


# ------------------------------------------------ a link out of the zone


def _with_linked_ligand(tmp_path, offset):
    """The synthetic model with an acetate bonded by a declared covalent
    link to the CB of the chain A residue `offset` from the tyrosine.
    Returns (model, maps, tyrosine number, linked residue number)."""
    model, maps, n = _synthetic(tmp_path)
    seqid = n + offset
    st = gemmi.read_structure(str(model))
    res = next(r for r in st[0]["A"] if r.seqid.num == seqid)
    cb = res["CB"][0].pos
    lig = gemmi.Residue()
    lig.name, lig.seqid, lig.het_flag = "ACT", gemmi.SeqId(1, " "), "H"
    for name, el, dx in (("C", "C", 1.5), ("CH3", "C", 2.9), ("O", "O", 1.5),
                         ("OXT", "O", 1.5)):
        a = gemmi.Atom()
        a.name, a.element = name, gemmi.Element(el)
        dy = {"O": 1.1, "OXT": -1.1}.get(name, 0.0)
        a.pos = gemmi.Position(cb.x + dx, cb.y + dy, cb.z)
        a.occ, a.b_iso = 1.0, 30.0
        lig.add_atom(a)
    ch = gemmi.Chain("L")
    ch.add_residue(lig)
    st[0].add_chain(ch)
    con = gemmi.Connection()
    con.name, con.type = "covale1", gemmi.ConnectionType.Covale
    con.partner1 = gemmi.AtomAddress("A", gemmi.SeqId(seqid, " "), res.name,
                                     "CB", "\0")
    con.partner2 = gemmi.AtomAddress("L", gemmi.SeqId(1, " "), "ACT", "C",
                                     "\0")
    st.connections.append(con)
    st.setup_entities()
    out = tmp_path / "in" / "linked.cif"
    st.make_mmcif_document().write_file(str(out))
    assert gemmi.read_structure(str(out)).connections, "no link was written"
    return out, maps, n, seqid


@pytest.mark.parametrize("offset", [0, -1])
def test_a_link_from_the_zone_to_an_absent_atom_refuses_the_refinement(
        tmp_path, monkeypatch, offset):
    """A covalent link from a zone residue, the corrected one or a
    neighbour, to a ligand the engine is not given is named, and the
    refinement is not run."""
    _library_or_skip({"TYR", "ACT"})
    model, maps, n, seqid = _with_linked_ligand(tmp_path, offset)
    called = []
    monkeypatch.setattr(coot_rsr, "find_mini_rsr", lambda: "/planted/engine")
    monkeypatch.setattr(coot_rsr, "refine_one",
                        lambda *a, **k: called.append(1) or {"ran": False})
    _rigid_must_not_run(monkeypatch)
    exc = _raised(lambda: fix.apply(str(model),
                                    [_op("A", n, ("N", "CA", "CB"))],
                                    str(tmp_path / "out"), sf=str(maps)))
    assert type(exc).__name__ == "ZoneRefinementFailed", repr(exc)
    assert not called, "the engine was run on a zone with a link out of it"
    assert f"A/{seqid} " in str(exc) and "L/1 ACT C" in str(exc), str(exc)
    (row,) = exc.record["operations_not_run"]
    assert row["refinement"]["links_that_refuse_the_refinement"], row


def _with_a_polymer_link(tmp_path, offset, kind):
    """The synthetic model with a declared link of `kind` from the CB of
    the chain A residue `offset` from the tyrosine to the C of chain B's
    first residue, an atom the engine is given. `kind` is a gemmi
    connection type, or `covale_sugar`, written as that `conn_type_id`,
    which gemmi reads as Unknown. Returns (model, maps, tyrosine number,
    linked residue number, the partner's label)."""
    model, maps, n = _synthetic(tmp_path)
    seqid = n + offset
    st = gemmi.read_structure(str(model))
    res = next(r for r in st[0]["A"] if r.seqid.num == seqid)
    b1 = st[0]["B"][0]
    con = gemmi.Connection()
    con.name = "link1"
    con.type = getattr(gemmi.ConnectionType,
                       "Covale" if kind == "covale_sugar" else kind)
    con.partner1 = gemmi.AtomAddress("A", gemmi.SeqId(seqid, " "), res.name,
                                     "CB", "\0")
    con.partner2 = gemmi.AtomAddress("B", b1.seqid, b1.name, "C", "\0")
    st.connections.append(con)
    st.setup_entities()
    doc = st.make_mmcif_document()
    if kind == "covale_sugar":
        col = doc.sole_block().find_values("_struct_conn.conn_type_id")
        assert len(col) == 1
        col[0] = "covale_sugar"
    out = tmp_path / "in" / "polymer_link.cif"
    doc.write_file(str(out))
    (got,) = gemmi.read_structure(str(out)).connections
    assert fix._connection_type(got) == (
        "Unknown" if kind == "covale_sugar" else kind), got.type
    return out, maps, n, seqid, f"B/{b1.seqid.num} {b1.name} C"


@pytest.mark.parametrize("kind", ["Covale", "Disulf", "MetalC",
                                  "covale_sugar"])
@pytest.mark.parametrize("offset", [-2, -1, 0, 1, 2])
def test_a_declared_link_at_a_zone_residue_refuses_whatever_the_partner(
        tmp_path, monkeypatch, offset, kind):
    """A covalent, disulfide, metal or unknown-type link in which an atom
    of any zone residue takes part refuses the refinement, although its
    partner is a polymer atom the engine is given: the engine is given no
    restraint for the link."""
    _library_or_skip({"TYR"})
    model, maps, n, seqid, partner = _with_a_polymer_link(
        tmp_path, offset, kind)
    called = []
    monkeypatch.setattr(coot_rsr, "find_mini_rsr", lambda: "/planted/engine")
    monkeypatch.setattr(coot_rsr, "refine_one",
                        lambda *a, **k: called.append(1)
                        or {"ran": False, "why": "planted: the engine ran"})
    _rigid_must_not_run(monkeypatch)
    exc = _raised(lambda: fix.apply(str(model),
                                    [_op("A", n, ("N", "CA", "CB"))],
                                    str(tmp_path / "out"), sf=str(maps)))
    assert not called, "the engine was run on a zone with a declared link"
    assert type(exc).__name__ == "ZoneRefinementFailed", repr(exc)
    assert f"A/{seqid} " in str(exc) and partner in str(exc), str(exc)
    (row,) = exc.record["operations_not_run"]
    (link,) = row["refinement"]["links_that_refuse_the_refinement"]
    assert partner in link, link


@pytest.mark.parametrize("offset, kind", [(-3, "Covale"), (3, "Covale"),
                                          (0, "Hydrog")])
def test_a_link_outside_the_zone_or_a_hydrogen_bond_does_not_refuse(
        tmp_path, monkeypatch, offset, kind):
    """The edges from the other side: a covalent link three residues away
    is outside the zone, and a hydrogen-bond record is not a bond, so the
    engine runs."""
    _library_or_skip({"TYR"})
    model, maps, n, _seqid, _partner = _with_a_polymer_link(
        tmp_path, offset, kind)
    called = []

    def edit(st):
        called.append(1)
        _correct_the_target(st, n)

    _planted_engine(monkeypatch, edit)
    rec = fix.apply(str(model), [_op("A", n, ("N", "CA", "CB"))],
                    str(tmp_path / "out"), sf=str(maps))
    assert called, "the engine was not run"
    (row,) = rec["operations_applied"]
    assert row["correction_route"] == "zone_real_space_refinement"


# ------------------------------------------- the classification is one


def test_the_state_stamps_the_writer_s_classification(tmp_path):
    """The policy reads the writer's own classification from the row, so
    a standard amino acid the writer does not treat as standard reads the
    same to both."""
    from depverdict.orchestrate import policy as P, state as S
    model, _maps, n = _synthetic(tmp_path)
    st = gemmi.read_structure(str(model))
    free = next(r for r in st[0]["A"] if r.seqid.num == n).clone()
    free.seqid, free.het_flag = gemmi.SeqId(1, " "), "H"
    for a in free:
        a.pos = gemmi.Position(a.pos.x + 20.0, a.pos.y, a.pos.z)
    ch = gemmi.Chain("T")
    ch.add_residue(free)
    st[0].add_chain(ch)
    path = tmp_path / "in" / "free_tyr.cif"
    st.make_mmcif_document().write_file(str(path))
    back = gemmi.read_structure(str(path))
    back.setup_entities()
    for where, chain, num in ((f"A/{n}", "A", n), ("T/1", "T", 1)):
        c = back[0][chain]
        r = next(r for r in c if r.seqid.num == num)
        o = {"atoms": ["N", "CA", "CB"], "observed": 100.0, "z": -6.0,
             "resname": "TYR", "source": "standard_geometry"}
        row = S._flag_row(where, o, "angle", model=str(path))
        assert row["standard_polymer_residue"] is \
            fix.standard_polymer_residue(c, r), (where, row)
    assert S._flag_row(f"A/{n}", o, "angle", model=str(path))[
        "standard_polymer_residue"] is True
    row = S._flag_row("T/1", o, "angle", model=str(path))
    assert row["standard_polymer_residue"] is False
    assert fix.standard_amino_acid("TYR")
    state = {"maps_used": {"status": "MEASURED", "value": "maps.mtz"}}
    p_row = {**_policy_row("TYR"), "standard_polymer_residue":
             row["standard_polymer_residue"]}
    assert P.BRANCHES["R14_the_density_refuses_this_correction"].fn(
        p_row, state, {}) is not None


# -------------------------------- three rows at a standard residue


def _three_rows_state(n):
    rows = [{"where": f"A/{n}", "atoms": atoms, "observed": obs, "z": z,
             "report_mean": mean, "report_stdev": 1.5, "resname": "TYR"}
            for atoms, obs, z, mean in (
                (["N", "CA", "CB"], 100.0, -6.5, 110.0),
                (["CB", "CA", "C"], 122.0, 6.0, 110.0),
                (["N", "CA", "C"], 98.0, -6.1, 111.0))]
    return {"validation_flags": {"angle": {"status": "MEASURED",
                                           "outliers": rows}}}


def test_three_rows_at_a_standard_residue_reach_the_zone_refinement(
        tmp_path):
    """Three angle rows at a standard amino acid would collapse to a rigid
    idealisation, which an angle decision cannot drive. With the model and
    a map they stay angle operations for the zone refinement; without a
    map the collapse is kept."""
    from depverdict.orchestrate import driver as D
    model, _maps, n = _synthetic(tmp_path)
    call = {"required": ["operations"], "sub_operation": "angle"}
    ops, why = D._operations_from_state(
        _three_rows_state(n), call, decision={"where": f"A/{n}"},
        model=str(model), zone_refinement=True)
    assert [o["op"] for o in ops] == ["angle", "angle"], (ops, why)
    assert {tuple(o["atoms"]) for o in ops} == {("N", "CA", "CB"),
                                                 ("CB", "CA", "C")}
    ops, why = D._operations_from_state(
        _three_rows_state(n), call, decision={"where": f"A/{n}"},
        model=str(model), zone_refinement=False)
    assert ops == [] and "'angle'" in why, (ops, why)


# --------------------------------------------- the catalogue's status


def test_the_zone_route_is_marked_unvalidated_in_the_catalogue():
    from depverdict.orchestrate import catalogue as C
    for oid in ("geometry.angle", "geometry.bond"):
        rec = C.record_for(next(o for o in C.OPERATIONS if o.id == oid))
        by_route = rec["independently_tested_by_route"]
        assert by_route["zone_real_space_refinement"] == C.UNVALIDATED, rec
        assert by_route["rigid"] == C.VALIDATED


# ------------------------------------------------- through the driver


def _brief(model):
    """A state brief with fixed MolProbity figures, so that the driver's
    judge is decided by what the zone refinement did to the contacts."""
    import hashlib
    sha = hashlib.sha256(pathlib.Path(model).read_bytes()).hexdigest()[:12]

    def node(v):
        return {"status": "MEASURED", "value": v, "measured_by": "a test"}
    return {"model": {"path": str(model), "sha256_12": sha, "n_atoms": 0,
                      "spacegroup": "P 21 21 21", "chains": ["A", "B"]},
            "independent_quality": {"clashscore": node(4.2),
                                    "rotamer_outlier_percent": node(1.0)},
            "global_fit": {"recalculated": {
                "r_free": node(0.30),
                "r_work": {"status": "NOT MEASURED", "value": None,
                           "reason": "not needed by this test"},
                "map_coefficients": node("NOT_WRITTEN.mtz")}},
            "disordered_regions": {"do_not_fit": []},
            "n_not_measured": 0}


def _drive(tmp_path, monkeypatch, model, maps, ops, where):
    """One driver cycle of `geometry.angle` with the given operations."""
    from depverdict.orchestrate import driver as D
    from depverdict.refine import paired
    monkeypatch.setattr(D, "state_of", lambda m, **kw: _brief(m))
    monkeypatch.setattr(paired, "free_set_interval", lambda *a, **k: {
        "interval": None, "by_definition": {},
        "undecided_because": "the stand-in states name no map coefficients"})
    decision = {"operation_id": "geometry.angle", "chosen_by": "a test",
                "because": "the zone refinement's judge is exercised",
                "where": where, "kwargs": {"operations": ops}}
    return D.iterate(str(model), decision, str(tmp_path / "cycle"),
                     maps=str(maps), secondary=False, iteration=1)


def _decision_log(tmp_path, row):
    """DECISION_LOG.md rendered from this one row."""
    from depverdict.orchestrate import driver as D
    from depverdict.refine import cycle
    log = tmp_path / "decision_log.jsonl"
    log.write_text(json.dumps(D._jsonable(row)) + "\n")
    md = tmp_path / "DECISION_LOG.md"
    D._render(log, md, {"criteria": cycle.CRITERIA,
                        "required_criteria": list(D.REQUIRE)})
    return md.read_text()


def _mate_image(st, atom):
    """The heavy atom outside the asymmetric unit nearest to `atom`, and
    the position of that copy."""
    ns = gemmi.NeighborSearch(st[0], st.cell, 12.0).populate()
    best = None
    for m in ns.find_atoms(atom.pos, "\0", radius=12.0):
        cra = m.to_cra(st[0])
        if cra.atom.element == gemmi.Element("H"):
            continue
        ni = st.cell.find_nearest_pbc_image(atom.pos, cra.atom.pos,
                                            m.image_idx)
        if ni.same_asu():
            continue
        if best is None or ni.dist() < best[0]:
            best = (ni.dist(), cra, ni)
    assert best is not None, "no symmetry copy within 12 A"
    d, cra, ni = best
    f = st.cell.fractionalize(cra.atom.pos)
    if ni.sym_idx:
        f = st.cell.images[ni.sym_idx - 1].apply(f)
    fa = st.cell.fractionalize(atom.pos)
    pos = st.cell.orthogonalize(gemmi.Fractional(
        f.x + round(fa.x - f.x), f.y + round(fa.y - f.y),
        f.z + round(fa.z - f.z)))
    assert abs(pos.dist(atom.pos) - d) < 1e-3
    return cra, pos


def test_a_zone_refinement_pushed_into_a_symmetry_mate_is_rolled_back(
        tmp_path, monkeypatch):
    """The engine (planted) puts the CB of the zone's last residue 1.0 A
    from a copy of a neighbouring molecule. MolProbity's figures are held
    equal, so the contact count at the moved atoms, symmetry mates
    included, is what decides, and the pairs are named."""
    _library_or_skip({"TYR"})
    model, maps, n = _synthetic(tmp_path)
    last = next(r for r in gemmi.read_structure(str(model))[0]["A"]
                if r.seqid.num == n + 2).name
    named = {}

    def into_a_mate(st):
        st.setup_entities()
        _correct_the_target(st, n)
        res = next(r for r in st[0]["A"] if r.seqid.num == n + 2)
        cb = res["CB"][0]
        cra, pos = _mate_image(st, cb)
        named["partner"] = f"{cra.chain.name}/{cra.residue.seqid.num}"
        v = pos - cb.pos
        s = (v.length() - 1.0) / v.length()
        cb.pos = gemmi.Position(cb.pos.x + v.x * s, cb.pos.y + v.y * s,
                                cb.pos.z + v.z * s)

    _planted_engine(monkeypatch, into_a_mate)
    row = _drive(tmp_path, monkeypatch, model, maps,
                 [_op("A", n, ("N", "CA", "CB"))], f"A/{n}")
    # Applied and judged, not declined by the operation: the driver tells
    # the writer that its judge follows.
    assert row["outcome"] == "ROLLED_BACK", (row["outcome"], row.get("why"))
    v = row["verdict"]
    # The CB moved 1.0 A from the copy also stretches its own CA-CB bond,
    # which the zone's restraint criterion fails as well. The target was
    # corrected, so that criterion passes.
    assert v["failed_criteria"] == ["zone_contacts_at_moved_atoms",
                                    "zone_restraints_kept_inside_collateral_z"
                                    ], v["failed_criteria"]
    assert v["verdicts"]["zone_targets_closer_to_the_ideal"] == "PASS"
    zc = row["zone_contacts"]
    assert zc["counted"] and zc["n_worsened"] > zc["bar"], zc
    # Every contact the move worsened is with a copy outside the
    # asymmetric unit, which MolProbity's clashscore does not see.
    assert zc["worsened"] and all(p["partner_outside_the_asymmetric_unit"]
                                  for p in zc["worsened"]), zc["worsened"]
    text = next(r for r in v["reasons"] if "worsened" in r)
    assert f"A/{n + 2} {last} CB" in text, text
    assert named["partner"] in text and "a symmetry mate" in text
    md = _decision_log(tmp_path, row)
    assert "Contacts at the moved atoms, symmetry mates included" in md
    assert all(" - ".join(p["atoms"]) in md for p in zc["worsened"]), md
    assert "Geometry of the zone corrections" in md
    assert "Corrected by zone refinement" in md
    assert "Density, reported and not deciding" in md
    assert "independently tested: unvalidated" in md


def test_a_zone_refinement_that_adds_no_contact_is_kept(tmp_path,
                                                        monkeypatch):
    """The same cycle with a move that corrects the target, pushes no
    restraint and adds no contact is kept, and every zone criterion was
    evaluated with its figures, not skipped."""
    _library_or_skip({"TYR"})
    model, maps, n = _synthetic(tmp_path)
    _planted_engine(monkeypatch, lambda st: _correct_the_target(st, n))
    row = _drive(tmp_path, monkeypatch, model, maps,
                 [_op("A", n, ("N", "CA", "CB"))], f"A/{n}")
    assert row["outcome"] == "ACCEPTED", (row["outcome"], row.get("why"))
    v = row["verdict"]
    assert v["verdicts"]["zone_contacts_at_moved_atoms"] == "PASS", v
    assert v["verdicts"]["zone_targets_closer_to_the_ideal"] == "PASS", v
    assert v["verdicts"]["zone_restraints_kept_inside_collateral_z"] == \
        "PASS", v
    # Version 13 changed only the rule for a refinement; version 14 adds
    # a bar on R-free against the run's input for every operation;
    # version 15 changes only what the budget counts.
    assert v["criteria_version"] == 15
    zc = row["zone_contacts"]
    assert zc["counted"] and zc["n_worsened"] <= zc["bar"], zc
    assert zc["n_moved_atoms"] >= 1
    assert row["density_reported"]["per_operation"][0]["n_atoms_sampled"] \
        >= 1, row["density_reported"]
    assert row["zone_corrections"][0]["where"] == f"A/{n}"
    assert row["operation"]["independently_tested_for_this_route"] == \
        "unvalidated"


def test_the_driver_reports_an_absent_engine_as_a_failure(tmp_path,
                                                          monkeypatch):
    _library_or_skip({"TYR"})
    model, maps, n = _synthetic(tmp_path)

    def absent():
        raise coot_rsr.MiniRsrUnavailable(
            "coot-mini-rsr is not on PATH (planted by this control)")

    monkeypatch.setattr(coot_rsr, "find_mini_rsr", absent)
    row = _drive(tmp_path, monkeypatch, model, maps,
                 [_op("A", n, ("N", "CA", "CB"))], f"A/{n}")
    assert row["outcome"] == "OPERATION_FAILED", row["outcome"]
    assert row["operation"]["raised"]["type"] == "ZoneRefinementFailed"
    (nr,) = row["operations_not_run"]
    assert "planted by this control" in nr["why"], nr


def test_a_mixed_call_carries_the_operation_that_did_not_run(tmp_path,
                                                             monkeypatch):
    """One zone runs and one cannot. The model is written with the first,
    the second's zone is left as it was, and the driver's row and the
    decision log name the one that did not run."""
    _library_or_skip({"TYR"})
    model, maps, n = _synthetic(tmp_path)

    def fake(pdb_in, pdb_out, mtz, chain, resno, **k):
        if chain == "B":
            return {"ran": False, "returncode": -11,
                    "why": "coot-mini-rsr wrote no output for chain B "
                           "(planted)"}
        s = gemmi.read_structure(str(pdb_in))
        r = next(r for r in s[0][chain] if r.seqid.num == n)
        r["CB"][0].pos = gemmi.Position(r["CB"][0].pos.x, r["CB"][0].pos.y
                                        + 0.05, r["CB"][0].pos.z)
        s.write_pdb(str(pdb_out))
        return {"ran": True, "returncode": 0, "argv": ["planted"]}

    monkeypatch.setattr(coot_rsr, "find_mini_rsr", lambda: "/planted/engine")
    monkeypatch.setattr(coot_rsr, "refine_one", fake)
    nb = next(r for r in gemmi.read_structure(str(model))[0]["B"]
              if r.name == "TYR").seqid.num
    row = _drive(tmp_path, monkeypatch, model, maps,
                 [_op("A", n, ("N", "CA", "CB")),
                  _op("B", nb, ("N", "CA", "CB"))], f"A/{n}")
    (nr,) = row["operations_not_run"]
    assert nr["where"] == f"B/{nb}" and "planted" in nr["why"], nr
    written = json.loads(pathlib.Path(row["operation"]["record"])
                         .read_text())["output"]
    before, after = _positions(model), _positions(written)
    assert all(before[k].dist(after[k]) < 1e-3 for k in before
               if k[0] == "B" and nb - 2 <= k[1] <= nb + 2), \
        "the zone that did not run was changed"
    assert any(before[k].dist(after[k]) > 1e-3 for k in before
               if k[0] == "A" and k[1] == n)
    md = _decision_log(tmp_path, row)
    assert "Operations that did not run" in md and f"B/{nb}" in md, md


# ------------------------------------------- the judge's contact criterion


def _zc(before, after, counted=True, why=None, deeper=0, gone=0):
    """A `cycle.zone_contacts` result: `before` pairs on the input, of
    which `gone` are absent from the result and `deeper` persist deeper
    by 0.2 A, and `after` pairs on the result, the rest of them new."""
    if not counted:
        return {"counted": False, "why_not": why or "planted"}
    member = lambda i, mate, d=0.5: {
        "atoms": [f"A/1 ALA C{i}", f"B/2 GLY N{i}"], "overlap_A": d,
        "overlap_A_unrounded": d,
        "partner_outside_the_asymmetric_unit": mate}
    b = [member(i, True) for i in range(before)]
    kept = list(range(gone, before))
    a = [member(i, True, 0.7 if i < gone + deeper else 0.5) for i in kept]
    new = [member(100 + i, True) for i in range(after - len(kept))]
    a += new
    worsened = ([{**x, "why": "deeper", "overlap_before_A": 0.5}
                 for x in a[:deeper]]
                + [{**x, "why": "new", "overlap_before_A": None}
                   for x in new])
    return {"counted": True, "before": {"n": before, "pairs": b},
            "after": {"n": len(a), "pairs": a},
            "difference": len(a) - before, "added": new, "gone": b[:gone],
            "worsened": worsened, "n_worsened": len(worsened), "bar": 2}


def _zg(closer=True, pushed=(), not_measured=()):
    """A `cycle.zone_geometry` result for one zone correction."""
    return {"measured": not not_measured, "n_zone_operations": 1,
            "targets": [{"where": "A/1 angle N-CA-CB", "z_before": -4.0,
                         "z_after": -1.0 if closer else -4.0,
                         "closer_to_the_ideal": closer}],
            "targets_not_measured": [], "pushed": list(pushed),
            "restraints_not_measured": list(not_measured),
            "collateral_z": 5.0,
            "why_not": "; ".join(not_measured) or None}


_SAME = {"clashscore": 3.0, "rotamer_outlier_percent": 1.0,
         "clashing_pairs": 10}


@pytest.mark.parametrize("added, verdict", [(2, "PASS"), (3, "FAIL")])
def test_the_zone_contact_bar_is_two_more(added, verdict):
    """At most `ZONE_CONTACT_BAR` worsened contacts keeps the cycle; one
    more rolls it back, naming the worsened pairs."""
    from depverdict.refine import cycle
    assert cycle.ZONE_CONTACT_BAR == 2
    v = cycle.judge(_SAME, dict(_SAME), standard_geometry=True,
                    require=cycle.PRIMARY_CRITERIA,
                    zone_contacts=_zc(4, 4 + added), zone_geometry=_zg())
    assert v["verdicts"]["zone_contacts_at_moved_atoms"] == verdict, v
    assert v["accepted"] is (verdict == "PASS")
    if verdict == "FAIL":
        assert v["failed_criteria"] == ["zone_contacts_at_moved_atoms"]
        assert any("B/2 GLY N102" in r and "a symmetry mate" in r
                   for r in v["reasons"]), v["reasons"]


def test_a_zone_contact_count_not_made_leaves_the_cycle_not_judged():
    from depverdict.refine import cycle
    v = cycle.judge(_SAME, dict(_SAME), standard_geometry=True,
                    require=cycle.PRIMARY_CRITERIA,
                    zone_contacts=_zc(0, 0, counted=False,
                                      why="planted: not counted"),
                    zone_geometry=_zg())
    assert v["not_judged"] is True and v["accepted"] is False, v
    assert "zone_contacts_at_moved_atoms" in v["required_but_not_compared"]
    assert any("planted: not counted" in r for r in v["reasons"])


def test_the_zone_contact_criterion_is_not_demoted_by_the_clashscore():
    """The local heavy-atom count is advisory where the clashscore passes;
    the zone contact count is not, because the clashscore cannot see a
    symmetry mate."""
    from depverdict.refine import cycle
    v = cycle.judge(_SAME, {**_SAME, "clashing_pairs": 14},
                    standard_geometry=True, require=cycle.PRIMARY_CRITERIA,
                    zone_contacts=_zc(1, 6), zone_geometry=_zg())
    assert v["verdicts"]["clashing_pairs"] == "ADVISORY", v["verdicts"]
    assert v["verdicts"]["zone_contacts_at_moved_atoms"] == "FAIL"
    assert v["accepted"] is False


def test_the_count_says_why_it_was_not_made(tmp_path, monkeypatch):
    """Files holding different atoms, no atom moved, and a search that
    raises each return `counted: False` with the reason, never a count."""
    from depverdict.refine import cycle
    model, _maps, n = _synthetic(tmp_path)
    st = gemmi.read_structure(str(model))
    same = tmp_path / "same.cif"
    st.make_mmcif_document().write_file(str(same))
    got = cycle.zone_contacts(str(model), str(same))
    assert got["counted"] is False and "no atom differs" in got["why_not"]
    r = next(r for r in st[0]["A"] if r.seqid.num == n)
    r.remove_atom("CB", "\0")
    fewer = tmp_path / "fewer.cif"
    st.make_mmcif_document().write_file(str(fewer))
    got = cycle.zone_contacts(str(model), str(fewer))
    assert got["counted"] is False and "same atoms" in got["why_not"]
    st = gemmi.read_structure(str(model))
    a = next(r for r in st[0]["A"] if r.seqid.num == n)["CB"][0]
    a.pos = gemmi.Position(a.pos.x + 0.1, a.pos.y, a.pos.z)
    moved = tmp_path / "moved.cif"
    st.make_mmcif_document().write_file(str(moved))

    def boom(*a, **k):
        raise RuntimeError("planted search failure")

    monkeypatch.setattr(fix, "linked_pairs", boom)
    got = cycle.zone_contacts(str(model), str(moved))
    assert got["counted"] is False and "planted search failure" in \
        got["why_not"], got


def test_the_driver_does_not_keep_a_zone_cycle_it_could_not_count(
        tmp_path, monkeypatch):
    """A contact count that was not made leaves the driver's cycle NOT
    JUDGED, and the model is not kept."""
    from depverdict.refine import cycle
    _library_or_skip({"TYR"})
    model, maps, n = _synthetic(tmp_path)

    def small(st):
        res = next(r for r in st[0]["A"] if r.seqid.num == n)
        cb = res["CB"][0]
        cb.pos = gemmi.Position(cb.pos.x, cb.pos.y + 0.05, cb.pos.z)

    _planted_engine(monkeypatch, small)
    monkeypatch.setattr(cycle, "zone_contacts", lambda *a, **k: {
        "counted": False, "why_not": "planted: the count was not made"})
    row = _drive(tmp_path, monkeypatch, model, maps,
                 [_op("A", n, ("N", "CA", "CB"))], f"A/{n}")
    assert row["outcome"] == "NOT_JUDGED", (row["outcome"], row.get("why"))
    assert "planted: the count was not made" in row["why"]
    md = _decision_log(tmp_path, row)
    assert "NOT COUNTED" in md


def test_a_direct_call_says_no_judge_ran(tmp_path, monkeypatch):
    """`fix_geometry` on the server prints each zone correction it applied
    under the operation's own conditions, with what it recorded, and
    says that no judge ran on the written file."""
    pytest.importorskip("mcp", reason="NOT RUN, not a pass: the MCP SDK is not installed")
    from depverdict import server
    _library_or_skip({"TYR"})
    model, maps, n = _synthetic(tmp_path)
    _planted_engine(monkeypatch, lambda st: _correct_the_target(st, n))
    ops = tmp_path / "ops.json"
    ops.write_text(json.dumps([_op("A", n, ("N", "CA", "CB"))]))
    fn = getattr(server.fix_geometry, "fn", server.fix_geometry)
    text = fn(str(model), str(tmp_path / "out"), operations_json=str(ops),
              structure_factors=str(maps))
    assert "CORRECTED BY ZONE REFINEMENT" in text, text
    assert "No judge ran on this file" in text, text
    assert "applied without a judge" in text, text
    assert "under the operation's own conditions" in text, text


# --------------------------------------- version 12: what the judge reads


def test_the_criteria_version_is_twelve_or_later():
    """The rule for a zone refinement is that of criteria version 12, which
    versions 13 and 14 keep (13 changes only the rule for a refinement,
    14 adds a bar on R-free against the run's input for every operation),
    and a run directory registered under another version is not
    continued."""
    from depverdict.refine import cycle
    assert cycle.CRITERIA_VERSION == 15
    assert cycle.ZONE_COLLATERAL_Z == fix.COLLATERAL_Z
    assert cycle.ZONE_CONTACT_DEEPEN_A == 0.1


@pytest.mark.parametrize("case", ["deeper", "offset"])
def test_contacts_that_deepen_or_are_paid_for_by_removals_fail(case):
    """Three persisting pairs that deepen by 0.2 A, or three new pairs
    with three others gone, leave the net count unchanged. Each is three
    pairs worsened, past the bar of two, and every one is named."""
    from depverdict.refine import cycle
    zc = (_zc(4, 4, deeper=3) if case == "deeper"
          else _zc(4, 4, gone=3))
    assert zc["difference"] == 0 and zc["n_worsened"] == 3, zc
    v = cycle.judge(_SAME, dict(_SAME), standard_geometry=True,
                    require=cycle.PRIMARY_CRITERIA, zone_contacts=zc)
    assert v["verdicts"]["zone_contacts_at_moved_atoms"] == "FAIL", v
    assert v["accepted"] is False
    text = next(r for r in v["reasons"] if "worsened" in r)
    for w in zc["worsened"]:
        assert " - ".join(w["atoms"]) in text, (w, text)
    assert text.count("(a symmetry mate)") == 3, text
    assert ("(deeper)" if case == "deeper" else "(new)") in text, text


def test_persisting_contacts_that_deepen_are_counted_on_real_files(tmp_path):
    """Three CB atoms placed 2.6 A from atoms of symmetry copies, then
    0.25 A closer: the persisting pairs deepen and fail the criterion,
    where the net count changes by at most one. 0.05 A closer deepens
    nothing past `ZONE_CONTACT_DEEPEN_A`."""
    from depverdict.refine import cycle
    model, _maps, n = _synthetic(tmp_path)

    def placed(dist):
        st = gemmi.read_structure(str(model))
        st.setup_entities()
        for k in (n + 1, n + 2, n + 3):
            a = next(r for r in st[0]["A"] if r.seqid.num == k)["CB"][0]
            _cra, pos = _mate_image(st, a)
            v = pos - a.pos
            f = (v.length() - dist) / v.length()
            a.pos = gemmi.Position(a.pos.x + v.x * f, a.pos.y + v.y * f,
                                   a.pos.z + v.z * f)
        out = tmp_path / f"placed_{dist}.cif"
        st.make_mmcif_document().write_file(str(out))
        return out

    far, near, nearer = placed(2.6), placed(2.55), placed(2.35)
    zc = cycle.zone_contacts(str(far), str(nearer))
    v = cycle.judge(_SAME, dict(_SAME), standard_geometry=True,
                    require=cycle.PRIMARY_CRITERIA, zone_contacts=zc)
    assert v["verdicts"]["zone_contacts_at_moved_atoms"] == "FAIL", (
        v["reasons"])
    assert zc["difference"] <= cycle.ZONE_CONTACT_BAR, zc["difference"]
    deeper = [w for w in zc["worsened"] if w["why"] == "deeper"]
    assert len(deeper) >= 3, zc["worsened"]
    assert sum(w["partner_outside_the_asymmetric_unit"] for w in deeper) \
        >= 3, deeper
    zc = cycle.zone_contacts(str(far), str(near))
    assert zc["counted"] and zc["worsened"] == [], zc["worsened"]


@pytest.mark.parametrize("after, worsened", [(0.6, False), (0.601, True)])
def test_a_deepening_of_exactly_the_bar_is_not_worsened(tmp_path, monkeypatch,
                                                        after, worsened):
    """0.5 to 0.6 A is a deepening of exactly `ZONE_CONTACT_DEEPEN_A` at
    the instrument's printed precision, which is not worsened; 0.601 is."""
    from depverdict.refine import cycle
    model, _maps, n = _synthetic(tmp_path)
    st = gemmi.read_structure(str(model))
    a = next(r for r in st[0]["A"] if r.seqid.num == n)["CB"][0]
    a.pos = gemmi.Position(a.pos.x + 0.01, a.pos.y, a.pos.z)
    moved = tmp_path / "moved.cif"
    st.make_mmcif_document().write_file(str(moved))
    ident = ((("A", n, "", "CB", ""), ("B", 7, "", "O", "")), True)

    def member(d):
        return {"atoms": ["A/13 TYR CB", "B/7 THR O"],
                "overlap_A": round(d, 3), "overlap_A_unrounded": d,
                "partner_outside_the_asymmetric_unit": True}

    monkeypatch.setattr(cycle, "_count_zone_contacts", lambda *a, **k: {
        "before": {ident: member(0.5)}, "after": {ident: member(after)}})
    zc = cycle.zone_contacts(str(model), str(moved))
    assert bool(zc["worsened"]) is worsened, zc


def test_a_zone_cycle_that_leaves_its_target_is_rolled_back(tmp_path,
                                                            monkeypatch):
    """The engine (planted) lengthens a neighbouring CA-CB bond by two
    sigmas and leaves N-CA-CB where it was. No restraint leaves the
    collateral bar, no contact changes, MolProbity's figures are held,
    and the target criterion alone rolls it back."""
    _library_or_skip({"TYR"})
    model, maps, n = _synthetic(tmp_path)
    _planted_engine(monkeypatch, lambda st: _nudge(st, n))
    row = _drive(tmp_path, monkeypatch, model, maps,
                 [_op("A", n, ("N", "CA", "CB"))], f"A/{n}")
    assert row["outcome"] == "ROLLED_BACK", (row["outcome"], row.get("why"))
    v = row["verdict"]
    assert v["failed_criteria"] == ["zone_targets_closer_to_the_ideal"], v
    assert any(f"A/{n} angle N-CA-CB" in r for r in v["reasons"]), \
        v["reasons"]
    assert v["verdicts"]["zone_restraints_kept_inside_collateral_z"] == "PASS"
    assert v["verdicts"]["zone_contacts_at_moved_atoms"] == "PASS"


def test_a_zone_cycle_that_pushes_a_satisfied_restraint_is_rolled_back(
        tmp_path, monkeypatch):
    """The engine (planted) corrects the target and stretches the CA-CB
    bond of the next residue, satisfied on the input, by 0.2 A. The
    restraint criterion alone rolls it back, naming the restraint."""
    _library_or_skip({"TYR", "GLN"})
    model, maps, n = _synthetic(tmp_path)
    st = gemmi.read_structure(str(model))
    nxt = next(r for r in st[0]["A"] if r.seqid.num == n + 1)
    z = fix._residue_restraints(
        library.restraints({nxt.name})[nxt.name].rt, nxt, "")
    assert abs(z[fix.restraint_key("bond", ["CA", "CB"])]) <= fix.TARGET_Z

    def plant(s):
        _correct_the_target(s, n)
        _stretch(s, n + 1, "CA", "CB", 0.2)

    _planted_engine(monkeypatch, plant)
    row = _drive(tmp_path, monkeypatch, model, maps,
                 [_op("A", n, ("N", "CA", "CB"))], f"A/{n}")
    assert row["outcome"] == "ROLLED_BACK", (row["outcome"], row.get("why"))
    v = row["verdict"]
    assert v["failed_criteria"] == [
        "zone_restraints_kept_inside_collateral_z"], v["failed_criteria"]
    assert any(f"A/{n + 1}" in r and "CA-CB" in r for r in v["reasons"]), \
        v["reasons"]
    assert v["verdicts"]["zone_targets_closer_to_the_ideal"] == "PASS"
    md = _decision_log(tmp_path, row)
    assert "Geometry of the zone corrections" in md, md
    assert f"A/{n + 1}" in md.split("Geometry of the zone corrections")[1], md


@pytest.mark.parametrize("case", ["target", "pushed", "link", "unmeasured",
                                  "raw"])
def test_the_judge_reads_the_zone_geometry_the_operation_recorded(case):
    """`cycle.zone_geometry` over a record: a target not closer, a pushed
    restraint and a pushed peptide-link restraint fail; a restraint that
    could not be compared leaves the cycle not judged; and the target is
    compared unrounded, so 2.944 to 2.936 is closer although both print
    2.94."""
    from depverdict.refine import cycle
    row = {"correction_route": cycle.ZONE_ROUTE, "op": "angle",
           "chain": "A", "seqid": 13, "atoms": ["N", "CA", "CB"],
           "z_before": -4.0, "z_after": -1.0, "z_before_unrounded": -4.0,
           "z_after_unrounded": -1.0,
           "collateral": {k: [] for k in cycle.ZONE_COLLATERAL_KEYS}}
    c = row["collateral"]
    if case == "target":
        row["z_after_unrounded"] = 4.0
    elif case == "pushed":
        c["restraints_of_the_zone_pushed_past_collateral_z"] = [
            "A/14 bond CD-OE1 Z +0.10 to +9.90"]
    elif case == "link":
        c["peptide_link_restraints_pushed_past_collateral_z"] = [
            "A/13-14 angle O-C-N Z +0.49 to +7.08"]
    elif case == "unmeasured":
        c["peptide_link_restraints_not_measured"] = [
            "A/13-14 bond C-N: no Z on the result"]
    elif case == "raw":
        row["z_before_unrounded"], row["z_after_unrounded"] = 2.944, 2.936
    g = cycle.zone_geometry({"operations_applied": [row]})
    v = cycle.judge(_SAME, dict(_SAME), standard_geometry=True,
                    require=cycle.PRIMARY_CRITERIA, zone_contacts=_zc(0, 0),
                    zone_geometry=g)
    t = v["verdicts"]["zone_targets_closer_to_the_ideal"]
    k = v["verdicts"]["zone_restraints_kept_inside_collateral_z"]
    if case == "target":
        assert (t, k, v["accepted"]) == ("FAIL", "PASS", False), v
    elif case in ("pushed", "link"):
        assert (t, k, v["accepted"]) == ("PASS", "FAIL", False), v
        assert any("Z +0" in r and "to +" in r for r in v["reasons"])
    elif case == "unmeasured":
        assert (t, k) == ("PASS", "UNDECIDED"), v
        assert v["not_judged"] is True and v["accepted"] is False
        assert "no Z on the result" in v["why_not_judged"]
    else:
        assert (t, k, v["accepted"]) == ("PASS", "PASS", True), v


def test_a_zone_judgement_without_its_geometry_is_not_judged():
    """Contacts given without the zone geometry, or the geometry without
    the contacts, leave the cycle NOT JUDGED rather than kept."""
    from depverdict.refine import cycle
    for kw in ({"zone_contacts": _zc(0, 0)}, {"zone_geometry": _zg()}):
        v = cycle.judge(_SAME, dict(_SAME), standard_geometry=True,
                        require=cycle.PRIMARY_CRITERIA, **kw)
        assert v["not_judged"] is True and v["accepted"] is False, (kw, v)


# --------------------------------------- the transports no judge follows


def _into_a_mate(n):
    def edit(st):
        st.setup_entities()
        res = next(r for r in st[0]["A"] if r.seqid.num == n + 2)
        cb = res["CB"][0]
        _cra, pos = _mate_image(st, cb)
        v = pos - cb.pos
        s = (v.length() - 1.0) / v.length()
        cb.pos = gemmi.Position(cb.pos.x + v.x * s, cb.pos.y + v.y * s,
                                cb.pos.z + v.z * s)
    return edit


@pytest.mark.parametrize("plant, reason", [
    ("nudge", "did not correct the target"),
    ("pushed", "would push restraints"),
    ("mate", "would create a clash")])
def test_a_call_no_judge_follows_declines_and_writes_nothing(
        tmp_path, monkeypatch, plant, reason):
    """`fix.apply` without `judged` refuses a zone that leaves its target,
    pushes a satisfied restraint, or puts an atom into a symmetry copy,
    and writes no model. The same zone with `judged=True` is applied."""
    _library_or_skip({"TYR", "GLN"})
    model, maps, n = _synthetic(tmp_path)
    target = ("N", "CA", "CB")
    if plant == "nudge":
        edit = lambda st: _nudge(st, n)
    elif plant == "pushed":
        def edit(st):
            _correct_the_target(st, n)
            _stretch(st, n + 1, "CA", "CB", 0.2)
    else:
        target = tuple(_a_satisfied_angle(model, n))
        edit = _into_a_mate(n)
    _planted_engine(monkeypatch, edit)
    exc = _raised(lambda: fix.apply(str(model), [_op("A", n, target)],
                                    str(tmp_path / "direct"), sf=str(maps)))
    assert type(exc).__name__ == "AllDeclined", repr(exc)
    (d,) = exc.record["operations_declined"]
    assert reason in d["declined"], d["declined"]
    if plant == "mate":
        assert "across a symmetry image" in d["declined"], d["declined"]
    assert not list((tmp_path / "direct").glob("*.cif"))
    rec = fix.apply(str(model), [_op("A", n, target)], str(tmp_path / "out"),
                    sf=str(maps), judged=True)
    assert rec["operations_applied"] and pathlib.Path(rec["output"]).is_file()


def test_a_declined_zone_is_restored_beside_an_applied_one(tmp_path,
                                                           monkeypatch):
    """In one call without a judge, chain A's zone leaves its target and
    is declined, chain B's corrects its target and is applied. The file
    written carries chain B's zone and chain A's exactly as read."""
    _library_or_skip({"TYR"})
    model, maps, n = _synthetic(tmp_path)
    nb = next(r for r in gemmi.read_structure(str(model))[0]["B"]
              if r.name == "TYR").seqid.num

    def fake(pdb_in, pdb_out, mtz, chain, resno, **k):
        s = gemmi.read_structure(str(pdb_in))
        if chain == "A":
            _nudge(s, n)
        else:
            _correct_the_target(s, nb, chain="B")
        s.write_pdb(str(pdb_out))
        return {"ran": True, "returncode": 0, "argv": ["planted"]}

    monkeypatch.setattr(coot_rsr, "find_mini_rsr", lambda: "/planted/engine")
    monkeypatch.setattr(coot_rsr, "refine_one", fake)
    rec = fix.apply(str(model), [_op("A", n, ("N", "CA", "CB")),
                                 _op("B", nb, ("N", "CA", "CB"))],
                    str(tmp_path / "out"), sf=str(maps))
    assert len(rec["operations_declined"]) == 1, rec["operations_declined"]
    (d,) = rec["operations_declined"]
    assert d["chain"] == "A" and "did not correct the target" in d["declined"]
    (a,) = rec["operations_applied"]
    assert a["chain"] == "B"
    before, after = _positions(model), _positions(rec["output"])
    assert all(before[k].dist(after[k]) < 1e-6 for k in before
               if k[0] == "A"), "the declined zone was written"
    assert any(before[k].dist(after[k]) > 1e-3 for k in before
               if k[0] == "B" and k[1] == nb)


def test_the_server_refuses_a_zone_into_a_symmetry_mate(tmp_path,
                                                        monkeypatch):
    """`fix_geometry` on the server, where no judge runs, writes no model
    for a zone refinement that puts an atom 1.0 A from a symmetry copy."""
    pytest.importorskip("mcp", reason="NOT RUN, not a pass: the MCP SDK is not installed")
    from depverdict import server
    _library_or_skip({"TYR"})
    model, maps, n = _synthetic(tmp_path)
    target = _a_satisfied_angle(model, n)
    _planted_engine(monkeypatch, _into_a_mate(n))
    ops = tmp_path / "ops.json"
    ops.write_text(json.dumps([_op("A", n, target)]))
    fn = getattr(server.fix_geometry, "fn", server.fix_geometry)
    out = tmp_path / "out"
    text = fn(str(model), str(out), operations_json=str(ops),
              structure_factors=str(maps))
    assert not list(out.glob("*.cif")), text
    assert "AllDeclined" in text, text
    (d,) = json.loads((out / "geometry_edits.json").read_text())[
        "operations_declined"]
    assert "would create a clash" in d["declined"], d["declined"]
    assert "across a symmetry image" in d["declined"]


def test_the_cli_refuses_a_zone_into_a_symmetry_mate(tmp_path, monkeypatch,
                                                     capsys):
    """`--fix-geometry` on the command line, where no judge runs, exits 2
    and writes no model for the same zone refinement."""
    from depverdict import cli
    _library_or_skip({"TYR"})
    model, maps, n = _synthetic(tmp_path)
    target = _a_satisfied_angle(model, n)
    _planted_engine(monkeypatch, _into_a_mate(n))
    ops = tmp_path / "ops.json"
    ops.write_text(json.dumps([_op("A", n, target)]))
    out = tmp_path / "out"
    rc = cli.main([str(model), "--fix-geometry", str(ops), "--out-dir",
                   str(out), "--sf", str(maps)])
    err = capsys.readouterr().err
    assert rc == 2, (rc, err)
    assert not list(out.glob("*.cif")), err
    assert "AllDeclined" in err, err
    (d,) = json.loads((out / "geometry_edits.json").read_text())[
        "operations_declined"]
    assert "would create a clash" in d["declined"], d["declined"]


def test_a_decision_may_not_name_judged(tmp_path, monkeypatch):
    """Whether the judge follows is the driver's to say."""
    from depverdict.orchestrate import driver as D
    _library_or_skip({"TYR"})
    model, maps, n = _synthetic(tmp_path)
    monkeypatch.setattr(D, "state_of", lambda m, **kw: _brief(m))
    decision = {"operation_id": "geometry.angle", "chosen_by": "a test",
                "because": "a decision naming judged", "where": f"A/{n}",
                "kwargs": {"operations": [_op("A", n, ("N", "CA", "CB"))],
                           "judged": False}}
    exc = _raised(lambda: D.iterate(str(model), decision,
                                    str(tmp_path / "cycle"), maps=str(maps),
                                    secondary=False, iteration=1))
    if exc is None:
        pytest.fail("the decision naming judged was not refused")
    assert type(exc).__name__ == "DecisionRefused", repr(exc)
    assert "judged" in str(exc)


def _translate_residue(st, n, by, chain="A"):
    """Translate residue `n + 2` rigidly by `by` Angstrom along the
    direction from the C of residue `n + 1` to its N: no restraint of the
    residue changes, and the peptide bonds on either side of it do."""
    ch = st[0][chain]
    prev = next(r for r in ch if r.seqid.num == n + 1)
    res = next(r for r in ch if r.seqid.num == n + 2)
    v = res["N"][0].pos - prev["C"][0].pos
    s = by / v.length()
    for a in res:
        a.pos = gemmi.Position(a.pos.x + v.x * s, a.pos.y + v.y * s,
                               a.pos.z + v.z * s)


@pytest.mark.parametrize("by", [0.15, 3.0])
def test_the_peptide_links_of_the_zone_are_recorded_and_decide(
        tmp_path, monkeypatch, by):
    """On the regularised chain, whose peptide bonds are measured, the
    engine (planted) corrects the target and moves the zone's last
    residue rigidly. By 0.15 A it pushes the peptide-link restraints on
    either side of that residue past `fix.COLLATERAL_Z` and no restraint
    of a residue: a call no judge follows declines it naming the link,
    and on a driver call the push is recorded where the judge reads it.
    By 3.0 A the peptide bonds no longer measure as bonds on the result,
    which is recorded as not measured, and the judge does not judge it."""
    from depverdict.refine import cycle
    _library_or_skip({"TYR"})
    _engine_or_skip()
    model, maps, n = _opened_tyrosine(tmp_path)

    def plant(st):
        _correct_the_target(st, n)
        _translate_residue(st, n, by)

    _planted_engine(monkeypatch, plant)
    op = _op("A", n, ("N", "CA", "CB"))
    rec = fix.apply(str(model), [op], str(tmp_path / "judged"),
                    sf=str(maps), judged=True)
    (row,) = rec["operations_applied"]
    c = row["collateral"]
    assert c["restraints_of_the_zone_pushed_past_collateral_z"] == [], c
    geometry = cycle.zone_geometry(rec)
    v = cycle.judge(_SAME, dict(_SAME), standard_geometry=True,
                    require=cycle.PRIMARY_CRITERIA, zone_contacts=_zc(0, 0),
                    zone_geometry=geometry)
    if by < 1.0:
        pushed = c["peptide_link_restraints_pushed_past_collateral_z"]
        assert any(p.startswith(f"A/{n + 1}-{n + 2} ") for p in pushed), c
        assert set(pushed) <= set(geometry["pushed"]), geometry
        assert v["verdicts"]["zone_restraints_kept_inside_collateral_z"] \
            == "FAIL", v["verdicts"]
        exc = _raised(lambda: fix.apply(str(model), [op],
                                        str(tmp_path / "direct"),
                                        sf=str(maps)))
        assert type(exc).__name__ == "AllDeclined", repr(exc)
        (d,) = exc.record["operations_declined"]
        assert "would push restraints" in d["declined"], d["declined"]
        assert f"A/{n + 1}-{n + 2} " in d["declined"], d["declined"]
    else:
        missing = c["peptide_link_restraints_not_measured"]
        assert any("measured on the input and not on the result" in m
                   for m in missing), c
        assert geometry["measured"] is False, geometry
        assert v["verdicts"]["zone_restraints_kept_inside_collateral_z"] \
            == "UNDECIDED", v["verdicts"]
        assert v["not_judged"] is True and v["accepted"] is False
