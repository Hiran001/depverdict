#!/usr/bin/env python3
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""Do the local rotamer outliers reach an operation, with no report?

The join this file holds, link by link, on a model it builds itself:

    the local evaluator's per-residue outliers
      -> the state record, under `local_validation.rotamer`
      -> a branch that recommends the library-rotamer writer
      -> the driver building the writer's `operations` from those rows
      -> the writer, which keeps a substitution only on the density
      -> the phase that owns side-chain work on the protein

The model is built here, from standard bond lengths and angles, so no
measured coordinate is read. It is two isolated leucines in a P1 cell.
The MAP is the calculated density of the TRUE conformations, so the
answer is an input:

  * residue 10 is TRULY in the commonest leucine rotamer and is MODELLED
    eclipsed, well away from it. There is something to correct and the
    density says where.
  * residue 20 is TRULY eclipsed and is modelled as it truly is. The
    evaluator flags it, the density supports it, and moving it would
    take well-placed atoms out of their density to improve a percentile.

So one must be proposed and the other must be DECLINED, and an
implementation that proposes both, or neither, fails.

On an unreachable evaluator: the arms that need `molprobity.rotalyze`
say could not run and are skipped, never passed. The arms that need
only the rotamer tables and the monomer library run without it.

Run: ./.venv/bin/python -m pytest tests/test_local_rotamer_join.py -q
"""
from __future__ import annotations

import json
import math
import pathlib
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import gemmi                                               # noqa: E402

from depverdict.orchestrate import driver as DRV             # noqa: E402
from depverdict.orchestrate import phases as PH              # noqa: E402
from depverdict.orchestrate import policy as P               # noqa: E402
from depverdict.orchestrate import state as S                # noqa: E402

BRANCH = "S14_rotamer_outliers_measured_here_go_to_the_density"

#: The true and the modelled torsions, in degrees. (295, 175) is the
#: commonest leucine rotamer; (120, 0) and (0, 120) are eclipsed about
#: both bonds, which no rotamer library lists.
TRUE_10, MODELLED_10 = (295.0, 175.0), (120.0, 0.0)
TRUE_20 = (0.0, 120.0)

#: How close the proposed torsions must be to the true ones. The
#: library's modes sit tens of degrees apart, so this cannot be met by
#: landing in a neighbouring well.
RECOVERED_DEG = 25.0


# ------------------------------------------------------------ the fixture

def _vec(p):
    return (p.x, p.y, p.z)


def _place(a, b, c, bond, angle_deg, torsion_deg):
    """The point d with |cd| = bond, angle bcd and dihedral abcd as given."""
    ax, bx, cx = _vec(a), _vec(b), _vec(c)

    def sub(u, v):
        return tuple(ui - vi for ui, vi in zip(u, v))

    def cross(u, v):
        return (u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2],
                u[0] * v[1] - u[1] * v[0])

    def unit(u):
        n = math.sqrt(sum(x * x for x in u))
        return tuple(x / n for x in u)

    bc = unit(sub(cx, bx))
    n = unit(cross(sub(bx, ax), bc))
    m = cross(n, bc)
    th, ph = math.radians(angle_deg), math.radians(torsion_deg)
    d2 = (-bond * math.cos(th), bond * math.sin(th) * math.cos(ph),
          bond * math.sin(th) * math.sin(ph))
    return gemmi.Position(*(cx[i] + d2[0] * bc[i] + d2[1] * m[i]
                            + d2[2] * n[i] for i in range(3)))


def _leucine(seqid, origin, chis):
    """One leucine with standard geometry and the torsions asked for."""
    ox, oy, oz = origin
    n = gemmi.Position(ox, oy, oz)
    ca = gemmi.Position(ox + 1.458, oy, oz)
    c = gemmi.Position(ox + 1.458 + 1.525 * math.cos(math.radians(69.0)),
                       oy + 1.525 * math.sin(math.radians(69.0)), oz)
    o = _place(n, ca, c, 1.231, 120.5, -40.0)
    # The hand is measured, not assumed. both signs are built and the
    # one whose N-CA-C-CB dihedral is negative is kept, which is the
    # sign every refined protein carries.
    cb = None
    for sign in (+1.0, -1.0):
        cand = _place(c, n, ca, 1.530, 110.5, sign * 122.5)
        if math.degrees(gemmi.calculate_dihedral(n, ca, c, cand)) < 0:
            cb = cand
    assert cb is not None, "neither hand gave an L-amino acid"
    cg = _place(n, ca, cb, 1.530, 116.3, chis[0])
    cd1 = _place(ca, cb, cg, 1.521, 110.5, chis[1])
    cd2 = _place(ca, cb, cg, 1.521, 110.5, chis[1] + 123.0)
    res = gemmi.Residue()
    res.name = "LEU"
    res.seqid = gemmi.SeqId(seqid, " ")
    for name, pos, el in (("N", n, "N"), ("CA", ca, "C"), ("C", c, "C"),
                          ("O", o, "O"), ("CB", cb, "C"), ("CG", cg, "C"),
                          ("CD1", cd1, "C"), ("CD2", cd2, "C")):
        a = gemmi.Atom()
        a.name, a.element, a.pos = name, gemmi.Element(el), pos
        a.b_iso, a.occ = 20.0, 1.0
        res.add_atom(a)
    return res


def _structure(chis_10, chis_20):
    st = gemmi.Structure()
    st.name = "BUILT"
    st.spacegroup_hm = "P 1"
    st.cell = gemmi.UnitCell(32.0, 32.0, 32.0, 90, 90, 90)
    st.resolution = 2.0
    model = gemmi.Model("1")
    ch = gemmi.Chain("A")
    ch.add_residue(_leucine(10, (6.0, 6.0, 6.0), chis_10))
    ch.add_residue(_leucine(20, (20.0, 20.0, 20.0), chis_20))
    model.add_chain(ch)
    st.add_model(model)
    st.setup_entities()
    return st


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    """The modelled file, and a map of the TRUE conformations."""
    import numpy as np
    d = tmp_path_factory.mktemp("local_rotamer_join")
    true = _structure(TRUE_10, TRUE_20)
    modelled = _structure(MODELLED_10, TRUE_20)

    from depverdict.geometry import rotamer_lib
    for st, want10 in ((true, TRUE_10), (modelled, MODELLED_10)):
        got = rotamer_lib.chis(st[0][0][0])[:2]
        for g, w in zip(got, want10):
            dd = abs(g - w) % 360.0
            assert min(dd, 360.0 - dd) < 0.5, (
                f"the fixture built chis {got} where {want10} was asked "
                f"for, so every arm below would measure the fixture")

    model_path = d / "built.cif"
    modelled.make_mmcif_document().write_file(str(model_path))

    true.setup_cell_images()
    calc = gemmi.StructureFactorCalculatorX(true.cell)
    mtz = gemmi.Mtz(with_base=True)
    mtz.spacegroup = gemmi.find_spacegroup_by_name("P 1")
    mtz.set_cell_for_all(true.cell)
    mtz.add_dataset("maps")
    mtz.add_column("FWT", "F")
    mtz.add_column("PHWT", "P")
    rows = []
    for hkl in gemmi.make_miller_array(true.cell, mtz.spacegroup, 2.0, 50.0):
        h, k, l = int(hkl[0]), int(hkl[1]), int(hkl[2])
        sf = calc.calculate_sf_from_model(true[0], (h, k, l))
        rows.append([h, k, l, abs(sf),
                     math.degrees(math.atan2(sf.imag, sf.real))])
    mtz.set_data(np.array(rows, dtype="float32"))
    maps_path = d / "built_maps.mtz"
    mtz.write_to_file(str(maps_path))
    return {"dir": d, "model": str(model_path), "maps": str(maps_path)}


def _outlier_row(seqid, score=0.0, chis=(120.0, 0.0)):
    return {"where": f"A/{seqid}", "chain": "A", "seqid": seqid,
            "icode": "", "altloc": "", "resname": "LEU",
            "score_pct": score, "chis": list(chis)}


def _state(built, rows, *, with_map=True, node=None):
    """A state record carrying what the join reads, in the producer's shape."""
    out = {
        "model": {"path": built["model"], "n_atoms": 16,
                  "chains": ["A"],
                  "sha256_12": DRV.digest(built["model"])[:12]},
        "local_validation": {"rotamer": node if node is not None else
                             S.measured(len(rows), "this test",
                                        n_scored=2,
                                        residues=[r["where"] for r in rows],
                                        outliers=rows)},
    }
    if with_map:
        out["maps_used"] = S.measured(built["maps"], "this test")
    return out


def _s14(decision):
    return [r for r in decision["recommended"] + decision["not_recommended"]
            if r["branch"] == BRANCH]


# -------------------------------------------------------- the state node

def test_the_state_carries_the_local_outliers_by_residue(built):
    """The producer, on the built model, run for real."""
    node = S.local_validation(built["model"])["rotamer"]
    if node["status"] != S.MEASURED:
        pytest.skip("COULD NOT RUN, which is not a pass: the local "
                    "rotamer evaluator is not reachable here: "
                    + str(node.get("reason"))[:200])
    where = {o["where"] for o in node["outliers"]}
    assert {"A/10", "A/20"} <= where, (
        f"both leucines are eclipsed in the modelled file and the "
        f"producer names {sorted(where)}")
    assert node["value"] == len(node["outliers"]) == 2
    assert node["n_scored"] == 2
    row = next(o for o in node["outliers"] if o["where"] == "A/10")
    for key in ("chain", "seqid", "icode", "altloc", "resname",
                "score_pct", "chis"):
        assert key in row, f"an outlier row carries no {key!r}"
    assert row["resname"] == "LEU" and row["seqid"] == 10


def test_an_unreadable_model_is_not_measured_and_not_zero(tmp_path):
    """ON NOTHING: not measured, with the reason, and never an empty set."""
    bad = tmp_path / "not_a_model.cif"
    bad.write_text("data_x\n_cell.length_a 10\n")
    node = S.local_validation(str(bad))["rotamer"]
    assert node["status"] == S.NOT_MEASURED and node["value"] is None
    assert node.get("reason")


# ------------------------------------------------------------ the branch

def test_the_branch_recommends_the_writer_with_no_report(built):
    st = _state(built, [_outlier_row(10), _outlier_row(20)])
    d = P.decide(st)
    recs = _s14(d)
    assert len(recs) == 1 and recs[0]["action"] == P.RECOMMEND, recs
    r = recs[0]
    assert r["catalogue_id"] == "geometry.rotamer"
    assert r["route"] == "rotamer_by_density"
    assert r["n_outliers"] == 2
    v = P.verify_justifications(d, st)
    mine = [p for p in v["problems"] if p["branch"] == BRANCH]
    assert not mine, mine
    nxt = P.decide_next(st, [])
    assert nxt is not None and nxt["operation_id"] == "geometry.rotamer"
    assert nxt["branch"] == BRANCH and nxt["route"] == "rotamer_by_density"


def test_the_branch_on_nothing_says_which_nothing(built):
    """Absent is silent, unmeasured is no verdict, empty is no operation."""
    absent = {"model": {"path": built["model"], "chains": ["A"]}}
    assert _s14(P.decide(absent)) == []

    unmeasured = _state(built, [], node=S.not_measured("no evaluator"))
    r = _s14(P.decide(unmeasured))
    assert len(r) == 1 and r[0]["action"] == P.NO_VERDICT, r

    empty = _state(built, [], node=S.measured(0, "this test", n_scored=2,
                                              residues=[], outliers=[]))
    r = _s14(P.decide(empty))
    assert len(r) == 1 and r[0]["action"] == P.NO_OPERATION, r

    no_map = _state(built, [_outlier_row(10)], with_map=False)
    r = _s14(P.decide(no_map))
    assert len(r) == 1 and r[0]["action"] == P.NO_VERDICT, r
    assert P.decide_next(no_map, []) is None


def test_a_pass_is_repeated_only_when_the_outlier_set_changed(built):
    """Saturation is keyed on the SET, not on an incidental field."""
    both = _state(built, [_outlier_row(10), _outlier_row(20)])
    first = P.decide_next(both, [])
    done = [{"decision": {"operation_id": first["operation_id"],
                          "proposal_key": first["proposal_key"]}}]
    assert P.decide_next(both, done) is None, (
        "the same outlier set was offered to the same operation twice")
    one = _state(built, [_outlier_row(20)])
    again = P.decide_next(one, done)
    assert again is not None and again["operation_id"] == "geometry.rotamer"
    assert again["proposal_key"] != first["proposal_key"]


# ------------------------------------------------------------- the phase

def test_the_protein_discretionary_phase_owns_the_route(built):
    st = _state(built, [_outlier_row(10)])
    nxt = P.decide_next(st, [])
    yes = PH.gate(nxt, model=built["model"],
                  phase_name="protein_discretionary")
    no = PH.gate(nxt, model=built["model"], phase_name="non_negotiable")
    assert yes["admitted"] is True, yes
    assert no["admitted"] is False, no
    assert "protein_discretionary" in no.get("owned_instead_by", [])


# ------------------------------------------------------------ the driver

def _circ(a, b):
    d = abs(a - b) % 360.0
    return min(d, 360.0 - d)


def _library_or_skip():
    """The writer needs the CCP4 monomer library; without it these
    controls do not run, which is not a pass."""
    from depverdict.geometry import library
    try:
        library.restraints({"LEU"})
    except library.LibraryUnavailable as exc:
        pytest.skip(f"NOT RUN, not a pass: no CCP4 monomer library here "
                    f"({str(exc)[:80]})")


def test_the_driver_proposes_the_misplaced_one_and_declines_the_other(built):
    _library_or_skip()
    st = _state(built, [_outlier_row(10), _outlier_row(20, chis=TRUE_20)])
    ops, why, acct = DRV._rotamer_operations_from_state(
        st, model=built["model"], maps=built["maps"])
    assert acct["n_examined"] == 2 and acct["counts_close"] is True
    assert acct["n_proposed"] + acct["n_declined"] == 2
    by = {r["where"]: r for r in acct["rows"]}
    assert by["A/10"]["outcome"] == "proposed", by["A/10"]
    assert by["A/20"]["outcome"] == "declined", (
        "the flagged side chain the density supports was offered a "
        "different rotamer: " + json.dumps(by["A/20"], default=str)[:400])
    assert by["A/20"]["why"], "a decline carries the figure that refused it"
    assert len(ops) == 1 and ops[0]["op"] == "rotamer"
    assert (ops[0]["chain"], ops[0]["seqid"]) == ("A", 10)
    for got, want in zip(ops[0]["chis"], TRUE_10):
        assert _circ(got, want) <= RECOVERED_DEG, (
            f"proposed {ops[0]['chis']} against the true {TRUE_10}")


def test_the_built_arguments_reach_the_writer_and_it_applies(built, tmp_path):
    _library_or_skip()
    from depverdict.geometry import rotamer_lib
    st = _state(built, [_outlier_row(10), _outlier_row(20, chis=TRUE_20)])
    nxt = P.decide_next(st, [])
    resolved = DRV.resolve(nxt["operation_id"])
    b = DRV._build_kwargs(resolved, nxt, model=built["model"],
                          out_dir=str(tmp_path / "operation"),
                          maps=built["maps"], reflections=None, state=st)
    assert "operations" in b["supplied_by_driver"]
    assert "operations" not in b["supplied_by_caller"]
    assert b["declined_at_proposal"] is None
    assert b["operations_built"]["n_proposed"] == 1
    assert b["kwargs"]["sf"] == built["maps"]
    rec = resolved["callable"](**b["kwargs"])
    assert len(rec["operations_applied"]) == 1, rec.get("operations_declined")
    assert rec["density_assessed"] is True
    out = gemmi.read_structure(rec["output"])
    got = rotamer_lib.chis(out[0][0][0])[:2]
    for g, w in zip(got, TRUE_10):
        assert _circ(g, w) <= RECOVERED_DEG, (got, TRUE_10)
    unchanged = rotamer_lib.chis(out[0][0][1])[:2]
    for g, w in zip(unchanged, TRUE_20):
        assert _circ(g, w) < 0.5, "the declined residue was moved"


def test_every_outlier_declined_is_a_declination_and_not_a_refusal(
        built, tmp_path):
    """One cycle, driven: the row says DECLINED and carries each reason."""
    _library_or_skip()
    st = _state(built, [_outlier_row(20, chis=TRUE_20)])
    nxt = P.decide_next(st, [])
    row = DRV.iterate(built["model"], nxt, str(tmp_path / "iteration_1"),
                      maps=built["maps"], state_before=st, secondary=False)
    assert row["outcome"] == DRV.DECLINED_ON_EVIDENCE, (
        row["outcome"], row.get("why"))
    assert row["operation"]["raised"]["type"] == "AllDeclined"
    assert row["model_out"] is None
    rec = json.loads(pathlib.Path(row["operation"]["record"]).read_text())
    assert rec["state"] == "all_proposals_declined_before_the_writer"
    assert len(rec["operations_declined"]) == 1
    assert rec["operations_declined"][0]["where"] == "A/20"
    assert rec["operations_declined"][0]["declined"]
    built_ = row["operation"]["operations_built_by_driver"]
    assert built_["n_examined"] == 1 and built_["n_proposed"] == 0
    assert "examined 1 local outlier(s)" in row["why"], row["why"]


def test_end_to_end_on_the_built_model_clears_one_and_keeps_one(
        built, tmp_path):
    """Evaluator to state to branch to driver to writer to evaluator."""
    from depverdict.geometry import rotamer as ROT
    lv = S.local_validation(built["model"])
    if lv["rotamer"]["status"] != S.MEASURED:
        pytest.skip("COULD NOT RUN, which is not a pass: the local "
                    "rotamer evaluator is not reachable here")
    st = _state(built, [], node=lv["rotamer"])
    nxt = P.decide_next(st, [])
    assert nxt is not None and nxt["operation_id"] == "geometry.rotamer"
    resolved = DRV.resolve(nxt["operation_id"])
    b = DRV._build_kwargs(resolved, nxt, model=built["model"],
                          out_dir=str(tmp_path / "operation"),
                          maps=built["maps"], reflections=None, state=st)
    rec = resolved["callable"](**b["kwargs"])
    after = ROT.evaluate(rec["output"])["rows"]
    flagged = {(k[0], k[1]) for k, v in after.items() if v["outlier"]}
    assert ("A", 10) not in flagged, (
        "the side chain the density placed elsewhere is still an outlier")
    assert ("A", 20) in flagged, (
        "the side chain the density supports as modelled was changed")
