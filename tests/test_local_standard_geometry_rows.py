#!/usr/bin/env python3
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""With no validation report, standard geometry still reaches the loop as rows.

The join this file holds, link by link:

    the archive's standard-geometry instrument run here (its parsed rows)
      -> `local_validation.bond` and `local_validation.angle`, in the
         shape a report's rows have
    the restraint library's planes, merged as the archive measures them
      -> `local_validation.plane`, flagged past LOCAL_PLANE_RMS_BAR_A
    -> `policy.local_geometry_stand_ins`: a report row wins where one is
       present, and local rows stand in for a class no report supplied
       or at a residue whose report rows were set aside
    -> the branches that read report rows today (R22 for a bond, R15 and
       S09 for an angle, R23 for a plane), citing the local list
    -> the driver building the operation's arguments from the same rows

The models are built here from hand-placed or library coordinates, and
the instrument's output is written in the format the program prints, so
no measured structure is read.

The arms that need the CCP4 monomer library skip with a reason starting
"NOT RUN, not a pass:" where it is absent. The arms over the parsed
instrument rows, the stand-in rule, the bar's provenance and the driver's
bond rows need nothing external.

Run: ./.venv/bin/python -m pytest tests/test_local_standard_geometry_rows.py -q
"""
from __future__ import annotations

import importlib.util
import json
import pathlib
import sys

import gemmi
import numpy as np
import pytest

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from depverdict.diagnose import archive_geometry as AG     # noqa: E402
from depverdict.geometry import fix, library               # noqa: E402
from depverdict.orchestrate import driver as DRV           # noqa: E402
from depverdict.orchestrate import policy as P             # noqa: E402
from depverdict.orchestrate import state as S              # noqa: E402

GUANIDINIUM = ("CZ", "NE", "NH1", "NH2")
MERGED_ARG_GROUP = ["CD", "CZ", "NE", "NH1", "NH2"]


# ------------------------------------------------------------ fixtures

def _library_or_skip():
    try:
        return library.restraints({"ARG"})
    except library.LibraryUnavailable as exc:
        pytest.skip(f"NOT RUN, not a pass: no CCP4 monomer library here "
                    f"({exc})")


def _atom(name, el, xyz):
    a = gemmi.Atom()
    a.name, a.element = name, gemmi.Element(el)
    a.pos = gemmi.Position(*xyz)
    a.occ, a.b_iso = 1.0, 20.0
    return a


#: A threonine at hand-placed positions, with OG1 put at `CBO_DEG` from
#: CA about CB, far from any library value. Only its angles are read, and
#: they are measured from these coordinates, not assumed.
THR_XYZ = {"N": ("N", (0.000, 0.000, 0.000)),
           "CA": ("C", (1.458, 0.000, 0.000)),
           "C": ("C", (2.009, 1.420, 0.000)),
           "O": ("O", (1.251, 2.390, 0.000)),
           "CB": ("C", (1.985, -0.780, -1.205)),
           "CG2": ("C", (3.515, -0.760, -1.200))}
CBO_DEG = 92.0
#: The archive's target for THR CA-CB-OG1, as the archive-geometry
#: module's own documentation states it.
ARCHIVE_CBO = (109.60, 1.5)


def _arg_residue(shift, seqid="5"):
    """One arginine from the library's own coordinates, NH1 moved off the
    guanidinium plane by `shift` Angstrom."""
    comp = _library_or_skip()["ARG"]
    res = gemmi.Residue()
    res.name, res.seqid = "ARG", gemmi.SeqId(seqid)
    res.entity_type = gemmi.EntityType.Polymer
    for x in comp.atoms:
        if x.is_hydrogen() or x.id == "OXT":
            continue
        res.add_atom(_atom(x.id, x.el.name, (x.xyz.x, x.xyz.y, x.xyz.z)))
    pts = np.array([[res.find_atom(n, "*").pos.x,
                     res.find_atom(n, "*").pos.y,
                     res.find_atom(n, "*").pos.z] for n in GUANIDINIUM])
    normal = np.linalg.svd(pts - pts.mean(axis=0))[2][-1] * shift
    a = res.find_atom("NH1", "*")
    a.pos = gemmi.Position(a.pos.x + normal[0] + 40.0, a.pos.y + normal[1],
                           a.pos.z + normal[2])
    for b in res:
        if b.name != "NH1":
            b.pos = gemmi.Position(b.pos.x + 40.0, b.pos.y, b.pos.z)
    return res


def _thr_residue():
    res = gemmi.Residue()
    res.name, res.seqid = "THR", gemmi.SeqId("305")
    res.entity_type = gemmi.EntityType.Polymer
    for name, (el, xyz) in THR_XYZ.items():
        res.add_atom(_atom(name, el, xyz))
    cb = np.array(THR_XYZ["CB"][1])
    u = np.array(THR_XYZ["CA"][1]) - cb
    u /= np.linalg.norm(u)
    w = np.array([0.0, -1.0, 0.0])
    v = w - (w @ u) * u
    v /= np.linalg.norm(v)
    th = np.radians(CBO_DEG)
    og1 = cb + 1.43 * (np.cos(th) * u + np.sin(th) * v)
    res.add_atom(_atom("OG1", "O", tuple(float(x) for x in og1)))
    return res


def _write(tmp_path, residues, name="model.cif"):
    st = gemmi.Structure()
    st.spacegroup_hm = "P 1"
    st.cell = gemmi.UnitCell(150, 150, 150, 90, 90, 90)
    model = gemmi.Model("1")
    chain = gemmi.Chain("A")
    for r in residues:
        chain.add_residue(r)
    model.add_chain(chain)
    st.add_model(model)
    st.setup_entities()
    out = tmp_path / name
    st.make_mmcif_document().write_file(str(out))
    return out


def _angle(res, a, b, c):
    return float(np.degrees(gemmi.calculate_angle(
        res.find_atom(a, "*").pos, res.find_atom(b, "*").pos,
        res.find_atom(c, "*").pos)))


def _instrument_text(thr):
    """Output in the format molprobity.molprobity prints, for a model with
    a threonine at A/305: two bonds (one across a peptide bond between
    A/12 and A/13) and two angles whose model values are the threonine's
    own, measured from its coordinates."""
    cbo = _angle(thr, "CA", "CB", "OG1")
    tau = _angle(thr, "N", "CA", "C")

    def line(ideal, model, sigma):
        delta = ideal - model
        return (f"{ideal:8.2f} {model:8.2f} {delta:8.2f}  {sigma:.2e}  "
                f"5.65e+01   {abs(delta) / sigma:.1f}*sigma")
    return f"""
                        ----------Bond lengths----------

  atoms                 ideal   model   delta   sigma   slack  residual   deviation
   B 176  THR  CB
   B 176  THR  OG1         1.43     1.53    -0.10  1.63e-02  4.13e+01   6.1*sigma
   A  12  GLY  C
   A  13  ALA  N           1.33     1.45    -0.12  1.40e-02  7.35e+01   8.6*sigma

  Min. delta:    0.000 (Z=  0.000)

                        ----------Bond angles----------

  atoms                   ideal    model    delta   sigma  residual   deviation
   A 305  THR  CA
   A 305  THR  CB
   A 305  THR  OG1    {line(ARCHIVE_CBO[0], round(cbo, 2), ARCHIVE_CBO[1])}
   A 305  THR  N
   A 305  THR  CA
   A 305  THR  C      {line(round(tau, 2) + 9.10, round(tau, 2), 1.3)}

  Min. delta:    0.000 (Z=  0.000)
"""


@pytest.fixture()
def built(tmp_path):
    thr = _thr_residue()
    path = _write(tmp_path, [thr])
    rows, unparsed = AG._parse(_instrument_text(thr))
    assert unparsed == 0 and len(rows) == 4, (unparsed, rows)
    above = [r for r in rows if r["sigmas"] >= AG.ARCHIVE_BAR]
    sg = {"state": S.MEASURED, "bar": AG.ARCHIVE_BAR,
          "n_above_bar": len(above)}
    return {"model": str(path), "rows": rows, "above": above, "sg": sg}


def _by_where(node):
    return {o["where"]: o for o in node["outliers"]}


# ------------------------------------------------ the instrument's rows

def test_each_parsed_row_carries_its_sigma_and_its_atoms_residues(built):
    rows = {tuple(r["atoms"]) + (r["resnum"],): r for r in built["rows"]}
    thr_bond = rows[("CB", "OG1", 176)]
    assert thr_bond["sigma"] == pytest.approx(0.0163)
    assert thr_bond["atom_residues"] == [["B", 176, "THR"],
                                         ["B", 176, "THR"]]
    assert thr_bond["spans_residues"] is False
    peptide = rows[("C", "N", 13)]
    assert peptide["atom_residues"] == [["A", 12, "GLY"], ["A", 13, "ALA"]]
    assert peptide["spans_residues"] is True, (
        "a restraint across two residues is filed under the last atom's "
        "residue and must say so")


# ------------------------------------------ bond and angle rows, locally

def test_local_bond_and_angle_rows_have_the_report_row_shape(built):
    got = S.local_standard_geometry(built["model"], built["above"],
                                    built["sg"])
    assert got["bond"]["status"] == S.MEASURED and got["bond"]["value"] == 2
    assert got["angle"]["status"] == S.MEASURED and got["angle"]["value"] == 2
    # The shape a report's row has, from the function that writes one.
    # Keys whose presence depends on the outcome of a lookup, rather than
    # on the row's shape, are not compared.
    outcome_keys = {"z_now_against_report", "observed_now", "bar",
                    "bar_from", "scored_against", "not_decided_because",
                    "library_ideal", "library_sigma"}
    for cls, atoms in (("angle", ["CA", "CB", "OG1"]), ("bond", ["CA", "CB"])):
        report_like = S._flag_row(
            "A/305", {"atoms": atoms, "observed": 98.0, "z": -7.0,
                      "report_mean": 109.6, "report_stdev": 1.5,
                      "source": "standard_geometry", "resname": "THR",
                      "chain": "A", "resnum": 305, "icode": ""},
            cls, model=built["model"])
        for o in got[cls]["outliers"]:
            missing = set(report_like) - set(o) - outcome_keys
            assert not missing, (cls, o["where"], sorted(missing))
            assert o["source"] == "standard_geometry"
            assert "NOT read from a validation report" in o["reference"]

    bonds = _by_where(got["bond"])
    thr = bonds["B/176"]
    # model 1.53 past ideal 1.43: the Z is positive, the sigma the printed one.
    assert thr["z"] == 6.1 and thr["report_stdev"] == pytest.approx(0.0163)
    assert thr["observed"] == 1.53 and thr["report_mean"] == 1.43
    assert thr["conformation_dependent"] is False
    assert thr["library_correction_applicable"] is True
    assert thr["spans_two_residues"] is False
    pep = bonds["A/13"]
    assert pep["spans_two_residues"] is True
    assert pep["library_correction_applicable"] is False, (
        "a bond across two residues is not a per-monomer correction")

    angles = {tuple(o["atoms"]): o for o in got["angle"]["outliers"]}
    cbo = angles[("CA", "CB", "OG1")]
    assert cbo["z"] < 0, "model below ideal is a negative Z"
    # Measured on the model in hand by the report rows' own check.
    assert cbo["still_past_the_report_s_bar"] is True, cbo
    assert angles[("N", "CA", "C")]["conformation_dependent"] is True
    assert cbo["conformation_dependent"] is False


def test_no_standard_geometry_is_not_a_model_with_no_outliers(built):
    sg = {"state": S.NOT_MEASURED, "why": "Phenix could not be entered"}
    got = S.local_standard_geometry(built["model"], [], sg)
    for cls in ("bond", "angle"):
        assert got[cls]["status"] == S.NOT_MEASURED
        assert got[cls]["value"] is None
        assert "Phenix could not be entered" in got[cls]["reason"]


def test_rows_that_do_not_match_the_measurement_count_are_refused(built):
    got = S.local_standard_geometry(built["model"], built["above"][:2],
                                    built["sg"])
    assert got["bond"]["status"] == S.NOT_MEASURED
    assert "incomplete" in got["bond"]["reason"]


def test_measured_with_nothing_past_the_bar_is_a_measured_zero(built):
    got = S.local_standard_geometry(
        built["model"], [], {"state": S.MEASURED, "bar": 5.0,
                             "n_above_bar": 0})
    assert got["bond"] == {**got["bond"], "status": S.MEASURED, "value": 0}
    assert got["angle"]["value"] == 0 and got["angle"]["outliers"] == []


def test_the_capped_record_does_not_cap_the_rows_passed_on(monkeypatch):
    many = [{"kind": "bond", "chain": "A", "resnum": i, "resname": "SER",
             "atoms": ["CB", "OG"], "ideal": 1.42, "model": 1.55,
             "delta": -0.13, "sigma": 0.02, "sigmas": 6.5,
             "conformation_dependent": False} for i in range(1, 51)]
    monkeypatch.setattr(AG, "assess", lambda *a, **k: {
        "state": "outliers", "bar": 5.0, "near_bar": 4.0,
        "above_bar": many, "near_bar_rows": [],
        "above_bar_fixed_target": 50, "above_bar_conformation_dependent": 0,
        "rows_unparsed": 0})
    out: list = []
    node = S.standard_geometry("unused.cif", rows_out=out)
    assert len(node["above_bar"]) == 40, "the record keeps its display cap"
    assert len(out) == 50 == node["n_above_bar"]


# ----------------------------------------------------- planarity, locally

def test_a_side_chain_out_of_plane_is_a_merged_group_row(tmp_path):
    res = _arg_residue(0.5)
    st = gemmi.read_structure(str(_write(tmp_path, [res])))
    node = S.local_planarity(st)
    assert node["status"] == S.MEASURED and node["value"] == 1, node
    row = node["outliers"][0]
    # The archive's group: the library's two planes joined at NE and CZ,
    # so CD is in it. An unmerged plane would be the four guanidinium atoms.
    assert row["atoms"] == MERGED_ARG_GROUP, row["atoms"]
    assert row["where"] == "A/5" and row["plane_type"] == "sidechain"
    assert row["library_correction_applicable"] is True
    assert row["bar_A"] == S.LOCAL_PLANE_RMS_BAR_A
    got_res = st[0]["A"][0]
    pts = np.array([[got_res.find_atom(n, "*").pos.x,
                     got_res.find_atom(n, "*").pos.y,
                     got_res.find_atom(n, "*").pos.z]
                    for n in MERGED_ARG_GROUP])
    c = pts - pts.mean(axis=0)
    d = c @ np.linalg.svd(c)[2][-1]
    assert row["plane_rmsd"] == pytest.approx(float(np.sqrt((d * d).mean())),
                                              abs=1e-3)
    assert row["max_atom_distance_A"] == pytest.approx(float(abs(d).max()),
                                                       abs=1e-3)
    assert row["worst_atom"] == MERGED_ARG_GROUP[int(np.argmax(abs(d)))]


def test_the_bar_decides_on_both_sides(tmp_path):
    _library_or_skip()
    seen = {True: 0, False: 0}
    for i, shift in enumerate(np.arange(0.30, 0.52, 0.02)):
        res = _arg_residue(float(shift))
        st = gemmi.read_structure(str(_write(tmp_path, [res],
                                             name=f"m{i}.cif")))
        at = {a.name: a for a in st[0]["A"][0]}
        pts = [at[n].pos for n in MERGED_ARG_GROUP]
        from depverdict.geometry import measure
        rms = measure.plane_rms(pts)
        node = S.local_planarity(st)
        flagged = node["value"] == 1
        assert flagged == (rms > S.LOCAL_PLANE_RMS_BAR_A), (shift, rms, node)
        assert node["n_groups_measured"] >= 1
        seen[flagged] += 1
    assert seen[True] and seen[False], (
        "the sweep must cross the bar, or it tests one side only", seen)


def test_a_non_standard_component_is_named_and_not_measured(tmp_path):
    lig = gemmi.Residue()
    lig.name, lig.seqid = "LIG", gemmi.SeqId("900")
    for i, n in enumerate(("C1", "C2", "C3", "C4")):
        lig.add_atom(_atom(n, "C", (10.0 + i, 10.0, 10.0)))
    st = gemmi.read_structure(str(_write(tmp_path, [_arg_residue(0.0), lig])))
    node = S.local_planarity(st)
    assert node["status"] == S.MEASURED and node["value"] == 0
    assert "LIG" in node["components_not_assessed"]
    assert node["n_groups_measured"] >= 1


def test_no_library_is_not_a_planar_model(monkeypatch):
    def gone():
        raise library.LibraryUnavailable("no CCP4 monomer library")
    monkeypatch.setattr(S._library, "chosen", gone)
    st = gemmi.Structure()
    st.add_model(gemmi.Model("1"))
    node = S.local_planarity(st)
    assert node["status"] == S.NOT_MEASURED and node["value"] is None
    assert "no CCP4 monomer library" in node["reason"]


def test_the_correction_and_the_measurement_share_one_group_definition():
    """`op_plane` and the state's measurement both call `plane_groups`."""
    import inspect
    src = inspect.getsource(fix.op_plane)
    assert "plane_groups(at, hrt)" in src
    assert "merged_planes" not in src, (
        "a second copy of the merge inside op_plane can drift from the "
        "one the measurement uses")
    assert "fix.plane_groups" in inspect.getsource(S.local_planarity)


# ------------------------------------------------------ the bar's source

def _bench_module():
    path = ROOT / "bench" / "measure_plane_outlier_floor.py"
    spec = importlib.util.spec_from_file_location("plane_floor", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_the_bar_is_the_recorded_floor_less_half_a_printed_digit():
    rec = json.loads((ROOT / "bench" / "plane_outlier_floor.json").read_text())
    assert rec["generator"] == "bench/measure_plane_outlier_floor.py"
    assert (ROOT / rec["generator"]).is_file()
    assert rec["n_sidechain_rows"] > 0 and rec["reports_read"] > 0
    floor = rec["lowest_plane_rmsd_A"]
    assert floor == min(r["plane_rmsd_A"] for r in rec["rows"])
    assert S.LOCAL_PLANE_RMS_BAR_A == pytest.approx(floor - 0.005,
                                                     abs=1e-12)


def test_the_generator_reads_the_floor_and_counts_a_copy_once(tmp_path):
    def report(rows):
        subs = "".join(
            f'<ModelledSubgroup chain="A" resnum="{n}" resname="{name}">'
            f'<plane-outlier type="{t}" {attr}/></ModelledSubgroup>'
            for n, name, t, attr in rows)
        return (f'<?xml version="1.0" ?><wwPDB-validation-information>'
                f'{subs}</wwPDB-validation-information>')
    d = tmp_path / "cohort"
    d.mkdir()
    one = report([(5, "ARG", "sidechain", 'planeRMSD="0.12"'),
                  (6, "GLU", "peptide", 'omega="147.0"')])
    (d / "a.xml").write_text(one)
    (d / "a_copy.xml").write_text(one)
    (d / "b.xml").write_text(report([(9, "TYR", "sidechain",
                                      'planeRMSD="0.08"')]))
    rec = _bench_module().measure(d)
    assert rec["reports_read"] == 2, "a copy under a second name counted"
    assert rec["n_sidechain_rows"] == 2
    assert rec["lowest_plane_rmsd_A"] == 0.08
    assert rec["plane_outliers_by_type"] == {"peptide": 1, "sidechain": 2}


# ----------------------------------------------- the rule and the branches

def _state(local, *, report=None, set_aside=None, with_map=True, sg=None):
    flags = report if report is not None else {
        cls: S.not_measured("no validation report was supplied", None)
        for cls in S.FLAG_CLASSES}
    if set_aside is not None:
        flags = {**flags, "set_aside": set_aside}
    st = {"model": {"chains": ["A", "B"], "n_atoms": 120},
          "maps_used": (S.measured("/fixture/maps.mtz", "fixture")
                        if with_map else
                        S.not_measured("no map in this fixture", None)),
          "independent_quality": {
              "clashscore": S.measured(3.0, "fixture"),
              "rotamer_outlier_percent": S.measured(1.0, "fixture")},
          "local_validation": local,
          "validation_flags": flags}
    if sg is not None:
        st["standard_geometry"] = sg
    return st


def _decisions(d, branch):
    return [r for r in d["recommended"] + d["not_recommended"]
            if r["branch"].startswith(branch)]


def _plane_local(tmp_path):
    st = gemmi.read_structure(str(_write(tmp_path, [_arg_residue(0.5)])))
    node = S.local_planarity(st)
    assert node["value"] == 1, node
    return node


def test_with_no_report_a_local_plane_row_reaches_r23(tmp_path):
    local = {"plane": _plane_local(tmp_path)}
    state = _state(local)
    d = P.decide(state)
    got = [r for r in d["recommended"] if r["branch"].startswith("R23")]
    assert len(got) == 1 and got[0]["where"] == "A/5", d["recommended"]
    assert got[0]["operation"] == "geometry.plane"
    cited = [f["quantity"] for f in got[0]["fired_on"]]
    assert "local_validation.plane.outliers" in cited, cited
    assert "measured here" in got[0]["because"]
    assert d["coverage"]["local_geometry_rows"]["plane"] == 1
    v = P.verify_justifications(d, state)
    assert v["failed"] == 0, v


def test_a_report_row_wins_and_a_local_row_is_not_added_beside_it(tmp_path):
    local = {"plane": _plane_local(tmp_path)}
    rep_row = S._flag_row("A/9", {"atoms": [], "source": "standard_geometry",
                                  "resname": "TYR", "plane_type": "sidechain",
                                  "plane_rmsd": 0.08}, "plane")
    report = {**{cls: S.not_measured("not in this fixture", None)
                 for cls in S.FLAG_CLASSES},
              "plane": S.measured(1, "fixture report", residues=["A/9"],
                                  outliers=[rep_row])}
    state = _state(local, report=report)
    d = P.decide(state)
    wheres = {r["where"] for r in _decisions(d, "R23")}
    assert wheres == {"A/9"}, wheres
    assert d["coverage"]["local_geometry_rows"]["plane"] == 0
    cited = [f["quantity"] for r in _decisions(d, "R23")
             for f in r["fired_on"]]
    assert "validation_flags.plane.outliers" in cited


def test_at_a_set_aside_residue_the_local_row_stands_in(tmp_path):
    local = {"plane": _plane_local(tmp_path)}
    report = {**{cls: S.not_measured("not in this fixture", None)
                 for cls in S.FLAG_CLASSES},
              "plane": S.measured(0, "fixture report", residues=[],
                                  outliers=[])}
    state = _state(local, report=report,
                   set_aside={"n_rows": 1, "n_residues": 1,
                              "residues": ["A/5"], "residues_listed": 1,
                              "residues_all": ["A/5"]})
    d = P.decide(state)
    got = [r for r in d["recommended"] if r["branch"].startswith("R23")]
    assert [r["where"] for r in got] == ["A/5"], d["recommended"]
    assert P.verify_justifications(d, state)["failed"] == 0


def test_a_capped_set_aside_list_bounds_the_stand_ins_and_says_so(tmp_path):
    local = {"plane": _plane_local(tmp_path)}
    report = {**{cls: S.not_measured("not in this fixture", None)
                 for cls in S.FLAG_CLASSES},
              "plane": S.measured(0, "fixture report", residues=[],
                                  outliers=[])}
    state = _state(local, report=report,
                   set_aside={"n_rows": 3, "n_residues": 300,
                              "residues": ["A/7"], "residues_listed": 1})
    pairs, note = P.local_geometry_stand_ins(state, "plane")
    assert pairs == [] and "1 of 300" in note, (pairs, note)
    d = P.decide(state)
    assert any("1 of 300" in s for s in d["coverage"]["could_not_run"])


def test_with_no_report_a_local_bond_reaches_r22_and_s00_steps_aside(built):
    local = S.local_standard_geometry(built["model"], built["above"],
                                      built["sg"])
    raw_thr = [r for r in built["above"] if r["resnum"] == 176]
    sg = {"state": S.MEASURED, "bar": 5.0, "n_above_bar_fixed_target": 1,
          "n_above_bar_conformation_dependent": 0,
          "above_bar_fixed_target_rows": raw_thr, "above_bar": raw_thr,
          "above_bar_capped_at": 40}
    state = _state(local, sg=sg)
    d = P.decide(state)
    r22 = [r for r in d["recommended"] if r["branch"].startswith("R22")]
    assert [r["where"] for r in r22] == ["B/176"], d["recommended"]
    cited = [f["quantity"] for f in r22[0]["fired_on"]]
    assert cited == ["local_validation.bond.outliers[0].z"], cited
    assert "that run's" in r22[0]["because"]
    assert not _decisions(d, "S00"), (
        "the same bond recommended a second time by the state branch")
    assert not [r for r in d["recommended"] if r["where"] == "A/13"], (
        "a bond across two residues is not a single-residue correction")
    assert P.verify_justifications(d, state)["failed"] == 0

    # Without the local bond rows the state branch still answers, which
    # shows the step aside above is caused by those rows.
    without = _state({"angle": local["angle"]}, sg=sg)
    s00 = [r for r in P.decide(without)["recommended"]
           if r["branch"].startswith("S00")]
    assert len(s00) == 1, s00


def test_a_local_backbone_angle_goes_to_the_restrained_refinement(built):
    local = S.local_standard_geometry(built["model"], built["above"],
                                      built["sg"])
    state = _state(local)
    d = P.decide(state)
    s09 = [r for r in d["recommended"] if r["branch"].startswith("S09")]
    assert len(s09) == 1 and s09[0]["where"] == "A/305", d["recommended"]
    tgt = s09[0]["kwargs"]["targets"][0]
    tau = [o for o in local["angle"]["outliers"]
           if o["atoms"] == ["N", "CA", "C"]][0]
    assert tgt["report_mean"] == tau["report_mean"]
    assert tgt["report_stdev"] == tau["report_stdev"] == 1.3
    assert "local_validation.angle.outliers" in [
        f["quantity"] for f in s09[0]["fired_on"]]
    assert "as that run reproduces it" in s09[0]["because"]
    assert P.verify_justifications(d, state)["failed"] == 0


def test_a_local_side_chain_angle_reaches_r15_with_a_library_ceiling(built):
    _library_or_skip()
    local = S.local_standard_geometry(built["model"], built["above"],
                                      built["sg"])
    cbo = [o for o in local["angle"]["outliers"]
           if o["atoms"] == ["CA", "CB", "OG1"]][0]
    assert cbo["ceiling_against_report"] is not None, cbo["library"]
    state = _state(local)
    d = P.decide(state)
    decided = [r for r in d["recommended"] + d["not_recommended"]
               if r["where"] == "A/305" and r["branch"].startswith("R15")]
    # The fixture's target is the archive's, so the library's ideal lands
    # inside the ceiling bar and the branch has something to recommend.
    assert abs(cbo["ceiling_against_report"]) <= P.bar("CEILING_CLEARS_Z"), (
        cbo["ceiling_against_report"])
    assert len(decided) == 1 and decided[0]["action"] == P.RECOMMEND, decided
    assert ("local_validation.angle.outliers[0]."
            "ceiling_against_report") in [
        f["quantity"] for f in decided[0]["fired_on"]]
    assert "as that run reproduces them" in decided[0]["because"]
    assert P.verify_justifications(d, state)["failed"] == 0


# ----------------------------------------------------------- the driver

def test_the_driver_builds_a_bond_operation_from_a_local_row(built):
    local = S.local_standard_geometry(built["model"], built["above"],
                                      built["sg"])
    state = _state(local)
    ops, why = DRV._operations_from_state(
        state, {"sub_operation": "bond"}, decision={"where": "B/176"})
    assert why == "" and len(ops) == 1, (ops, why)
    assert ops[0]["op"] == "bond" and ops[0]["chain"] == "B"
    assert ops[0]["seqid"] == 176 and ops[0]["atoms"] == ["CB", "OG1"]

    ops, why = DRV._operations_from_state(
        state, {"sub_operation": "bond"}, decision={"where": "A/13"})
    assert ops == [] and "no remaining outlier row" in why, why
    assert "dropped by the branch's own conditions" in why, why


def test_the_driver_builds_a_plane_operation_and_a_report_row_wins(tmp_path):
    local = {"plane": _plane_local(tmp_path)}
    ops, why = DRV._operations_from_state(
        _state(local), {"sub_operation": "plane"},
        decision={"where": "A/5"})
    assert len(ops) == 1 and ops[0]["op"] == "plane", (ops, why)
    assert (ops[0]["chain"], ops[0]["seqid"]) == ("A", 5)

    report = {**{cls: S.not_measured("not in this fixture", None)
                 for cls in S.FLAG_CLASSES},
              "plane": S.measured(0, "fixture report", residues=[],
                                  outliers=[])}
    ops, why = DRV._operations_from_state(
        _state(local, report=report), {"sub_operation": "plane"},
        decision={"where": "A/5"})
    assert ops == [], ops


# ------------------------------------------------------- the state brief

def test_the_state_brief_carries_the_three_classes(monkeypatch, tmp_path,
                                                   built):
    thr = _thr_residue()
    model = _write(tmp_path, [thr], name="brief.cif")

    def fake_sg(model, restraint_dictionary="", timeout=1800,
                rows_out=None):
        if rows_out is not None:
            rows_out.extend(built["above"])
        return {"state": S.MEASURED, "bar": 5.0, "near_bar": 4.0,
                "n_above_bar": len(built["above"]), "n_near_bar": 0}
    monkeypatch.setattr(S, "standard_geometry", fake_sg)
    monkeypatch.setattr(S, "independent_quality", lambda *a, **k: {
        "clashscore": S.not_measured("not in this fixture", None),
        "rotamer_outlier_percent": S.not_measured("not in this fixture",
                                                  None)})
    monkeypatch.setattr(S, "local_validation", lambda *a, **k: {
        "rotamer": S.not_measured("not in this fixture", None)})
    rec = S.state_brief(str(model), recalculate=False)
    lv = rec["local_validation"]
    assert lv["bond"]["status"] == S.MEASURED and lv["bond"]["value"] == 2
    assert lv["angle"]["status"] == S.MEASURED and lv["angle"]["value"] == 2
    assert lv["plane"]["status"] in (S.MEASURED, S.NOT_MEASURED)
    json.loads(json.dumps(rec))
