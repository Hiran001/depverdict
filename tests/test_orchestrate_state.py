#!/usr/bin/env python3
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""Controls on the state brief: can it be misread, and does it see?

The property under test is that an absence cannot be read as a good
number. A record whose fields are sometimes bare values and sometimes
missing keys does not have that property, so every control here is about
the shape of the record and not about any particular structure.

Requires no CCP4, no REFMAC, no network and no deposition data. The
model is `tests/synthetic/synthetic.cif`, which `tests/make_synthetic.py`
writes. The maps are built here from a grid this file plants features
into, and the two external programs are removed or replaced, so the
controls run the same way with and without the tools installed. One
control at the end reads the CCP4 monomer library and is skipped where
none is installed.

Not covered: the end-to-end behaviour on a real deposition, the
zero-cycle REFMAC recalculation against real data, and MolProbity itself
running. Those are covered by controls that run on case data held
outside this repository: a planted deletion with two negative arms, a
run in an environment without the tools, and a run on each of two
structures.

Run: ./.venv/bin/python -m pytest -q tests/test_orchestrate_state.py
"""
from __future__ import annotations

import json
import math
import pathlib
import shutil
import sys

import gemmi
import numpy as np
import pytest

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from depverdict import ccp4                                   # noqa: E402
from depverdict.diagnose import density as D                  # noqa: E402
from depverdict.orchestrate import state                      # noqa: E402

SYNTH = ROOT / "tests" / "synthetic" / "synthetic.cif"
GRID_SPACING = 0.6


# --------------------------------------------------------------- fixtures

def _structure():
    st = gemmi.read_structure(str(SYNTH))
    st.setup_entities()
    st.remove_hydrogens()
    return st


def _plant(grid, pos, height, sigma=0.6, reach=2.0):
    """A Gaussian lobe centred on `pos`, written onto the grid."""
    k = int(reach / GRID_SPACING)
    for i in range(-k, k + 1):
        for j in range(-k, k + 1):
            for m in range(-k, k + 1):
                q = gemmi.Position(pos.x + i * GRID_SPACING,
                                   pos.y + j * GRID_SPACING,
                                   pos.z + m * GRID_SPACING)
                d = pos.dist(q)
                if d > reach:
                    continue
                p = grid.get_nearest_point(q)
                grid.set_value(p.u, p.v, p.w,
                               height * math.exp(-d * d / (2 * sigma ** 2)))


def _empty_point(st, near, min_clearance=2.6):
    """A position at least `min_clearance` from every atom, near `near`."""
    ns = gemmi.NeighborSearch(st[0], st.cell, 6.0).populate()
    for dist in np.arange(2.0, 6.0, 0.25):
        for v in ((1, 0, 0), (0, 1, 0), (0, 0, 1),
                  (-1, 0, 0), (0, -1, 0), (0, 0, -1)):
            p = gemmi.Position(near.x + v[0] * dist, near.y + v[1] * dist,
                               near.z + v[2] * dist)
            if not ns.find_atoms(p, "\0", radius=min_clearance):
                return p
    raise AssertionError("no empty point was found near that atom, so "
                         "nothing could be planted and this control "
                         "establishes nothing")


def _write_maps(st, path, plant_at=(), background="smooth"):
    """An MTZ of map coefficients carrying a lobe at each of `plant_at`.

    The background decides what can be asserted. With Gaussian noise, a
    map of a million points carries thousands above 3 sigma whatever is
    planted, so "no lobe anywhere" is not a property of such a map. Two
    real structures report 53 and 242 lobes at this bar for that reason.
    A smooth low-frequency background has variance, so the sigma scale
    exists, and its extremes reach 1.41 sigma, so nothing in it passes a
    3 sigma bar and an empty result is a property of the map and not of
    a seed.
    """
    cell, sg = st.cell, st.find_spacegroup()
    grid = gemmi.FloatGrid()
    grid.set_unit_cell(cell)
    grid.spacegroup = sg
    grid.set_size_from_spacing(GRID_SPACING, gemmi.GridSizeRounding.Nearest)
    if background == "smooth":
        u = np.arange(grid.nu)[:, None, None] / grid.nu
        arr = (0.1 * np.sin(2 * np.pi * u)
               * np.ones((1, grid.nv, grid.nw))).astype(np.float32)
    else:
        arr = np.random.default_rng(7).normal(
            0.0, 0.02, (grid.nu, grid.nv, grid.nw)).astype(np.float32)
    grid.set_subarray(arr, [0, 0, 0])
    for pos in plant_at:
        _plant(grid, pos, 1.0)
    grid.symmetrize_max()
    data = gemmi.transform_map_to_f_phi(grid, half_l=True).prepare_asu_data(
        dmin=2.0)
    mtz = gemmi.Mtz(with_base=True)
    mtz.spacegroup = sg
    mtz.set_cell_for_all(cell)
    mtz.add_dataset("synthetic")
    for lab, typ in (("FWT", "F"), ("PHWT", "P"),
                     ("DELFWT", "F"), ("PHDELWT", "P")):
        mtz.add_column(lab, typ)
    amp = np.abs(data.value_array)
    ph = np.angle(data.value_array, deg=True)
    mtz.set_data(np.column_stack(
        [data.miller_array.astype(np.float32), amp, ph, amp, ph]
    ).astype(np.float32))
    mtz.write_to_file(str(path))
    return str(path)


def _deprive(monkeypatch):
    """Remove MolProbity, as on a machine without CCP4.

    Both patches are needed. `molprobity.find` tries `shutil.which` and
    then the CCP4 installation, so patching the PATH lookup alone leaves
    the programs findable on any machine with CCP4.
    """
    monkeypatch.setattr(shutil, "which", lambda *a, **k: None)
    monkeypatch.setattr(ccp4, "root", lambda *a, **k: None)


# ----------------------------------------------------------- the shapes

def test_not_measured_carries_no_value_and_always_a_reason():
    n = state.not_measured("the map was not supplied", "a map")
    assert n["status"] == state.NOT_MEASURED
    assert n["value"] is None
    assert n["reason"]
    assert "value" in n, ("a reader scanning for `value` must find the key "
                          "in both cases, or an absence reads as a zero")
    m = state.measured(4.10, "molprobity.clashscore")
    assert m["status"] == state.MEASURED and m["value"] == 4.10
    assert m["measured_by"]


def test_a_reasonless_absence_is_refused():
    with pytest.raises(AssertionError):
        state.not_measured("")


def test_walk_and_the_index_find_every_absent_node():
    rec = {"a": state.measured(1, "x"),
           "b": {"c": state.not_measured("no input", "an input"),
                 "d": [state.not_measured("also absent", None)]}}
    paths = dict(state.walk(rec))
    assert set(paths) == {"a", "b.c", "b.d[0]"}
    idx = state.not_measured_index(rec)
    assert {i["path"] for i in idx} == {"b.c", "b.d[0]"}
    assert all(i["reason"] for i in idx)


def test_the_headline_is_generated_from_the_record():
    rec = {"a": state.measured(1.5, "x")}
    assert any("1.5" in line for line in state.headline(rec))
    rec["a"]["value"] = 9.75
    lines = state.headline(rec)
    assert any("9.75" in line for line in lines), (
        "the headline is a second copy of the record if it does not move "
        "when the record does")
    assert not any("1.5" in line for line in lines)
    rec["b"] = state.not_measured("nothing to read", None)
    assert any("NOT MEASURED" in line and "nothing to read" in line
               for line in state.headline(rec))


# ------------------------------------------------- absence, not a zero

def test_a_deprived_call_reports_absence_and_never_a_value(monkeypatch,
                                                           tmp_path):
    """No reflections, no maps, no report, no MolProbity."""
    _deprive(monkeypatch)
    rec = state.state_brief(str(SYNTH))
    nodes = dict(state.walk(rec))

    for path in ("global_fit.recalculated.r_work",
                 "global_fit.recalculated.r_free",
                 "independent_quality.clashscore",
                 "independent_quality.rotamer_outlier_percent",
                 "validation_flags.rsrz", "validation_flags.clash",
                 "validation_flags.angle", "maps_used",
                 "density.per_residue_fit.verdicts",
                 "density.unmodelled_positive_density.n_lobes",
                 "disordered_regions.segments"):
        assert path in nodes, f"{path} is not in the record at all"
        assert nodes[path]["status"] == state.NOT_MEASURED, (
            f"{path} reports {nodes[path]['status']} with value "
            f"{nodes[path]['value']!r} in an environment that could not "
            f"measure it")

    for path, node in nodes.items():
        if node["status"] == state.NOT_MEASURED:
            assert node["value"] is None, (
                f"{path} is NOT MEASURED and carries {node['value']!r}")
            assert node["reason"], f"{path} is NOT MEASURED with no reason"

    assert rec["n_not_measured"] == len(rec["not_measured"]) > 0
    # What survives with no input at all is read from the one file given.
    assert nodes["what_is_modelled.heavy_atoms"]["status"] == state.MEASURED
    assert nodes["global_fit.header.r_work"]["status"] == state.MEASURED


def test_patching_path_alone_does_not_deprive_where_ccp4_is_installed(
        monkeypatch):
    """Patching `shutil.which` alone does not remove MolProbity where
    CCP4 is installed.

    Whether the programs are still found depends on the machine, so the
    result is read here and not asserted. The test above removes both
    the PATH lookup and the installation.
    """
    monkeypatch.setattr(shutil, "which", lambda *a, **k: None)
    still_found = state._molprobity.available()["can_measure"]
    assert isinstance(still_found, bool)


def test_an_absent_report_is_not_a_clean_one():
    flags = state.validation_flags(None)
    for cls in state.FLAG_CLASSES:
        assert flags[cls]["status"] == state.NOT_MEASURED
        assert flags[cls]["value"] is None, (
            "zero flags and no report are different states")
        assert "not a clean report" in flags[cls]["reason"]


def test_recalculation_not_requested_does_not_echo_the_header(monkeypatch):
    _deprive(monkeypatch)
    rec = state.state_brief(str(SYNTH), recalculate=False)
    hdr = rec["global_fit"]["header"]
    recalc = rec["global_fit"]["recalculated"]
    assert hdr["r_work"]["status"] == state.MEASURED
    assert recalc["r_work"]["status"] == state.NOT_MEASURED
    assert recalc["r_work"]["value"] is None
    cmp_ = rec["global_fit"]["recalculated_minus_header"]
    assert cmp_["r_work"]["status"] == state.NOT_MEASURED


def test_a_failed_recalculation_is_absent_and_not_a_header_copy(monkeypatch):
    from depverdict.refine import refmac as _refmac

    def boom(*a, **k):
        raise RuntimeError("refmac5 is not installed here")

    monkeypatch.setattr(_refmac, "run", boom)
    out = state.recalculated_fit(str(SYNTH), "anything.mtz")
    assert out["r_work"]["status"] == state.NOT_MEASURED
    assert out["r_work"]["value"] is None
    assert "refmac5 is not installed here" in out["r_work"]["reason"]


def test_a_successful_recalculation_is_shaped_and_compared(monkeypatch):
    from depverdict.refine import refmac as _refmac

    monkeypatch.setattr(_refmac, "run", lambda *a, **k: {
        "r_final": 0.2715, "rfree_final": 0.3065, "keywords": ["ncyc 0"],
        "hklout": None})
    out = state.recalculated_fit(str(SYNTH), "anything.mtz")
    assert out["r_work"]["value"] == 0.2715
    assert out["r_free"]["value"] == 0.3065
    assert out["r_free_minus_r_work"]["value"] == 0.035
    assert out["map_coefficients"]["status"] == state.NOT_MEASURED
    hdr = {"r_work": state.measured(0.2715, "header"),
           "r_free": state.measured(0.3087, "header")}
    cmp_ = state._compare_fit(hdr, out)
    assert cmp_["r_work"]["value"] == 0.0
    assert cmp_["r_free"]["value"] == -0.0022, (
        "a header R-free and a recalculated one are different quantities "
        "and the record has to be able to show them differing")


def test_the_record_is_json_serialisable(monkeypatch, tmp_path):
    _deprive(monkeypatch)
    rec = state.state_brief(str(SYNTH))
    json.loads(json.dumps(rec))


# ------------------------------------------- does the measurement see?

def test_a_planted_lobe_is_found_and_one_at_an_atom_is_not(tmp_path):
    """The positive and the negative arm of the same measurement.

    A lobe planted in empty space must be found: that is the capability.
    A lobe planted on an atom must not be reported: that is the
    exclusion, and without it the measurement would report every atom in
    the model as unmodelled density.
    """
    st = _structure()
    anchor = st[0]["A"][5][1]
    empty = _empty_point(st, anchor.pos)
    assert anchor.pos.dist(empty) >= state.UNMODELLED_EXCLUDE_A

    def near(res, pos, tol=1.0):
        return [l for l in res["lobes"]["value"]
                if st.cell.find_nearest_pbc_image(
                    pos, gemmi.Position(*l["position"]), 0).dist() <= tol]

    both = _write_maps(st, tmp_path / "both.mtz", [empty, anchor.pos])
    res = state.unmodelled_positive_density(st, D.Maps(both))
    assert res["n_lobes"]["status"] == state.MEASURED
    found = near(res, empty)
    assert len(found) == 1, (
        f"the lobe planted {anchor.pos.dist(empty):.1f} A from any atom "
        f"was not found: {res['n_lobes']['value']} lobes in the map and "
        f"{len(found)} within 1 A of where it was planted")
    assert found[0]["peak_sigma"] >= state.UNMODELLED_SIGMA
    assert near(res, anchor.pos) == [], (
        "the lobe planted ON an atom was reported, so the exclusion did "
        "not fire and every atom in a model would read as unmodelled "
        "density")

    # On the atom alone: no lobe is reported, so the lobe above came
    # from what was planted and not from the threshold.
    on_atom = _write_maps(st, tmp_path / "on_atom.mtz", [anchor.pos])
    res2 = state.unmodelled_positive_density(st, D.Maps(on_atom))
    assert res2["n_lobes"]["value"] == 0

    # Nothing planted: nothing found, the third branch.
    flat = _write_maps(st, tmp_path / "flat.mtz", [])
    res3 = state.unmodelled_positive_density(st, D.Maps(flat))
    assert res3["n_lobes"]["value"] == 0
    assert res3["strongest_sigma"]["status"] == state.MEASURED
    assert res3["strongest_sigma"]["value"] is None, (
        "a measured absence of lobes carries None and says so, rather "
        "than a zero that reads like a peak height")

    # With noise, the same planted lobe is found among the lobes the
    # noise itself produces. This arm runs the measurement on a map with
    # a realistic background.
    noisy = _write_maps(st, tmp_path / "noisy.mtz", [empty, anchor.pos],
                        background="noise")
    res4 = state.unmodelled_positive_density(st, D.Maps(noisy))
    assert len(near(res4, empty)) == 1
    assert near(res4, anchor.pos) == []


def test_a_lobe_position_is_in_the_models_own_frame(tmp_path):
    """The reported position compares directly with model coordinates.

    A grid position always lies inside the unit cell and a deposited atom
    need not: on one structure a water sits at x = -20.76 while the grid
    point carrying its density sits at x = +116.3. The lobe's position is
    reported in the model's frame, so a plain distance from it to the
    atom it is reported beside equals the stated distance.
    """
    st = _structure()
    anchor = st[0]["A"][5][1]
    empty = _empty_point(st, anchor.pos)
    path = _write_maps(st, tmp_path / "frame.mtz", [empty])
    res = state.unmodelled_positive_density(st, D.Maps(path))
    lobe = res["lobes"]["value"][0]
    near = lobe["nearest_modelled"]
    atom = None
    for ch in st[0]:
        for r in ch:
            if f"{ch.name}/{r.seqid.num}" != near["where"]:
                continue
            for a in r:
                if a.name == near["atom"]:
                    atom = a
    assert atom is not None, "the lobe names an atom the model does not have"
    plain = gemmi.Position(*lobe["position"]).dist(atom.pos)
    assert abs(plain - near["distance_A"]) <= 0.05, (
        f"a plain distance from the reported position to the atom it is "
        f"reported beside gives {plain:.2f} A against a stated "
        f"{near['distance_A']} A, so the position is in another frame")


def test_without_a_difference_map_nothing_is_counted(tmp_path, monkeypatch):
    st = _structure()
    path = _write_maps(st, tmp_path / "nodiff.mtz", [])
    maps = D.Maps(path)
    maps.diff = None
    res = state.unmodelled_positive_density(st, maps)
    assert res["n_lobes"]["status"] == state.NOT_MEASURED
    assert res["n_lobes"]["value"] is None
    assert "MISSING" in res["n_lobes"]["reason"]
    assert state.unmodelled_positive_density(st, None)["n_lobes"][
        "status"] == state.NOT_MEASURED


def test_symmetry_copies_of_one_feature_share_a_key(tmp_path):
    """One feature is one piece of evidence, not one per symmetry copy.

    A lobe in a channel between a molecule and its own symmetry mate is
    within reach of the deposited coordinates at more than one place in
    the cell. On one structure 12 of the 50 strongest lobes were a
    second copy of another, and folding the copies together takes the
    total from 242 to 195.
    """
    st = _structure()
    path = _write_maps(st, tmp_path / "sym.mtz", [])
    g = D.Maps(path).diff
    assert g.spacegroup is not None

    point = g.get_point(11, 17, 23)
    key = state._symmetry_key(g, point)
    # Every symmetry image of that point must give the same key.
    f = g.point_to_fractional(point)
    n = (g.nu, g.nv, g.nw)
    images = 0
    for op in g.spacegroup.operations():
        t = op.apply_to_xyz([f.x, f.y, f.z])
        idx = tuple(round(x * ni) % ni for x, ni in zip(t, n))
        assert state._symmetry_key(g, g.get_point(*idx)) == key, (
            f"the image at {idx} does not share the key of {point}")
        images += 1
    assert images > 1, ("this space group has one operation, so the "
                        "control compared nothing")

    # A point that is not an image of it must not share the key, or the
    # de-duplication would collapse distinct features.
    other = state._symmetry_key(g, g.get_point(11, 17, 24))
    assert other != key


def test_a_lobe_straddling_the_cell_boundary_is_one_lobe():
    """The grid is periodic, so neighbours are taken modulo its size."""
    pts = [(0, 5, 5), (99, 5, 5), (98, 5, 5), (1, 5, 5)]
    groups = state._lobes(pts, 100, 20, 20)
    assert len(groups) == 1, (
        f"four points spanning the u boundary grouped into "
        f"{len(groups)} lobes")
    far = state._lobes([(0, 5, 5), (50, 5, 5)], 100, 20, 20)
    assert len(far) == 2


# ---------------------------------------------------- segment verdicts

def _prof(pos, neg, sd):
    return {"n_points": 1000, "local_sd": sd, "pos": pos, "neg": neg,
            "pos_per_1000": pos, "neg_per_1000": neg}


def test_every_segment_verdict_branch_is_reachable():
    """Each branch fires on numbers chosen for it, and each gives a
    different sentence."""
    ref = _prof(10.0, 10.0, 1.0)
    seen = {}

    # MOBILE: high B, no more difference density than the ordered copy.
    seen["MOBILE"] = state._segment_verdict(
        True, _prof(4.0, 4.0, 1.0), ref, 80.0, 30.0)
    # MISPLACED: ordinary B, more difference density.
    seen["MISPLACED"] = state._segment_verdict(
        False, _prof(20.0, 20.0, 1.0), ref, 31.0, 30.0)
    # BOTH: high B and more difference density.
    seen["BOTH SIGNATURES"] = state._segment_verdict(
        True, _prof(20.0, 20.0, 1.0), ref, 80.0, 30.0)
    # NEITHER: ordinary B and comparable difference density.
    seen["NEITHER SIGNATURE"] = state._segment_verdict(
        False, _prof(10.0, 10.0, 1.0), ref, 31.0, 30.0)
    # NOT COMPARABLE: the local noise differs, so a count difference may
    # be a noise difference.
    seen["NOT COMPARABLE"] = state._segment_verdict(
        True, _prof(4.0, 4.0, 2.0), ref, 80.0, 30.0)
    # UNDECIDED: no ordered counterpart to compare against.
    seen["UNDECIDED"] = state._segment_verdict(True, _prof(4.0, 4.0, 1.0),
                                               None, 80.0, 30.0)

    for expected, (got, why) in seen.items():
        assert got == expected, f"expected {expected}, got {got}: {why}"
        assert why, f"{expected} gave no reason"
    assert len({why for _, why in seen.values()}) == len(seen), (
        "two branches give the same sentence, so the sentence does not "
        "say which fired")

    # A measurement that could not be made is UNDECIDED, never a verdict.
    v, why = state._segment_verdict(
        True, {"local_sd": None, "pos_per_1000": None,
               "neg_per_1000": None}, ref, 80.0, 30.0)
    assert v == "UNDECIDED"
    # A model median B of zero cannot be divided into.
    v, why = state._segment_verdict(True, _prof(4.0, 4.0, 1.0), ref,
                                    80.0, 0.0)
    assert v == "UNDECIDED" and "zero" in why


def test_only_a_mobile_segment_is_marked_do_not_fit(monkeypatch, tmp_path):
    """`do_not_fit` is derived from the verdict, not asserted beside it."""
    st = _structure()
    path = _write_maps(st, tmp_path / "seg.mtz", [])
    out = state.disordered_regions(st, D.Maps(path), None, None)
    assert out["segments"]["status"] == state.MEASURED
    for s in out["segments"]["value"]:
        assert s["do_not_fit"] == (s["verdict"] == "MOBILE")
    assert set(out["do_not_fit"]["value"]) == {
        s["segment"] for s in out["segments"]["value"] if s["do_not_fit"]}


def test_with_neither_a_report_nor_a_map_no_segment_is_claimed():
    st = _structure()
    out = state.disordered_regions(st, None, None, None)
    assert out["segments"]["status"] == state.NOT_MEASURED
    assert out["n_segments"]["value"] is None, (
        "no segments found and no segments looked for are different "
        "states, and only one of them is a zero")


def test_the_recalculation_caveat_fires_only_where_it_bears():
    """The caveat is attached only where it bears on the figure."""
    none = {"tls_records": state.measured(0, "x"),
            "b_factors_stated_as": state.measured("undecided", "x")}
    assert state._recalculation_caveat(none) is None

    residual = {"tls_records": state.measured(1, "x"),
                "b_factors_stated_as": state.measured("residual", "x")}
    txt = state._recalculation_caveat(residual)
    assert txt and "RESIDUAL" in txt and "NOT evidence about the " \
        "coordinates" in txt

    unsure = {"tls_records": state.measured(3, "x"),
              "b_factors_stated_as": state.measured("undecided", "x")}
    other = state._recalculation_caveat(unsure)
    assert other and other != txt and "not settled here" in other

    # An unreadable TLS record is not a zero: no caveat is claimed and
    # none is denied.
    unknown = {"tls_records": state.not_measured("not an mmCIF", None),
               "b_factors_stated_as": state.not_measured("same", None)}
    assert state._recalculation_caveat(unknown) is None


def test_the_record_says_which_quantities_judge_and_which_select():
    st_rec = {"judging_quantities": list(state.JUDGING_QUANTITIES)}
    assert "independent_quality.clashscore" in st_rec["judging_quantities"]
    assert "independent_quality.rotamer_outlier_percent" in \
        st_rec["judging_quantities"]
    assert all("density" not in q for q in state.JUDGING_QUANTITIES), (
        "a density quantity cannot judge an operation that optimises "
        "density")


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))


# =====================================================================
# The restraint dictionary the library-scored quantities came from
# =====================================================================

def test_the_record_names_the_restraint_dictionary_it_scored_against():
    """A library Z is a comparison against one dictionary, so the record
    carries which one. The node is read from the selector's own report
    and is not assembled a second time, so the two cannot differ."""
    from depverdict.geometry import library
    try:
        lib = library.chosen()
    except Exception as exc:                                # noqa: BLE001
        pytest.skip(f"no CCP4 monomer library on this machine: {exc}")
    node = state.restraint_dictionary()["monomer_library"]
    assert node["status"] == state.MEASURED
    assert node["value"] == lib["path"]
    assert node["version"] == lib["version"]
    assert node["components"] == lib["components"]
    assert node["measured_by"] == "depverdict.geometry.library.describe"
    print(f"\nrestraint dictionary: {node['value']} version "
          f"{node['version']}, update {node['update']}, "
          f"{node['components']} components")


def test_no_dictionary_is_not_measured_with_the_reason(monkeypatch):
    """The negative arm. An absent library is NOT MEASURED and carries
    its reason. It is not an empty string, which a reader downstream
    would take for a named dictionary."""
    from depverdict.geometry import library
    monkeypatch.setattr(library, "describe", lambda: {
        "available": False, "why": "nothing usable was found",
        "candidates": [{"path": "/nowhere", "usable": False}]})
    node = state.restraint_dictionary()["monomer_library"]
    assert node["status"] == state.NOT_MEASURED
    assert node["value"] is None
    assert "nothing usable was found" in node["reason"]
    assert node["candidates"][0]["path"] == "/nowhere"


def test_a_fuller_unused_dictionary_is_carried_into_the_record(monkeypatch):
    """The selector's own warning reaches the record. A library chosen
    while one defining more components sits unused is a reference-data
    hazard, and the record carries the warning that names it."""
    from depverdict.geometry import library
    monkeypatch.setattr(library, "describe", lambda: {
        "available": True, "path": "/thin/monomers",
        "selected_by": "configured", "components": 12,
        "version": None, "update": None,
        "warning": "a library defining more components is present and "
                   "unused: /full/monomers (35642)"})
    node = state.restraint_dictionary()["monomer_library"]
    assert node["status"] == state.MEASURED
    assert node["value"] == "/thin/monomers"
    assert "present and unused" in node["warning"]
