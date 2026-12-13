# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""The decision loop keeps a water deletion only where the site is empty.

A water carrying a report-flagged ground (a serious clash, a clash with a
report RSCC below 0.80, or mFo-DFc below -3 sigma; weak density alone is
never one) is a removal candidate. Deleting it asserts that nothing belongs
at its site, so the driver judges every vacated site on the map the cycle
recomputed from the model without the waters
(`driver.vacated_water_sites`, through `diagnose.omit_site`). A cycle
whose vacated site is occupied, or could not be assessed, is rolled back,
and every later proposal keeps those waters
(`policy.residues_held_at_their_site`), so the deletion is proposed again
without them.

The fixture is the synthetic package with three waters: one 1.1 A from a
protein atom and two in solvent. The map recomputed without the waters is
built here, with density planted at the site of the clashing water or not.
Nothing here needs CCP4.
"""
from __future__ import annotations

import pathlib
import subprocess
import sys

import gemmi
import numpy as np
import pytest

from depverdict.orchestrate import driver as D
from depverdict.orchestrate import policy as P
from depverdict.refine import waters as W
from depverdict.refine.run import review_waters

TESTS = pathlib.Path(__file__).resolve().parent


# ------------------------------------------------------------- grounds

def test_the_grounds_are_flags_and_weak_density_alone_is_none():
    rows = [
        {"chain": "W", "resnum": 1, "resname": "HOH", "n_clashes": 1,
         "worst_clash": 0.62, "rscc": 0.95},
        {"chain": "W", "resnum": 2, "resname": "HOH", "n_clashes": 1,
         "worst_clash": 0.42, "rscc": 0.75},
        {"chain": "W", "resnum": 3, "resname": "HOH", "n_clashes": 0,
         "worst_clash": 0.0, "rscc": 0.45},
        {"chain": "W", "resnum": 4, "resname": "HOH", "n_clashes": 1,
         "worst_clash": 0.42, "rscc": 0.85},
    ]
    got = {v["resnum"]: v["removal_grounds"] for v in W.triage(rows)}
    assert got == {1: ["clash_serious"],
                   2: ["clash_with_rscc_below_flagged"],
                   3: [], 4: []}, got
    refuted = W.triage([{"chain": "W", "resnum": 5, "resname": "HOH",
                         "n_clashes": 0, "worst_clash": 0.0}],
                       maps_lookup=lambda c, n: (0.4, -3.6))
    assert refuted[0]["removal_grounds"] == ["negative_difference_density"]


# ------------------------------------------------------------- fixture

def _fixture(tmp_path):
    subprocess.run([sys.executable, str(TESTS / "make_synthetic.py"),
                    str(tmp_path / "in")], check=True, capture_output=True)
    st = gemmi.read_structure(str(tmp_path / "in" / "synthetic.cif"))
    st.setup_entities()
    anchor = next(a.pos for r in st[0][0] for a in r)
    chain = gemmi.Chain("W")
    sites = [(anchor.x + 1.1, anchor.y, anchor.z), None, None]
    # Two solvent sites, 6 A from every protein atom.
    ns = gemmi.NeighborSearch(st[0], st.cell, 7.0).populate()
    found = []
    rng = np.random.default_rng(3)
    while len(found) < 2:
        p = gemmi.Position(*(rng.random(3) * [st.cell.a, st.cell.b,
                                              st.cell.c]))
        if not ns.find_atoms(p, "\0", radius=6.0) and \
                all(p.dist(q) > 6.0 for q in found):
            found.append(p)
    sites[1:] = [(p.x, p.y, p.z) for p in found]
    for i, xyz in enumerate(sites):
        w = gemmi.Residue()
        w.name, w.het_flag, w.seqid = "HOH", "H", gemmi.SeqId(900 + i, " ")
        a = gemmi.Atom()
        a.name, a.element = "O", gemmi.Element("O")
        a.pos, a.occ, a.b_iso = gemmi.Position(*xyz), 1.0, 20.0
        w.add_atom(a)
        chain.add_residue(w)
    st[0].add_chain(chain)
    st.setup_entities()
    model = tmp_path / "in" / "with_waters.cif"
    st.make_mmcif_document().write_file(str(model))
    return model, st, sites


def _maps(st_model, path, density_at=(), seed=0, sign=1.0):
    """FWT/PHWT from `st_model`, and DELFWT/PHDELWT holding noise plus an
    oxygen at each position in `density_at`, negated where `sign` is
    negative."""
    def coeffs(grid):
        return gemmi.transform_map_to_f_phi(grid).prepare_asu_data(dmin=2.0)

    dc = gemmi.DensityCalculatorX()
    dc.d_min = 2.0
    dc.grid.setup_from(st_model)
    dc.put_model_density_on_grid(st_model[0])
    best = coeffs(dc.grid)
    diff_st = gemmi.Structure()
    diff_st.cell, diff_st.spacegroup_hm = st_model.cell, \
        st_model.spacegroup_hm
    m, ch = gemmi.Model("1"), gemmi.Chain("X")
    # With no planted site, one atom at occupancy zero, so the grid is
    # laid out the same way and carries noise alone.
    for i, (xyz, occ) in enumerate([(x, 1.0) for x in density_at]
                                   or [((0.0, 0.0, 0.0), 0.0)]):
        r = gemmi.Residue()
        r.name, r.seqid = "HOH", gemmi.SeqId(1 + i, " ")
        a = gemmi.Atom()
        a.name, a.element = "O", gemmi.Element("O")
        a.pos, a.occ, a.b_iso = gemmi.Position(*xyz), occ, 15.0
        r.add_atom(a)
        ch.add_residue(r)
    m.add_chain(ch)
    diff_st.add_model(m)
    dd = gemmi.DensityCalculatorX()
    dd.d_min = 2.0
    dd.grid.setup_from(st_model)
    dd.put_model_density_on_grid(diff_st[0])
    arr = np.array(dd.grid, copy=False)
    arr *= sign
    rng = np.random.default_rng(seed)
    arr += rng.normal(0.0, 1.0, arr.shape) * (
        0.08 * float(np.abs(arr).max()) if density_at else 0.05)
    diff = coeffs(dd.grid)
    # One reflection set for both: the best map's indices.
    dmap = {tuple(h): v for h, v in zip(diff.miller_array.tolist(),
                                        diff.value_array)}
    hkl = best.miller_array.astype(float)
    dv = np.array([dmap.get(tuple(h), 0j)
                   for h in best.miller_array.tolist()])
    mtz = gemmi.Mtz(with_base=True)
    mtz.spacegroup = st_model.find_spacegroup()
    mtz.set_cell_for_all(st_model.cell)
    mtz.add_dataset("maps")
    for lab, typ in (("FWT", "F"), ("PHWT", "P"), ("DELFWT", "F"),
                     ("PHDELWT", "P")):
        mtz.add_column(lab, typ)
    mtz.set_data(np.column_stack([
        hkl, np.abs(best.value_array), np.degrees(np.angle(best.value_array)),
        np.abs(dv), np.degrees(np.angle(dv))]).astype(np.float32))
    mtz.write_to_file(str(path))
    return path


def _without_waters(st, path):
    s = st.clone()
    for i in range(len(s[0]) - 1, -1, -1):
        if s[0][i].name == "W":
            s[0].remove_chain(s[0][i].name)
            break
    s.setup_entities()
    s.make_mmcif_document().write_file(str(path))
    return path


# ------------------------------------------------------------- operation

def test_the_report_flagged_rule_deletes_the_flagged_and_keeps_the_named(
        tmp_path):
    model, st, sites = _fixture(tmp_path)
    triage_only = review_waters(str(model), out_dir=str(tmp_path / "a"))
    # The clashing water is REVIEW under the triage (a clash and no
    # density evidence), so the default rule deletes nothing.
    assert triage_only["waters_removed"] == 0
    got = review_waters(str(model), out_dir=str(tmp_path / "b"),
                        removal_rule="report_flagged")
    assert got["waters_removed"] == 1
    (w,) = got["removed_waters"]
    assert w["where"] == "W/900" and w["grounds"] == ["clash_serious"]
    assert np.allclose(w["positions"][0], sites[0], atol=1e-3)
    kept = review_waters(str(model), out_dir=str(tmp_path / "c"),
                         removal_rule="report_flagged",
                         keep_residues=["W/900"])
    assert kept["waters_removed"] == 0 and kept["removed_waters"] == []
    assert kept["kept_by_the_caller"] == ["W/900"]
    with pytest.raises(ValueError):
        review_waters(str(model), removal_rule="anything")


# ------------------------------------------------------------- the judge

def test_an_occupied_site_is_kept_and_an_empty_one_is_not(tmp_path):
    model, st, sites = _fixture(tmp_path)
    out = _without_waters(st, tmp_path / "out.cif")
    st_out = gemmi.read_structure(str(out))
    maps = _maps(st_out, tmp_path / "omit.mtz", density_at=[sites[0]])
    removed = [{"where": "W/900", "positions": [list(sites[0])]},
               {"where": "W/901", "positions": [list(sites[1])]}]
    rec = D.vacated_water_sites(removed, str(out), str(maps))
    states = {a["where"]: a["state"] for a in rec["assessed"]}
    assert states == {"W/900": "occupied", "W/901": "unoccupied"}, rec
    assert rec["kept"] == ["W/900"] and rec["empty"] is False


def test_with_no_recomputed_map_nothing_counts_as_empty(tmp_path):
    model, st, sites = _fixture(tmp_path)
    removed = [{"where": "W/900", "positions": [list(sites[0])]}]
    rec = D.vacated_water_sites(removed, str(model), None)
    assert rec["kept"] == ["W/900"] and rec["empty"] is False
    assert rec["assessed"][0]["state"] == "not_assessed"


# ------------------------------------------------------------- the loop

def _brief(model, maps_path):
    def node(v):
        return {"status": "MEASURED", "value": v, "measured_by": "a test"}
    return {"model": {"path": str(model), "n_atoms": 0,
                      "spacegroup": "P 21 21 21", "chains": ["A", "W"]},
            "independent_quality": {"clashscore": node(4.2),
                                    "rotamer_outlier_percent": node(1.0)},
            "global_fit": {"recalculated": {
                "r_free": node(0.30),
                "r_work": {"status": "NOT MEASURED", "value": None,
                           "reason": "not needed by this test"},
                "map_coefficients": node(str(maps_path))}},
            "disordered_regions": {"do_not_fit": []},
            "n_not_measured": 0}


def _cycle(tmp_path, monkeypatch, plant, reflections=True):
    from depverdict.refine import paired
    model, st, sites = _fixture(tmp_path)
    (tmp_path / "in" / "maps").mkdir()
    st_out = gemmi.read_structure(str(_without_waters(
        st, tmp_path / "in" / "maps" / "shape.cif")))
    input_maps = _maps(st, tmp_path / "in" / "maps" / "input_maps.mtz")
    omit = _maps(st_out, tmp_path / "in" / "maps" / "omit.mtz",
                 density_at=[sites[0]] if plant else [])
    monkeypatch.setattr(D, "state_of", lambda m, **kw: _brief(
        m, input_maps if pathlib.Path(m) == model else omit))
    monkeypatch.setattr(paired, "free_set_interval", lambda *a, **k: {
        "interval": None, "by_definition": {},
        "undecided_because": "the stand-in states carry no free set"})
    decision = {"operation_id": "solvent.prune", "chosen_by": "a test",
                "because": "the vacated-site judge is exercised",
                "where": "", "kwargs": {"removal_rule": "report_flagged"}}
    # The state is a stand-in, so the reflection file is never read; its
    # presence is what tells the driver the cycle's map was recomputed
    # from the model it wrote.
    return D.iterate(str(model), decision, str(tmp_path / "run" / "cycle"),
                     maps=str(input_maps), secondary=False, iteration=1,
                     reflections=(str(input_maps) if reflections else None))


def test_without_reflections_no_site_is_assessed_and_nothing_is_kept(
        tmp_path, monkeypatch):
    """With no reflections the state carries the caller's map, computed
    with the waters modelled, so the deletion is not kept even where that
    map would read empty."""
    row = _cycle(tmp_path, monkeypatch, plant=False, reflections=False)
    assert row["outcome"] == D.ROLLED_BACK, (row["outcome"], row.get("why"))
    assert row["vacated_sites"]["not_assessed"] == ["W/900"]


def test_the_loop_rolls_back_a_deletion_whose_site_is_occupied(
        tmp_path, monkeypatch):
    row = _cycle(tmp_path, monkeypatch, plant=True)
    assert row["outcome"] == D.ROLLED_BACK, (row["outcome"], row.get("why"))
    assert row["vacated_sites"]["kept"] == ["W/900"]
    assert "occupied" in row["why"]
    # The next proposal keeps the water, so it is a different proposal.
    assert P.residues_held_at_their_site([row]) == ["W/900"]


def test_the_loop_goes_on_to_the_judge_when_the_site_is_empty(
        tmp_path, monkeypatch):
    row = _cycle(tmp_path, monkeypatch, plant=False)
    assert row["vacated_sites"]["empty"] is True, row["vacated_sites"]
    assert "occupied" not in str(row.get("why"))
    assert "verdict" in row, row.get("why")


def test_s11_asks_for_the_report_flagged_rule_and_carries_the_kept(
        monkeypatch):
    state = {"model": {"n_ordered_waters": {"status": "MEASURED",
                                            "value": 3}},
             "independent_quality": {"clashscore": {"status": "MEASURED",
                                                    "value": 4.2}},
             "maps_used": {"status": "MEASURED", "value": "m.mtz"}}
    rec = P._s11(state, {})
    assert rec["action"] == P.RECOMMEND, rec
    assert rec["kwargs"] == {"removal_rule": "report_flagged",
                             "remove_additives": True}
    monkeypatch.setattr(P, "decide", lambda s: {"recommended": [rec]})
    # The waters are proposed first, without the additives: a water and an
    # additive are judged in separate cycles (`SOLVENT_KINDS_JUDGED_APART`).
    first = P.decide_next(state, [])
    assert first["operation_id"] == "solvent.prune"
    assert "keep_residues" not in first["kwargs"]
    assert first["kwargs"]["remove_additives"] is False, first["kwargs"]
    rows = [{"decision": first, "vacated_sites": {"kept": ["W/900"]}}]
    again = P.decide_next(state, rows)
    assert again is not None and again["kwargs"]["keep_residues"] == ["W/900"]
    assert again["kwargs"]["remove_additives"] is False, again["kwargs"]
    # Once the waters have run, the additives are proposed on their own,
    # keeping every residue an earlier cycle found occupied. This arm
    # previously asserted that nothing followed, because one cycle removed
    # both kinds, so a guarded metric moved by one rolled back the other.
    rows = rows + [{"decision": again}]
    third = P.decide_next(state, rows)
    assert third is not None, rows
    assert third["kwargs"]["remove_waters"] is False, third["kwargs"]
    assert third["kwargs"]["remove_additives"] is True, third["kwargs"]
    assert third["kwargs"]["keep_residues"] == ["W/900"], third["kwargs"]
    # Once both have run, nothing new is proposed.
    assert P.decide_next(state, rows + [{"decision": third}]) is None


def test_a_refuted_water_with_density_at_its_vacated_site_is_kept(
        tmp_path, monkeypatch):
    """The same decision on any tree: the prune at its default rule. The
    input map refutes the solvent water W/901 below -3 sigma, so the
    triage condemns it; the map recomputed without it shows density at the
    site, so the deletion is not kept."""
    from depverdict.refine import paired
    model, st, sites = _fixture(tmp_path)
    (tmp_path / "in" / "maps").mkdir()
    st_out = gemmi.read_structure(str(_without_waters(
        st, tmp_path / "in" / "maps" / "shape.cif")))
    input_maps = _maps(st, tmp_path / "in" / "maps" / "input_maps.mtz",
                       density_at=[sites[1]], sign=-1.0)
    omit = _maps(st_out, tmp_path / "in" / "maps" / "omit.mtz",
                 density_at=[sites[1]])
    monkeypatch.setattr(D, "state_of", lambda m, **kw: _brief(
        m, input_maps if pathlib.Path(m) == model else omit))
    monkeypatch.setattr(paired, "free_set_interval", lambda *a, **k: {
        "interval": None, "by_definition": {},
        "undecided_because": "the stand-in states carry no free set"})
    decision = {"operation_id": "solvent.prune", "chosen_by": "a test",
                "because": "a refuted water", "where": "", "kwargs": {}}
    row = D.iterate(str(model), decision, str(tmp_path / "run" / "cycle"),
                    maps=str(input_maps), secondary=False, iteration=1,
                    reflections=str(input_maps))
    rec = __import__("json").loads(pathlib.Path(
        row["operation"]["record"]).read_text())
    removed = rec.get("result", rec).get("waters_removed")
    assert removed == 1, (row["outcome"], removed)
    assert row["outcome"] == D.ROLLED_BACK, (row["outcome"], row.get("why"))
    assert (row.get("vacated_sites") or {}).get("occupied") == ["W/901"]


def test_a_site_at_the_floor_is_occupied_whatever_the_null(tmp_path,
                                                           monkeypatch):
    """The null alone calls a site empty that reads at the floor; the floor
    keeps it."""
    from depverdict.diagnose import omit_site
    model, st, sites = _fixture(tmp_path)
    out = _without_waters(st, tmp_path / "out.cif")
    maps = _maps(gemmi.read_structure(str(out)), tmp_path / "omit.mtz")
    reading = {"value": D.VACATED_SITE_FLOOR_SIGMA}
    monkeypatch.setattr(omit_site, "assess_removal", lambda *a, **k: {
        "state": "unoccupied", "why": "planted",
        "observed_mean": reading["value"], "null_max": 9.0})
    removed = [{"where": "W/901", "positions": [list(sites[1])]}]
    rec = D.vacated_water_sites(removed, str(out), str(maps))
    assert rec["occupied"] == ["W/901"], rec
    reading["value"] = D.VACATED_SITE_FLOOR_SIGMA - 0.01
    rec = D.vacated_water_sites(removed, str(out), str(maps))
    assert rec["unoccupied"] == ["W/901"], rec


def test_a_map_computed_without_a_refinement_assesses_nothing(
        tmp_path, monkeypatch):
    """The state after the deletion carries a map computed without a
    refinement, the fallback where the zero-cycle refinement refused the
    model: no site is assessed on it and the deletion is not kept."""
    from depverdict.refine import paired
    model, st, sites = _fixture(tmp_path)
    (tmp_path / "in" / "maps").mkdir()
    st_out = gemmi.read_structure(str(_without_waters(
        st, tmp_path / "in" / "maps" / "shape.cif")))
    input_maps = _maps(st, tmp_path / "in" / "maps" / "input_maps.mtz")
    omit = _maps(st_out, tmp_path / "in" / "maps" / "omit.mtz")

    def stand_in(m, **kw):
        b = _brief(m, input_maps if pathlib.Path(m) == model else omit)
        if pathlib.Path(m) != model:
            b["global_fit"]["recalculated"]["map_coefficients"]["route"] = \
                "computed_without_refinement"
        return b
    monkeypatch.setattr(D, "state_of", stand_in)
    monkeypatch.setattr(paired, "free_set_interval", lambda *a, **k: {
        "interval": None, "by_definition": {},
        "undecided_because": "the stand-in states carry no free set"})
    decision = {"operation_id": "solvent.prune", "chosen_by": "a test",
                "because": "the map source", "where": "",
                "kwargs": {"removal_rule": "report_flagged"}}
    row = D.iterate(str(model), decision, str(tmp_path / "run" / "cycle"),
                    maps=str(input_maps), secondary=False, iteration=1,
                    reflections=str(input_maps))
    assert row["outcome"] == D.ROLLED_BACK, (row["outcome"], row.get("why"))
    assert row["vacated_sites"]["not_assessed"] == ["W/900"]


def test_an_occupied_site_raises_the_question_for_the_depositor():
    from depverdict.orchestrate import questions as Q
    rows = [{"vacated_sites": {"assessed": [
        {"where": "W/900", "state": "occupied", "grounds": ["clash_serious"]},
        {"where": "W/901", "state": "unoccupied", "grounds": []}]}}]
    ch = Q.occupied_water_sites_question(rows)
    assert ch is not None and "W/900" in " ".join(ch["why_asked"])
    assert "W/901" not in " ".join(ch["why_asked"])
    texts = [q.get("text") or q.get("error") for q in Q.for_run(
        "m.cif", None, rows, [], sites_assessment={"assessed": False})]
    assert not any(str(t).startswith("NotAChoice") for t in texts), texts
    assert any("W/900" in str(t) for t in texts), texts
    assert Q.occupied_water_sites_question([{"vacated_sites": {
        "assessed": [{"where": "W/1", "state": "unoccupied"}]}}]) is None
