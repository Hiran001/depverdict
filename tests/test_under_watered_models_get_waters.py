# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""The decision loop places waters into a model under-watered for its
resolution, under the strict rule, and into no other model.

What each arm establishes:

  * **The criterion.** `place_waters.under_watered` reads waters per
    polymer residue against its resolution bin: a model with no water at
    1.9 A is under-watered, a model at its bin's median is not, a model
    beyond the picker's 2.8 A limit gets no verdict.
  * **The branch.** S15 recommends `refine.place_waters` under
    `UNDER_WATERED_RULE` only where the run input is under-watered AND its
    R-free was measured (the bar on R-free against the run's input decides
    the cycle); otherwise NO_OPERATION.
  * **The driver** writes the run input's reading into every state the
    chooser reads, from the state of the model the run started from.
  * **Rounds.** A kept round is followed by the next; a round not kept ends
    placement; so does `WATER_PLACEMENT_ROUNDS_MAX`. Sites a kept cycle
    emptied are passed on as sites to avoid.
  * **The interpolated peak** lands on the density's maximum, not on the
    nearest grid point.
  * **The next map.** Under the rule, a placed water that loses its density
    in the map recomputed from the model carrying it is removed and the set
    re-checked; a set that is all kept is written whole; with no reflection
    file the rule refuses rather than skipping the check.

No CCP4 is needed: the map of the next-map check is a planted one handed to
the operation in place of the zero-cycle refinement's.
"""
from __future__ import annotations

import gemmi
import numpy as np
import pytest

import pathlib as _pathlib
import sys as _sys

# The helpers are imported from sibling test files, so the tests directory
# and the repository root are put on the path whatever runs this file.
_HERE = _pathlib.Path(__file__).resolve().parent
_sys.path.insert(0, str(_HERE.parent))
_sys.path.insert(0, str(_HERE))

from depverdict.orchestrate import driver, policy as P
from depverdict.refine import place_waters as pw

from test_orchestrate_driver import SYNTH, brief, loop
from test_place_waters import MODEL, planted_assessment, structure


# ------------------------------------------------------------- criterion

def test_the_criterion_reads_waters_per_residue_against_the_bin():
    assert pw.under_watered(0, 300, 1.9)["under_watered"] is True
    # The bin's median is well watered.
    med = pw.UNDER_WATERED_BIN_MEDIANS[2]
    got = pw.under_watered(int(med * 300) + 1, 300, 1.9)
    assert got["under_watered"] is False, got
    assert got["bin_A"] == [1.8, 2.1] and got["bin_median"] == med
    # Just below and just above a quarter of the median.
    th = pw.UNDER_WATERED_FRACTION * med
    assert pw.under_watered(int(th * 1000) - 1, 1000, 2.0)["under_watered"]
    assert not pw.under_watered(int(th * 1000) + 1, 1000,
                                2.0)["under_watered"]
    # No verdict where none can be read.
    assert pw.under_watered(0, 300, 2.9)["under_watered"] is None
    assert pw.under_watered(0, 0, 1.9)["under_watered"] is None
    assert pw.under_watered(0, 300, None)["under_watered"] is None


# ---------------------------------------------------------------- branch

def _state(n=40, res=1.9, sol=None):
    st = {"density": {"unmodelled_positive_density": {
        "n_lobes": {"status": "MEASURED", "value": n}}},
        "global_fit": {"header": {"resolution_A": {
            "status": "MEASURED", "value": res}},
            "recalculated": {"map_coefficients": {
                "status": "MEASURED", "value": "refined.mtz"}}}}
    if sol is not None:
        st["inputs"] = {"solvent_of_the_run_input": sol}
    return st


def _sol(under, rfree=True):
    # Written out rather than built by `under_watered`, so the branch is
    # exercised on the reading alone.
    return {"under_watered": under, "r_free_measured": rfree,
            "waters": 0 if under else 200, "polymer_residues": 300,
            "resolution_A": 1.9,
            "why": "0 water(s) over 300 polymer residue(s)" if under else
                   "200 water(s) over 300 polymer residue(s)"}


def test_an_under_watered_input_with_r_free_gets_the_strict_placement():
    got = P._s15(_state(sol=_sol(True)), {})
    assert got["action"] == P.RECOMMEND, got
    assert got["catalogue_id"] == "refine.place_waters"
    assert got["kwargs"] == {"rule": "under_watered_model"}, got
    assert getattr(pw, "UNDER_WATERED_RULE", None) == "under_watered_model"


def test_no_placement_without_the_verdict_or_without_r_free():
    for st in (_state(sol=_sol(False)), _state(sol=_sol(True, rfree=False)),
               _state(sol=None), _state(res=2.9, sol=_sol(True))):
        got = P._s15(st, {})
        assert got["action"] == P.NO_OPERATION, got
        assert got.get("catalogue_id") is None, got


def test_the_driver_gives_the_chooser_the_run_input_reading(tmp_path,
                                                            monkeypatch):
    seen = []

    def b(waters):
        x = brief(SYNTH)
        x["what_is_modelled"] = {
            "waters": {"status": "MEASURED", "value": waters},
            "polymer_residues": {"status": "MEASURED", "value": 300}}
        x["global_fit"]["header"] = {"resolution_A": {
            "status": "MEASURED", "value": 1.9}}
        return x
    # The input carries no water; the state measured later carries many.
    # The reading is the input's, so it does not change.
    states = [b(0), b(250), b(250)]
    from test_orchestrate_driver import patch, stub_resolved
    patch(monkeypatch, resolved=stub_resolved(), states=states)
    from test_orchestrate_driver import decision
    seq = [decision(kwargs={"residue_index": 1})]

    def choose(state, history):
        seen.append((state.get("inputs") or {}).get(
            "solvent_of_the_run_input"))
        return seq.pop(0) if seq else None
    driver.run(str(SYNTH), choose, str(tmp_path / "run"),
               reflections="data.mtz", secondary=False,
               r_free_interval=0.0030)
    assert len(seen) == 2, seen
    for s in seen:
        assert s is not None, "the chooser was not given the reading"
        assert s["under_watered"] is True, s
        assert s["waters"] == 0 and s["polymer_residues"] == 300
        assert s["r_free_measured"] is True


# ---------------------------------------------------------------- rounds

def _row(outcome, rule=True, vac=None):
    r = {"decision": {"operation_id": "refine.place_waters",
                      "kwargs_given": ({"rule": pw.UNDER_WATERED_RULE}
                                       if rule else {})},
         "outcome": outcome}
    if vac is not None:
        r = {"decision": {"operation_id": "solvent.prune",
                          "kwargs_given": {}}, "outcome": outcome,
             "vacated_sites": vac}
    return r


def test_a_kept_round_is_followed_and_a_refused_round_ends_placement():
    assert P.water_placement_rounds([])["next"] == 1
    assert P.water_placement_rounds([_row("ACCEPTED")])["next"] == 2
    got = P.water_placement_rounds([_row("ACCEPTED"), _row("ROLLED_BACK")])
    assert got["next"] is None and "ROLLED_BACK" in got["stop"]
    got = P.water_placement_rounds(
        [_row("ACCEPTED")] * P.WATER_PLACEMENT_ROUNDS_MAX)
    assert got["next"] is None and "rounds" in got["stop"]
    # A placement made with no rule (a direct call) is not a round.
    assert P.water_placement_rounds([_row("ACCEPTED", rule=False)])[
        "next"] == 1


def test_sites_a_kept_deletion_emptied_are_avoided():
    vac = {"assessed": [
        {"where": "W/1", "state": "unoccupied", "positions": [[1, 2, 3]]},
        {"where": "W/2", "state": "occupied", "positions": [[4, 5, 6]]}]}
    assert P.emptied_water_sites([_row("ACCEPTED", vac=vac)]) == [[1, 2, 3]]
    # A rolled-back deletion put the water back, so nothing is avoided.
    assert P.emptied_water_sites([_row("ROLLED_BACK", vac=vac)]) == []


# ---------------------------------------------------- interpolated peak

def test_the_interpolated_peak_is_on_the_maximum_not_the_grid_point():
    g = gemmi.FloatGrid(30, 30, 30)
    g.set_unit_cell(gemmi.UnitCell(30, 30, 30, 90, 90, 90))
    g.spacegroup = gemmi.SpaceGroup("P1")
    a = np.array(g, copy=False)
    c = np.array([10.37, 12.21, 9.83])
    idx = np.indices(a.shape).reshape(3, -1).T
    d = idx - c
    a[...] = np.exp(-(d * d).sum(1) / (2 * 1.2 ** 2)).reshape(a.shape)
    grid_peak = gemmi.Position(10, 12, 10)
    q, v, shift = pw.interpolated_peak(g, grid_peak)
    true = gemmi.Position(*c)
    assert grid_peak.dist(true) > 0.4
    assert q.dist(true) < 0.1, (q, q.dist(true))
    assert shift <= max(g.spacing) + 1e-9


def test_a_peak_beside_non_positive_values_is_still_interpolated():
    """A difference-map peak whose neighbour along an axis is zero or
    negative takes the parabola through the values themselves on that axis
    (no logarithm exists), and the others keep the Gaussian fit."""
    g = gemmi.FloatGrid(20, 20, 20)
    g.set_unit_cell(gemmi.UnitCell(20, 20, 20, 90, 90, 90))
    g.spacegroup = gemmi.SpaceGroup("P1")
    a = np.array(g, copy=False)
    a[...] = -0.5
    a[10, 10, 10] = 4.0
    a[11, 10, 10] = 2.0          # x: the peak leans to +x
    a[9, 10, 10] = -0.2          # and the other side is negative
    a[10, 9, 10] = a[10, 11, 10] = 1.0
    a[10, 10, 9] = a[10, 10, 11] = 1.0
    q, v, shift = pw.interpolated_peak(g, gemmi.Position(10, 10, 10))
    assert q.x > 10.0 and abs(q.y - 10.0) < 1e-6 and abs(q.z - 10.0) < 1e-6
    assert shift <= max(g.spacing)


# --------------------------------------------------------- the next map

class _Maps:
    """A planted map for the next-map check: low density at the positions
    listed in `bad`, ordinary density elsewhere."""
    bad: list = []

    def __init__(self, path, *a, **k):
        self.path = path

    def assert_matches_model(self, st, *a, **k):
        return {"planted": True}

    def at(self, pos):
        for b in self.bad:
            if pos.dist(gemmi.Position(*b)) < 0.05:
                return 0.4, -4.2
        return 2.1, 0.3


def _plant(monkeypatch, bad):
    _Maps.bad = list(bad)
    calls = []

    def fit(model, mtz, work_dir=None, observation=None, libin=None, **k):
        calls.append(model)
        return {"map_coefficients": {"status": "MEASURED",
                                     "value": "planted.mtz"},
                "r_free": {"status": "MEASURED", "value": 0.25}}
    monkeypatch.setattr(pw._state, "recalculated_fit", fit)
    monkeypatch.setattr(pw._density, "Maps", _Maps)
    return calls


def _strict_assessment(n):
    a = planted_assessment(structure(), n=n)
    a["rule"] = pw.rule_record(pw.UNDER_WATERED_RULE)
    return a


def test_a_water_that_loses_its_density_in_the_next_map_is_removed(
        tmp_path, monkeypatch):
    a = _strict_assessment(3)
    bad = a["candidates"][1]["position"]
    calls = _plant(monkeypatch, [bad])
    rec = pw.place(str(MODEL), str(MODEL), str(tmp_path / "out"),
                   assessment=a, gate=False, prune_clashing=False,
                   rule=pw.UNDER_WATERED_RULE, mtz="data.mtz")
    assert rec["waters_placed"] == 2, rec["next_map"]
    nm = rec["next_map"]
    assert [r["lost_density"] for r in nm["rounds"]] == [1, 0]
    assert len(nm["removed"]) == 1
    assert nm["removed"][0]["position"] == bad
    assert all(r["keeps_density"] for r in nm["final"])
    assert len(calls) == 2
    st = gemmi.read_structure(rec["output"])
    placed = [r for ch in st[0] for r in ch if r.name == "HOH"]
    assert len(placed) == rec["waters_after"]
    assert not any(gemmi.Position(*bad).dist(r[0].pos) < 0.05
                   for r in placed)


def test_a_set_that_keeps_its_density_is_written_whole(tmp_path,
                                                       monkeypatch):
    a = _strict_assessment(3)
    _plant(monkeypatch, [])
    rec = pw.place(str(MODEL), str(MODEL), str(tmp_path / "out"),
                   assessment=a, gate=False, prune_clashing=False,
                   rule=pw.UNDER_WATERED_RULE, mtz="data.mtz")
    assert rec["waters_placed"] == 3
    assert [r["lost_density"] for r in rec["next_map"]["rounds"]] == [0]
    assert rec["rule"]["name"] == pw.UNDER_WATERED_RULE


def test_every_water_losing_density_writes_nothing(tmp_path, monkeypatch):
    a = _strict_assessment(2)
    _plant(monkeypatch, [c["position"] for c in a["candidates"]])
    with pytest.raises(pw.NothingToPlace):
        pw.place(str(MODEL), str(MODEL), str(tmp_path / "out"),
                 assessment=a, gate=False, prune_clashing=False,
                 rule=pw.UNDER_WATERED_RULE, mtz="data.mtz")
    assert not list((tmp_path / "out").glob("*_waters.cif"))


def test_the_rule_without_reflections_refuses_rather_than_skipping(
        tmp_path):
    with pytest.raises(pw.NextMapUnavailable) as e:
        pw.place(str(MODEL), str(MODEL), str(tmp_path / "out"),
                 assessment=_strict_assessment(1), gate=False,
                 prune_clashing=False, rule=pw.UNDER_WATERED_RULE)
    assert e.value.scope == "ROUTE"


def test_an_assessment_not_made_under_the_rule_is_refused(tmp_path):
    with pytest.raises(pw.PlacementError) as e:
        pw.place(str(MODEL), str(MODEL), str(tmp_path / "out"),
                 assessment=planted_assessment(structure(), n=1),
                 gate=False, prune_clashing=False,
                 rule=pw.UNDER_WATERED_RULE, mtz="data.mtz")
    assert "was not made under it" in str(e.value)
