# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""The decision loop adds no water to a model that is not under-watered;
the sites go to the depositor.

An addition to the model needs strong evidence at the site. Into a model
whose solvent is at the level its resolution supports, no policy branch
recommends the placement, whatever the unmodelled density. At the end of a
run the final map's lobes are classified by `place_waters.assess`, which
writes nothing, and those that satisfy a water picker's bars are put to the
depositor as a question. Placement into a model under-watered for its
resolution, under the strict rule, is controlled in
`test_under_watered_models_get_waters.py`.

Nothing here needs CCP4: the classification is replaced by its record.
"""
from __future__ import annotations

from depverdict.orchestrate import policy as P
from depverdict.orchestrate import questions as Q


def _state(n, res=1.8):
    return {"density": {"unmodelled_positive_density": {
        "n_lobes": {"status": "MEASURED", "value": n}}},
        "global_fit": {"header": {"resolution_A": {
            "status": "MEASURED", "value": res}},
            "recalculated": {"map_coefficients": {
                "status": "MEASURED", "value": "refined.mtz"}}}}


def test_no_branch_recommends_a_placement_on_any_amount_of_density():
    """A run input that is not under-watered, or whose solvent was not
    read, gets no placement whatever the density."""
    well = {"under_watered": False, "r_free_measured": True,
            "why": "0.5 per residue, at or above 0.1148"}
    for n in (1, 3, 40, 500):
        for sol in (None, well):
            st = _state(n)
            if sol is not None:
                st["inputs"] = {"solvent_of_the_run_input": sol}
            got = P._s15(st, {})
            assert got["action"] == P.NO_OPERATION, (n, got)
            assert got.get("operation") is None and \
                got.get("catalogue_id") is None, got
    # Only S15 names the placement, and only under the strict rule.
    import inspect
    src = inspect.getsource(P)
    assert src.count('operation="refine.place_waters"') == 1
    assert "UNDER_WATERED_RULE" in inspect.getsource(P._s15)


def _assessment(n_water, n_ion=0):
    site = {"position": [1.0, 2.0, 3.0], "peak_sigma": 4.1,
            "map_2fofc_sigma": 1.3,
            "nearest_modelled": {"chain": "A", "resnum": 12, "atom": "OG1"}}
    return {"assessed": True, "water_candidate": n_water,
            "ion_suspect": n_ion,
            "water_candidate_sites": [site] * n_water,
            "ion_suspect_sites": [site] * n_ion}


def test_candidate_sites_raise_the_question_and_none_raise_none():
    ch = Q.water_sites_question(_assessment(3))
    assert ch is not None
    assert "3" in " ".join(ch["why_asked"])
    assert "A/12 OG1" in " ".join(ch["why_asked"])
    assert {o["key"] for o in ch["options"]} == {"add_in_refinement",
                                                "leave"}
    assert Q.water_sites_question(_assessment(0)) is None
    # An assessment that did not run is not a site count of zero, and it
    # raises no question.
    assert Q.water_sites_question({"assessed": False,
                                   "why_not": "no map"}) is None
    assert Q.water_sites_question(None) is None


def test_metal_like_lobes_of_the_final_map_raise_the_ion_question():
    got = Q.ion_density_question([], _assessment(0, n_ion=2))
    assert got is not None
    assert "2" in " ".join(got["why_asked"])
    # Unassessed, nothing is claimed.
    assert Q.ion_density_question([], {"assessed": False}) is None


def test_the_assessment_says_why_it_did_not_run(monkeypatch, tmp_path):
    got = Q.water_sites(str(tmp_path / "m.cif"), None)
    assert got["assessed"] is False and "no map" in got["why_not"]

    from depverdict.refine import place_waters as pw

    def refuse(*a, **k):
        raise pw.MapNotCurrent("the map was computed from another model")
    monkeypatch.setattr(pw, "assess", refuse)
    got = Q.water_sites(str(tmp_path / "m.cif"), str(tmp_path / "m.mtz"))
    assert got["assessed"] is False
    assert "MapNotCurrent" in got["why_not"]


def test_the_assessment_carries_the_classified_sites(monkeypatch, tmp_path):
    from depverdict.refine import place_waters as pw
    cand = {"class": pw.CLASS_WATER_CANDIDATE, "position": [1, 2, 3],
            "peak_sigma": 5.0, "map_2fofc_sigma": 1.2,
            "nearest_modelled": {"chain": "B", "resnum": 7, "atom": "N"}}
    ion = {**cand, "class": pw.CLASS_ION_SUSPECT}
    monkeypatch.setattr(pw, "assess", lambda *a, **k: {
        "lobes_classified": 2,
        "counts_by_class": {pw.CLASS_WATER_CANDIDATE: 1,
                            pw.CLASS_ION_SUSPECT: 1},
        "candidates": [cand], "classified": [cand, ion]})
    got = Q.water_sites(str(tmp_path / "m.cif"), str(tmp_path / "m.mtz"))
    assert got["assessed"] is True
    assert got["water_candidate"] == 1 and got["ion_suspect"] == 1
    assert got["water_candidate_sites"][0]["peak_sigma"] == 5.0
    texts = [q["text"] for q in Q.for_run(
        str(tmp_path / "m.cif"), None, [], [], sites_assessment=got)
        if "text" in q]
    assert any("water" in t.lower() for t in texts), texts
