# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""Ordered waters are placed last, and Coot is not a loop route.

On nothing: a state that did not measure unmodelled density proposes
nothing; one that measured none says there is no site.
"""
from __future__ import annotations

from depverdict.orchestrate import phases, policy as P


def _state(n):
    return {"density": {"unmodelled_positive_density": {
        "n_lobes": {"status": "MEASURED", "value": n}}}}


def test_unmodelled_density_proposes_placement_in_the_solvent_phase():
    got = P._s15(_state(114), {})
    assert got["action"] == P.RECOMMEND
    assert got["operation"] == "refine.place_waters"
    assert got["route"] == "place_waters"
    assert phases.admits("solvent", "solvent", "place_waters")
    assert not phases.admits("protein_discretionary", "solvent",
                             "place_waters")


def test_no_lobe_is_no_site_and_unmeasured_is_silent():
    assert P._s15(_state(0), {})["action"] == P.NO_OPERATION
    assert P._s15({}, {}) is None


def test_the_route_of_the_operation_is_declared():
    assert P.ROUTE_OF_OPERATION.get("refine.place_waters") == "place_waters"


def test_coot_is_not_admitted_by_any_phase():
    assert all("coot_rsr" not in p.routes for p in phases.PHASES)


def test_no_placement_is_proposed_past_the_resolution_limit():
    from depverdict.refine import place_waters as pw
    low = _state(114)
    low["global_fit"] = {"header": {"resolution_A": {
        "status": "MEASURED", "value": pw.LOW_RESOLUTION_LIMIT_A + 0.19}}}
    got = P._s15(low, {})
    assert got["action"] == P.NO_OPERATION, got
    high = _state(114)
    high["global_fit"] = {"header": {"resolution_A": {
        "status": "MEASURED", "value": 2.0}}}
    assert P._s15(high, {})["action"] == P.RECOMMEND


def test_no_placement_is_proposed_on_a_map_computed_without_refinement():
    fallback = _state(114)
    fallback["global_fit"] = {"recalculated": {"map_coefficients": {
        "status": "MEASURED", "value": "computed_maps.mtz",
        "route": "computed_without_refinement",
        "note": "COMPUTED WITHOUT A REFINEMENT"}}}
    got = P._s15(fallback, {})
    assert got["action"] == P.NO_OPERATION, got
    refined = _state(114)
    refined["global_fit"] = {"recalculated": {"map_coefficients": {
        "status": "MEASURED", "value": "refined.mtz"}}}
    assert P._s15(refined, {})["action"] == P.RECOMMEND
