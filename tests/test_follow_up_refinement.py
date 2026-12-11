# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""One whole-model refinement after the last kept hand correction.

A hand correction refines coordinates only, so the atoms it moved keep the
displacement parameters the model gave them at the wrong hand. Once a run
has kept a hand correction and none is left to propose, the policy proposes
the whole-model refinement once more (`policy.follow_up_refinement`), judged
by the ordinary rule for a refinement, on a route that the phases running
hand corrections admit on the whole model.

The policy arms replace `policy.decide` with a recommendation list built
here, so they need no state record. The loop arm drives `driver.run` with
the phase gate on, through the stub harness of
`tests/test_orchestrate_driver.py`.
"""
from __future__ import annotations

import copy
import importlib.util
import json
import pathlib

import pytest

from depverdict.orchestrate import driver, phases, policy
from depverdict.refine import composition, cycle

HERE = pathlib.Path(__file__).resolve().parent

S12 = policy.FOLLOW_UP_OF_BRANCH if hasattr(
    policy, "FOLLOW_UP_OF_BRANCH") else (
    "S12_refine_first_when_the_displacement_model_can_be_reproduced")


def _s12():
    return {"branch": S12, "action": "RECOMMEND", "where": "",
            "because": "R-free is measured", "fired_on": ["a test"],
            "operation": "refine.refmac", "catalogue_id": "refine.refmac",
            "route": "baseline_refinement", "rank_within_route": None,
            "kwargs": {"hold_ligands": True}}


def _s18(where="A/1"):
    c, n = where.split("/")
    return {"branch": "S18_a_test", "action": "RECOMMEND", "where": where,
            "because": "the CA reads D", "fired_on": ["a test"],
            "operation": "protein.fix_ca_hand",
            "catalogue_id": "protein.fix_ca_hand", "route": "ca_hand",
            "rank_within_route": None,
            "kwargs": {"chain": c, "seqid": int(n)}}


def _row(rec, outcome, iteration):
    return {"iteration": iteration, "outcome": outcome,
            "decision": {"operation_id": rec["catalogue_id"],
                         "where": rec["where"] or None,
                         "route": rec["route"],
                         "proposal_key": policy.proposal_key(
                             rec["catalogue_id"], rec["where"],
                             rec["kwargs"])}}


def _decide(monkeypatch, recs):
    monkeypatch.setattr(policy, "decide",
                        lambda state: {"recommended": copy.deepcopy(recs)})


def test_after_the_last_kept_hand_correction_the_refinement_is_proposed(
        monkeypatch):
    """The first phase's refinement and a kept C-alpha correction are in
    the log; nothing else is recommended. The refinement is proposed once
    more, on its own route and with its own identity."""
    _decide(monkeypatch, [_s12(), _s18()])
    rows = [_row(_s12(), driver.ACCEPTED, 1),
            _row(_s18(), driver.ACCEPTED, 2)]
    got = policy.decide_next({}, rows)
    assert got is not None, "nothing proposed after the kept correction"
    assert got["operation_id"] == "refine.refmac"
    assert got["route"] == "follow_up_refinement"
    assert got["kwargs"] == {"hold_ligands": True}
    assert got["proposal_key"] != rows[0]["decision"]["proposal_key"]
    assert "protein.fix_ca_hand at A/1" in got["because"]


def test_it_is_proposed_once(monkeypatch):
    """Once per run: a hand correction kept after the follow-up ran (its
    site recommended only later) does not bring a second one."""
    _decide(monkeypatch, [_s12(), _s18()])
    rows = [_row(_s12(), driver.ACCEPTED, 1),
            _row(_s18(), driver.ACCEPTED, 2)]
    first = policy.decide_next({}, rows)
    rows.append({"iteration": 3, "outcome": driver.ROLLED_BACK,
                 "decision": {"operation_id": "refine.refmac",
                              "where": None, "route": first["route"],
                              "proposal_key": first["proposal_key"]}})
    assert policy.decide_next({}, rows) is None
    _decide(monkeypatch, [_s12(), _s18(), _s18("A/7")])
    rows.append(_row(_s18("A/7"), driver.ACCEPTED, 4))
    assert policy.decide_next({}, rows) is None


def test_it_waits_while_a_hand_correction_is_left_to_propose(monkeypatch):
    _decide(monkeypatch, [_s12(), _s18("A/1"), _s18("A/7")])
    rows = [_row(_s12(), driver.ACCEPTED, 1),
            _row(_s18("A/1"), driver.ACCEPTED, 2)]
    got = policy.decide_next({}, rows)
    assert got["operation_id"] == "protein.fix_ca_hand" \
        and got["where"] == "A/7", got


@pytest.mark.parametrize("outcome", [driver.ROLLED_BACK, driver.NOT_JUDGED])
def test_no_kept_hand_correction_proposes_nothing_further(monkeypatch,
                                                          outcome):
    _decide(monkeypatch, [_s12(), _s18()])
    rows = [_row(_s12(), driver.ACCEPTED, 1), _row(_s18(), outcome, 2)]
    assert policy.decide_next({}, rows) is None


def test_where_the_refinement_is_ruled_out_none_is_proposed(monkeypatch):
    """The follow-up repeats the first phase's recommendation; where that
    branch does not recommend a refinement on the current state, its
    reason stands."""
    _decide(monkeypatch, [_s18()])
    rows = [_row(_s12(), driver.ACCEPTED, 1),
            _row(_s18(), driver.ACCEPTED, 2)]
    assert policy.decide_next({}, rows) is None


@pytest.mark.parametrize("phase,admitted", [
    ("refine", False), ("non_negotiable", True),
    ("protein_discretionary", True), ("ligand", True), ("solvent", False)])
def test_the_phases_that_run_hand_corrections_admit_it(phase, admitted):
    d = {"operation_id": "refine.refmac", "where": None,
         "route": "follow_up_refinement", "kwargs": {"hold_ligands": True}}
    model = str(HERE / "synthetic" / "synthetic.cif")
    if not pathlib.Path(model).is_file():
        pytest.skip("NOT RUN, not a pass: the synthetic fixture has not "
                    "been generated")
    v = phases.gate(d, model=model, phase_name=phase)
    assert v["admitted"] is admitted, v


# ------------------------------------------------------ through the loop

def _H():
    spec = importlib.util.spec_from_file_location(
        "test_orchestrate_driver", HERE / "test_orchestrate_driver.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_the_loop_runs_the_follow_up_after_a_kept_hand_correction(
        tmp_path, monkeypatch):
    """`driver.run` with the phase gate on and the policy deciding: the
    first phase's refinement, a kept C-alpha correction, then the follow-up
    refinement, judged as a refinement."""
    H = _H()
    if not H.SYNTH.is_file():
        pytest.skip("NOT RUN, not a pass: the synthetic fixture has not "
                    "been generated")

    def hand(**kw):
        kw.pop("residue_index", None)
        rec = H.stub_call(residue_index=1, **kw)
        rec["corrects_toward"] = [{"chain": "A", "seqid": 1,
                                   "kind": "residue"}]
        rec["moved_atoms"] = {"chain": "A", "seqid": 1, "icode": "",
                              "atoms": ["CB"]}
        twin = pathlib.Path(kw["out_dir"]) / "paired_baseline" / "t.cif"
        H.write_moved(kw["model"], twin, shift=0.0)
        rec["paired_baseline"] = {"ran": True, "xyzout": str(twin),
                                  "same_keywords": True}
        return rec

    opt = {"hold_ligands": False, "chain": None, "seqid": None,
           "mtz": None}
    by_id = {
        "refine.refmac": H.stub_resolved(optional=opt,
                                         op_id="refine.refmac"),
        "protein.fix_ca_hand": copy.deepcopy(
            H.stub_resolved(fn=hand, optional=opt,
                            op_id="protein.fix_ca_hand"))}
    by_id["refine.refmac"]["record"]["claim"] = "refinement"
    by_id["protein.fix_ca_hand"]["record"]["claim"] = "declared_composition"
    monkeypatch.setattr(driver, "resolve", lambda oid: by_id[oid])
    H.patch(monkeypatch, states=[])
    monkeypatch.setattr(composition, "agreement",
                        lambda model, s: {"agrees": True, "summary": "stub"})
    # The stub refinement moves atoms without regard to geometry, and the
    # subject here is the loop's sequence. The standard-geometry count a
    # refinement is also judged on (criteria version 13) stands in,
    # unchanged; it has its own controls in
    # tests/test_refinement_restraints_and_gate.py.
    monkeypatch.setattr(driver, "standard_geometry_of", lambda p, w: {
        "counted": True, "n": 0, "by_kind": {}, "rows": []})
    for fn in ("clashing_pairs", "rotamer_outliers", "molprobity_clashes",
               "ramachandran_outliers"):
        # MolProbity's contact list is recorded, empty: the local contact
        # check counts none on either model and decides nothing here.
        monkeypatch.setattr(cycle, fn, lambda model, copy=None: {
            "n": 3, "rows_unparsed": 0, "pairs": []})
    _decide(monkeypatch, [_s12(), _s18()])
    summary = driver.run(str(H.SYNTH), policy.chooser(),
                         str(tmp_path / "run"), reflections="data.mtz",
                         secondary=True, r_free_interval=0.0030)
    rows = [json.loads(x) for x in (tmp_path / "run" / "decision_log.jsonl")
            .read_text().splitlines() if x.strip()]
    seen = [(r["decision"]["operation_id"], r["decision"].get("route"),
             r["outcome"]) for r in rows]
    assert seen == [
        ("refine.refmac", "baseline_refinement", driver.ACCEPTED),
        ("protein.fix_ca_hand", "ca_hand", driver.ACCEPTED),
        ("refine.refmac", "follow_up_refinement", driver.ACCEPTED)], (
        seen, summary.get("stop_reason"), summary.get("stop_detail"))
    v = rows[2]["verdict"]
    assert v["judged_as"].startswith("a refinement"), v["judged_as"]
    # It moves the first refinement's set by construction and is not read
    # as oscillation.
    assert summary.get("stop_reason") != "oscillating", summary
