# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""A refusal names how far its reason reaches, and the loop acts on that.

`depverdict.refusal` declares five scopes. The driver turns a raise into an
outcome by its scope, not by the operation that raised:

  SITE          DECLINED_AT_SITE, listed in `sites_declined`; the run goes on
  ROUTE         ROUTE_CLOSED, the operation closed for the rest of the run
  RUN_EVIDENCE  ROUTE_CLOSED; the first refreshes the maps, the second
                closes every operation that reads the map
  ENVIRONMENT   OPERATION_FAILED, and the run stops on `environment_failed`
  UNDECLARED    OPERATION_FAILED, listed in `operations_failed`, the
                operation closed, and the run goes on

and the package's policy does not propose a closed operation again, so a
refusal that recurs at every site costs one cycle and never reaches the
driver's refused-decision limit.

A loop that ends the run on every raise outside a few named operations
fails the arms that assert the run continues past a raise, which is what
makes them controls.

The loop is stubbed (`tests/test_orchestrate_driver.py`'s harness). Nothing
here needs CCP4 or a network.
"""
from __future__ import annotations

import importlib.util
import pathlib

import pytest

from depverdict.orchestrate import driver, policy

HERE = pathlib.Path(__file__).resolve().parent


def _harness():
    spec = importlib.util.spec_from_file_location(
        "drv_scopes", HERE / "test_orchestrate_driver.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


class _Scoped(RuntimeError):
    def __init__(self, message, scope):
        super().__init__(message)
        self.scope = scope


def _run(tmp_path, monkeypatch, decisions, name="run"):
    H = _harness()
    H.patch(monkeypatch, resolved=H.stub_resolved(),
            states=[H.brief(H.SYNTH) for _ in range(8)])
    seq = list(decisions(H))
    asked = []

    def choose(state, rows):
        asked.append(len(rows))
        return seq.pop(0) if seq else None
    choose.stops_with = "routes_exhausted"
    choose.why = {"because": "the test's decisions are spent"}
    rec = driver.run(str(H.SYNTH), choose, str(tmp_path / name),
                     reflections="data.mtz", secondary=False,
                     r_free_interval=0.0030, phase_gate=False)
    return rec, asked


def _two(scope_or_exc):
    """A refusal, then an ordinary operation the run must still reach."""
    exc = (scope_or_exc if isinstance(scope_or_exc, BaseException)
           else _Scoped("refused for the test", scope_or_exc))
    return lambda H: [H.decision(operation_id="stub.first",
                                 kwargs={"raises": exc}),
                      H.decision(operation_id="stub.second")]


def test_the_vocabulary_and_its_order():
    from depverdict import refusal
    assert refusal.SCOPES == ("SITE", "ROUTE", "RUN_EVIDENCE",
                              "ENVIRONMENT", "UNDECLARED")
    assert refusal.widest(["SITE", "ROUTE"]) == "ROUTE"
    assert refusal.widest(["SITE", "UNDECLARED"]) == "UNDECLARED"
    assert refusal.widest(["UNDECLARED", "ENVIRONMENT"]) == "ENVIRONMENT"
    assert refusal.widest([]) == "UNDECLARED"
    assert refusal.scope_of(RuntimeError("x")) == "UNDECLARED"
    # Carried through `raise ... from`, and not through an exception that
    # merely happened while another was being handled.
    try:
        try:
            raise _Scoped("inner", "RUN_EVIDENCE")
        except RuntimeError as e:
            raise ValueError("wrapper") from e
    except ValueError as exc:
        assert refusal.scope_of(exc) == "RUN_EVIDENCE"
    try:
        try:
            raise _Scoped("inner", "RUN_EVIDENCE")
        except RuntimeError:
            raise ValueError("unrelated")
    except ValueError as exc:
        assert refusal.scope_of(exc) == "UNDECLARED"


def test_a_site_refusal_declines_the_site_and_the_run_goes_on(
        tmp_path, monkeypatch):
    rec, asked = _run(tmp_path, monkeypatch, _two("SITE"))
    assert rec["outcomes"] == ["DECLINED_AT_SITE", "ACCEPTED"], \
        rec["outcomes"]
    assert [d["operation_id"] for d in rec["sites_declined"]] == \
        ["stub.first"]
    assert rec["operations_failed"] == []
    assert rec["stop_reason"] == "routes_exhausted", rec["stop_reason"]


def test_a_route_refusal_closes_the_operation_and_the_run_goes_on(
        tmp_path, monkeypatch):
    rec, asked = _run(tmp_path, monkeypatch, _two("ROUTE"))
    assert rec["outcomes"] == ["ROUTE_CLOSED", "ACCEPTED"], rec["outcomes"]
    assert [c["closes"] for c in rec["routes_closed"]] == [["stub.first"]]
    assert rec["operations_failed"] == []


def test_an_undeclared_raise_is_a_failure_the_run_carries_past(
        tmp_path, monkeypatch):
    rec, asked = _run(tmp_path, monkeypatch,
                      _two(RuntimeError("nobody said how far this reaches")))
    assert rec["outcomes"] == ["OPERATION_FAILED", "ACCEPTED"], \
        rec["outcomes"]
    assert [f["operation_id"] for f in rec["operations_failed"]] == \
        ["stub.first"]
    assert rec["operations_failed"][0]["scope"] == "UNDECLARED"
    # Closed, so the package's policy will not propose it again.
    assert [c["closes"] for c in rec["routes_closed"]] == [["stub.first"]]
    assert rec["stop_reason"] == "routes_exhausted", rec["stop_reason"]


def test_an_environment_failure_stops_the_run(tmp_path, monkeypatch):
    rec, asked = _run(tmp_path, monkeypatch, _two("ENVIRONMENT"))
    assert rec["outcomes"] == ["OPERATION_FAILED"], rec["outcomes"]
    assert rec["stop_reason"] == "environment_failed", rec["stop_reason"]
    from depverdict import endtoend as E
    from depverdict.refine import cycle
    assert "environment_failed" in cycle.CRITERIA["stop_when"]
    assert E.STOP_MEANS["environment_failed"] == E.EXECUTION_FAILED


def test_the_run_evidence_is_refreshed_once_then_its_readers_are_closed(
        tmp_path, monkeypatch):
    rec, asked = _run(tmp_path, monkeypatch, lambda H: [
        H.decision(operation_id="stub.a",
                   kwargs={"raises": _Scoped("map refused", "RUN_EVIDENCE")}),
        H.decision(operation_id="stub.b",
                   kwargs={"raises": _Scoped("map refused", "RUN_EVIDENCE")}),
        H.decision(operation_id="stub.c")])
    assert rec["outcomes"] == ["ROUTE_CLOSED", "ROUTE_CLOSED", "ACCEPTED"], \
        rec["outcomes"]
    # The first refusal refreshes the maps and closes nothing, so the
    # operation could run again on the refreshed maps; the second closes
    # every operation that reads the map.
    second, = rec["routes_closed"]
    assert second["by"] == "stub.b", second
    readers = set(driver.map_reading_operations())
    assert readers and readers <= set(second["closes"]), second
    # A refusal of the run's evidence is a failure of the run, not a
    # decline: both are listed, so the run is completed with failures.
    assert [f["operation_id"] for f in rec["operations_failed"]] == \
        ["stub.a", "stub.b"], rec["operations_failed"]
    assert "real_space.torsion_refit" in readers
    assert "geometry.angle" in readers
    assert "refine.refmac" not in readers


def test_a_run_whose_last_row_closed_a_route_does_not_read_as_failed(
        tmp_path, monkeypatch):
    H = _harness()
    H.patch(monkeypatch, resolved=H.stub_resolved(),
            states=[H.brief(H.SYNTH) for _ in range(4)])
    seq = [H.decision(operation_id="stub.only",
                      kwargs={"raises": _Scoped("closed", "ROUTE")})]
    rec = driver.run(str(H.SYNTH), lambda s, h: seq.pop(0) if seq else None,
                     str(tmp_path / "run"), reflections="data.mtz",
                     secondary=False, r_free_interval=0.0030,
                     phase_gate=False)
    assert rec["outcomes"] == ["ROUTE_CLOSED"]
    assert rec["stop_reason"] == "declined_on_evidence", rec["stop_reason"]


def test_the_policy_does_not_propose_a_closed_operation():
    rows = [{"iteration": 3, "closes_operations": ["geometry.angle"],
             "why": "the zone engine cannot be given this model"}]
    closed = policy.closed_operations(rows)
    assert list(closed) == ["geometry.angle"]
    assert closed["geometry.angle"]["closed_by_iteration"] == 3
    assert policy.closed_operations([{"iteration": 1}]) == {}
    assert policy.closed_operations(None) == {}


def test_the_policy_skips_a_closed_recommendation(monkeypatch):
    """`decide_next` passes over a recommendation whose operation a
    history row closed, proposes the next one, and returns None rather
    than raising when only closed ones remain."""
    recs = [{"operation": "refine.refmac.run", "catalogue_id": "refine.refmac",
             "branch": "B1", "kwargs": {}, "where": None},
            {"operation": "refine.refmac.run", "catalogue_id": "refine.refmac",
             "branch": "B2", "kwargs": {"x": 1}, "where": None}]
    monkeypatch.setattr(policy, "decide",
                        lambda state: {"recommended": list(recs)})
    closed_row = {"iteration": 1, "decision": {
        "operation_id": "refine.refmac", "proposal_key": "k-other"},
        "closes_operations": ["refine.refmac"], "why": "test"}
    assert policy.decide_next({}, [closed_row]) is None
    got = policy.decide_next({}, [])
    assert got is not None and got["operation_id"] == "refine.refmac"


def test_an_absent_tool_is_scoped_by_what_needs_it():
    """A tool the whole loop needs stops the run; a tool one route needs
    closes that route; a full disk or a refused permission stops it."""
    import errno
    from depverdict import ccp4, phenix, refusal
    from depverdict.geometry import coot_rsr
    from depverdict.ligand import ccd, restraints
    from depverdict.refine import refmac
    from depverdict.validate import molprobity
    for cls in (refmac.RefmacNotFound, ccp4.Ccp4NotEnterable,
                molprobity.MolprobityUnavailable,
                coot_rsr.MiniRsrUnavailable):
        assert refusal.scope_of(cls("absent")) == "ENVIRONMENT", cls
    for cls in (phenix.PhenixNotFound, restraints.AceDRGNotFound,
                ccd.CCDNotFound):
        assert refusal.scope_of(cls("absent")) == "ROUTE", cls
    full = OSError(errno.ENOSPC, "No space left on device")
    assert refusal.scope_of(full) == "ENVIRONMENT"
    assert refusal.scope_of(OSError(errno.ENOENT, "missing")) == "UNDECLARED"
