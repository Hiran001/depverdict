# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""The end of the package's own policy is one stop, read one way everywhere.

`routes_exhausted` is the stop for the package's policy proposing nothing
further, and it is a completed run. A chooser declares it through its
`stops_with` attribute, which `policy.chooser()` sets. An accepted last
cycle and a last cycle that wrote nothing then end on the same stop and
the same execution state. `caller_stopped` stays the stop for a caller
that decides for itself.

`--improve` and the end-to-end chain take their exit status from one
table: for every registered stop reason, and for one nobody registered,
`depverdict --improve` exits as the chain does for an unchanged model, and
the `improve` tool prints the same execution state and exit status.

The loop is stubbed: the driver arms use the stub operation of
`tests/test_orchestrate_driver.py`, and the transport arms replace
`driver.run` with a function returning a run record. Nothing here needs
CCP4 or a network.

Not established: that the policy proposes the right operations. The
controls establish how its end is named and reported.
"""
from __future__ import annotations

import contextlib
import importlib.util
import io
import json
import pathlib
import re

import pytest

from depverdict import endtoend as E
from depverdict.orchestrate import driver, policy
from depverdict.refine import cycle

HERE = pathlib.Path(__file__).resolve().parent


def _harness():
    spec = importlib.util.spec_from_file_location(
        "drv", HERE / "test_orchestrate_driver.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def _status(rec: dict) -> dict:
    loop = {"ran": True, "stop_reason": rec["stop_reason"],
            "cycles_run": rec.get("cycles_run", 0),
            "cycles_accepted": rec.get("cycles_accepted", 0),
            "model_changed": rec.get("model_changed"),
            "operations_failed": rec.get("operations_failed")}
    return E._with_status({
        "local_loop": loop,
        "verdict": E.STOP_MEANS.get(rec["stop_reason"],
                                    E.EXECUTION_FAILED)})


def _declared(seq):
    """A chooser that declares the policy's end, as `policy.chooser()`
    does, without the policy's own decisions."""
    def choose(state, rows):
        return seq.pop(0) if seq else None
    choose.stops_with = "routes_exhausted"
    choose.why = {"because": "every recommendation was already run"}
    return choose


def _drive(tmp_path, monkeypatch, decisions, *, declared=True, name="run"):
    H = _harness()
    H.patch(monkeypatch, resolved=H.stub_resolved(),
            states=[H.brief(H.SYNTH) for _ in range(6)])
    seq = list(decisions(H))
    choose = _declared(seq) if declared else (
        lambda s, h: seq.pop(0) if seq else None)
    return driver.run(str(H.SYNTH), choose, str(tmp_path / name),
                      reflections="data.mtz", secondary=False,
                      r_free_interval=0.0030, phase_gate=False)


def test_the_policy_end_is_one_stop_whatever_the_last_cycle_did(
        tmp_path, monkeypatch):
    accepted = _drive(tmp_path, monkeypatch,
                      lambda H: [H.decision()], name="a")
    nowrite = _drive(tmp_path, monkeypatch,
                     lambda H: [H.decision(kwargs={"write": False})],
                     name="b")
    assert accepted["outcomes"] == ["ACCEPTED"], accepted["outcomes"]
    assert nowrite["outcomes"] == ["NO_WRITE"], nowrite["outcomes"]
    assert accepted["stop_reason"] == nowrite["stop_reason"] == \
        "routes_exhausted", (accepted["stop_reason"],
                             nowrite["stop_reason"])
    a, b = _status(accepted), _status(nowrite)
    assert a["execution"] == b["execution"] == "completed", (a, b)
    assert a["exit"] == b["exit"] == 0, (a["exit"], b["exit"])
    # What the last route said is kept beside the stop.
    assert nowrite["last_route_made_no_progress"]["reason"] == \
        "converged", nowrite["last_route_made_no_progress"]
    assert accepted["last_route_made_no_progress"] is None
    assert "every recommendation was already run" in \
        accepted["stop_detail"], accepted["stop_detail"]


def test_a_failed_refinement_before_the_end_is_completed_with_failures(
        tmp_path, monkeypatch):
    """The policy's end after a refinement that raised: the stop is the
    policy's, and the failure keeps the run from reading as completed."""
    rec = _drive(tmp_path, monkeypatch, lambda H: [H.decision(
        operation_id="refine.refmac",
        kwargs={"raises": RuntimeError("could not run")})])
    assert rec["outcomes"] == ["OPERATION_FAILED"], rec["outcomes"]
    assert rec["stop_reason"] == "routes_exhausted", rec["stop_reason"]
    st = _status(rec)
    assert st["execution"] == "completed_with_failures", st
    assert st["exit"] == 3, st


def test_a_refused_last_proposal_keeps_its_own_stop(tmp_path, monkeypatch):
    """A route the policy offered and the driver refused did not run, so
    the policy's end after it is reported as `decision_refused`."""
    rec = _drive(tmp_path, monkeypatch, lambda H: [H.decision(
        kwargs={"model": "another.cif"})])
    assert rec["cycles_run"] == 0, rec["outcomes"]
    assert rec["decisions_refused"]["n"] == 1, rec["decisions_refused"]
    assert rec["stop_reason"] == "decision_refused", rec["stop_reason"]
    assert _status(rec)["exit"] == 3


def test_a_caller_that_decides_for_itself_still_stops_as_the_caller(
        tmp_path, monkeypatch):
    rec = _drive(tmp_path, monkeypatch, lambda H: [H.decision()],
                 declared=False)
    assert rec["stop_reason"] == "caller_stopped", rec["stop_reason"]
    assert _status(rec)["execution"] == "stopped"


def test_the_policy_chooser_declares_its_end_and_says_why(monkeypatch):
    assert "routes_exhausted" in cycle.CRITERIA["stop_when"]
    assert E.STOP_MEANS["routes_exhausted"] == E.UNCHANGED
    seq = [{"operation_id": "stub.op"}]
    monkeypatch.setattr(policy, "decide_next",
                        lambda state, rows=None: seq.pop(0) if seq else None)
    monkeypatch.setattr(policy, "decide", lambda state: {
        "recommended": [], "empty_because": "nothing was flagged"})
    choose = policy.chooser()
    assert choose.stops_with == driver.ROUTES_EXHAUSTED
    assert choose({}, []) == {"operation_id": "stub.op"}
    assert choose.why == {}
    assert choose({}, []) is None
    assert choose.why["because"] == "nothing was flagged", choose.why


def test_each_transport_takes_the_policy_chooser():
    """The command line, the server and the chain build their chooser
    from `policy.chooser()`, so the driver sees the declared end on every
    route."""
    root = HERE.parent / "depverdict"
    for f in ("cli.py", "server.py", "endtoend.py"):
        assert "_pol.chooser()" in (root / f).read_text(), f


REASONS = sorted(set(cycle.CRITERIA["stop_when"]) | set(E.STOP_MEANS)) + [
    "not_a_registered_reason"]


def _chain_exit(reason: str, failed=None) -> int:
    return E._with_status({
        "local_loop": {"ran": True, "stop_reason": reason,
                       "model_changed": False,
                       "operations_failed": failed or []},
        "verdict": E.STOP_MEANS.get(reason, E.EXECUTION_FAILED)})["exit"]


def _improve_exit(tmp_path, monkeypatch, reason, failed=None):
    from depverdict import cli
    m = tmp_path / "in.cif"
    m.write_text("data_in\n_entry.id IN\n")
    sf = tmp_path / "sf.cif"
    sf.write_text("data_sf\n")
    monkeypatch.setattr(driver, "run", lambda *a, **k: {
        "stop_reason": reason, "cycles_run": 1, "cycles_accepted": 0,
        "model_changed": False, "operations_failed": failed or []})
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf), \
            contextlib.redirect_stderr(io.StringIO()):
        rc = cli.main([str(m), "--improve", "--sf", str(sf), "--out-dir",
                       str(tmp_path / f"o_{reason}"), "--json"])
    return rc, buf.getvalue()


def test_improve_exits_as_the_chain_does_for_every_stop(tmp_path,
                                                         monkeypatch):
    differ = []
    for r in REASONS:
        rc, _ = _improve_exit(tmp_path, monkeypatch, r)
        want = _chain_exit(r)
        if rc != want:
            differ.append(f"{r}: --improve {rc}, chain {want}")
    assert not differ, "; ".join(differ)


def test_improve_reads_a_failed_operation_as_the_chain_does(tmp_path,
                                                            monkeypatch):
    failed = [{"iteration": 1, "operation_id": "refine.refmac",
               "where": None, "raised": "RuntimeError", "reason": "raised"}]
    rc, out = _improve_exit(tmp_path, monkeypatch, "routes_exhausted",
                            failed)
    assert rc == _chain_exit("routes_exhausted", failed) == 3, rc
    got = json.loads(out)
    assert got["status"]["execution"] == "completed_with_failures", got


def test_the_improve_tool_prints_the_same_status(tmp_path, monkeypatch):
    pytest.importorskip("mcp")
    from depverdict import server
    m = tmp_path / "in.cif"
    m.write_text("data_in\n_entry.id IN\n")
    for r in ("routes_exhausted", "budget", "not_judged", "converged"):
        monkeypatch.setattr(driver, "run", lambda *a, _r=r, **k: {
            "stop_reason": _r, "cycles_run": 1, "cycles_accepted": 0,
            "model_changed": False})
        prose = server.improve(str(m), str(tmp_path / "sf.cif"),
                               str(tmp_path / f"o_{r}"))
        got = re.search(r"exit: (\d)", prose)
        assert got and int(got.group(1)) == _chain_exit(r), (r, prose)
