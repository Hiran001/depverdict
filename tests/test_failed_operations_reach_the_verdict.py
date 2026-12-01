# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""An operation that raised and was carried past reaches the run's verdict.

The loop carries on past a whole-model refinement that cannot run, so a
later no-write or decline sets the stop reason. The failure is listed in
the run record's `operations_failed` whatever the run stopped on, the
end-to-end record carries the list in `local_loop`, and a run carrying
one is `completed_with_failures` at exit 3, never `completed` at exit 0.
A run whose only non-accepted cycle is a decline on evidence still reads
`completed`.

The driver is driven with the stub operation of
`tests/test_orchestrate_driver.py`; the chain with the loop and the
report request stubbed. Nothing here needs CCP4 or a network.

Not established: that a real refinement fails or succeeds. The controls
establish how a failure that happened is reported.
"""
from __future__ import annotations

import importlib.util
import pathlib

from depverdict import endtoend as E
from depverdict import fetch_report as FR
from depverdict.orchestrate import driver

HERE = pathlib.Path(__file__).resolve().parent

REPORT = """<?xml version="1.0" ?>
<wwPDB-validation-information>
  <Entry pdbid="t" PDB-resolution="1.80" clashscore="3.00"
         percent-rota-outliers="1.00" percent-RSRZ-outliers="5.00"
         percent-rama-outliers="0.00" DCC_R="0.2000" DCC_Rfree="0.2500"/>
</wwPDB-validation-information>
"""
CLEAN = {"findings": [], "counts": {}, "inputs_intact": True,
         "model": "in.cif", "structure_factors": "", "notes": [],
         "integrity": {"intact": True}}


class AllDeclined(RuntimeError):
    """Named as the evidence gate's type, which the driver matches by name."""


def _harness():
    spec = importlib.util.spec_from_file_location(
        "drv", HERE / "test_orchestrate_driver.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def _status(rec: dict) -> dict:
    """The chain's status for an unchanged model, from the run record.

    The loop fields are copied by name here rather than through
    `endtoend.loop_fields`, so the arm reads what the record carries.
    """
    loop = {"ran": True, "stop_reason": rec["stop_reason"],
            "cycles_run": rec.get("cycles_run", 0),
            "cycles_accepted": rec.get("cycles_accepted", 0),
            "model_changed": rec.get("model_changed"),
            "operations_failed": rec.get("operations_failed")}
    return E._with_status({
        "local_loop": loop,
        "verdict": E.STOP_MEANS.get(rec["stop_reason"],
                                    E.EXECUTION_FAILED)})


def test_a_refinement_that_raised_is_named_and_the_run_is_not_completed(
        tmp_path, monkeypatch):
    H = _harness()
    H.patch(monkeypatch, resolved=H.stub_resolved(),
            states=[H.brief(H.SYNTH) for _ in range(6)])
    seq = [H.decision(operation_id="refine.refmac",
                      kwargs={"raises": RuntimeError(
                          "the loop and the parsed atoms disagree")}),
           H.decision(kwargs={"raises": AllDeclined("every site refused")})]
    rec = driver.run(str(H.SYNTH), lambda s, h: seq.pop(0) if seq else None,
                     str(tmp_path / "run"), reflections="data.mtz",
                     secondary=False, r_free_interval=0.0030,
                     phase_gate=False)
    assert rec["outcomes"] == ["OPERATION_FAILED", "DECLINED_ON_EVIDENCE"], \
        rec["outcomes"]
    failed = rec.get("operations_failed")
    assert failed and len(failed) == 1, (
        f"the run record does not list the refinement that raised: "
        f"{failed!r}; stop {rec['stop_reason']}")
    assert failed[0]["operation_id"] == "refine.refmac", failed
    assert failed[0]["raised"] == "RuntimeError", failed
    assert "disagree" in failed[0]["reason"], failed
    st = _status(rec)
    assert st["execution"] == "completed_with_failures", (
        f"a run that carried on past a failed refinement reads "
        f"{st['execution']!r}, exit {st['exit']}")
    assert st["exit"] == 3, st["exit"]
    assert "refine.refmac" in st["execution_why"], st["execution_why"]


def test_a_decline_alone_is_still_a_completed_run(tmp_path, monkeypatch):
    """The other side: a decline on evidence is the gate working, so a
    run whose only non-accepted cycle is one stays `completed`."""
    H = _harness()
    H.patch(monkeypatch, resolved=H.stub_resolved(),
            states=[H.brief(H.SYNTH) for _ in range(4)])
    seq = [H.decision(kwargs={"raises": AllDeclined("every site refused")})]
    rec = driver.run(str(H.SYNTH), lambda s, h: seq.pop(0) if seq else None,
                     str(tmp_path / "run"), reflections="data.mtz",
                     secondary=False, r_free_interval=0.0030,
                     phase_gate=False)
    assert rec["outcomes"] == ["DECLINED_ON_EVIDENCE"], rec["outcomes"]
    assert not rec.get("operations_failed"), rec.get("operations_failed")
    st = _status(rec)
    assert st["execution"] == "completed", st
    assert st["exit"] == 0, st


def _chain(tmp_path, monkeypatch, loop: dict) -> dict:
    tmp_path.mkdir(parents=True, exist_ok=True)
    m = tmp_path / "in.cif"
    m.write_text("data_in\n_entry.id IN\n")
    loop = {"model_out": str(m), **loop}

    def fetch(model, out_dir, **kw):
        d = pathlib.Path(out_dir)
        d.mkdir(parents=True, exist_ok=True)
        x = d / "r.xml"
        x.write_text(REPORT)
        return {"report_xml": str(x), "report_pdf": None,
                "sent": {"model": str(model), "file_count": 1},
                "program": "stub", "how": "stub", "returncode": 0,
                "phenix_version": None, "consent": True, "note": ""}
    monkeypatch.setattr(FR, "fetch", fetch)
    monkeypatch.setattr(E.run_mod, "run", lambda *a, **k: CLEAN)
    monkeypatch.setattr(driver, "run", lambda *a, **k: dict(loop))
    return E.chain(str(m), str(tmp_path / "run"),
                   structure_factors=str(tmp_path / "sf.cif"),
                   **{FR.CONSENT_ARG: True})


FAILED = [{"iteration": 1, "operation_id": "refine.refmac", "where": None,
           "raised": "TLSRepairRefused",
           "reason": "the loop and the parsed atoms disagree"}]


def test_the_end_to_end_record_carries_the_failure(tmp_path, monkeypatch):
    out = _chain(tmp_path, monkeypatch, {
        "stop_reason": "declined_on_evidence", "cycles_run": 9,
        "cycles_accepted": 0, "model_changed": False,
        "operations_failed": FAILED})
    assert out["local_loop"].get("operations_failed") == FAILED, (
        f"local_loop does not carry the failed operation: "
        f"{sorted(out['local_loop'])}")
    assert out["verdict"] == E.UNCHANGED, out["verdict"]
    assert out["execution"] == "completed_with_failures", out["execution"]
    assert out["exit"] == 3, out["exit"]
    assert "none was attempted" not in out["why"], out["why"]
    assert "must not be counted" in out["why"], out["why"]


def test_none_was_attempted_is_said_only_when_no_cycle_ran(tmp_path,
                                                           monkeypatch):
    ran = _chain(tmp_path / "a", monkeypatch, {
        "stop_reason": "converged", "cycles_run": 4,
        "cycles_accepted": 0, "model_changed": False})
    assert "none was attempted" not in ran["why"], ran["why"]
    assert "4 cycle(s) ran and none was kept" in ran["why"], ran["why"]
    assert ran["execution"] == "completed" and ran["exit"] == 0, ran
    idle = _chain(tmp_path / "b", monkeypatch, {
        "stop_reason": "converged", "cycles_run": 0,
        "cycles_accepted": 0, "model_changed": False})
    assert "none was attempted" in idle["why"], idle["why"]
