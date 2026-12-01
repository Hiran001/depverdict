# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""After a kept change the report is withheld from operations.

The first cycle runs on the model the report scored and is given it; the
cycle after a kept change is not, and the row says so.
"""
from __future__ import annotations

import importlib.util
import json
import pathlib

from depverdict.orchestrate import driver

HERE = pathlib.Path(__file__).resolve().parent


def _harness():
    spec = importlib.util.spec_from_file_location(
        "drv", HERE / "test_orchestrate_driver.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_the_report_goes_only_to_the_model_it_scored(tmp_path, monkeypatch):
    H = _harness()
    seen = []

    def op(*, model, out_dir, validation_report=None, residue_index=0, **kw):
        seen.append(validation_report)
        return H.stub_call(model=model, out_dir=out_dir,
                           residue_index=residue_index)
    (tmp_path / "in").mkdir()
    rep = tmp_path / "in" / "report.xml"
    rep.write_text("<wwPDB-validation-information/>")
    H.patch(monkeypatch,
            resolved=H.stub_resolved(op, optional={"validation_report": None}),
            states=[H.brief(H.SYNTH) for _ in range(6)])
    seq = [H.decision(kwargs={"residue_index": 1}),
           H.decision(kwargs={"residue_index": 2})]
    driver.run(str(H.SYNTH), lambda s, h: seq.pop(0) if seq else None,
               str(tmp_path / "run"), reflections="data.mtz",
               report=str(rep), secondary=False, r_free_interval=0.0030)
    assert seen[0] == str(rep), seen
    assert seen[1] is None, seen
    rows = [json.loads(l) for l in (tmp_path / "run" / "decision_log.jsonl")
            .read_text().splitlines()]
    blk = rows[1].get("operation") or {}
    txt = json.dumps(rows[1])
    assert "has changed since the report scored it" in txt
