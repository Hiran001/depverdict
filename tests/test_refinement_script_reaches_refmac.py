# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""The depositor's refinement script reaches `refmac.run` on every route.

`refmac.run` compares the run's keywords with the protocol a script
states, and names the script in its record, only when it is given the
script. The loop gives it the script beside the script's keywords, and
`depverdict --refine --refinement-script` and the server's `refine` tool
read the script's protocol lines and pass both.

`refmac.run` is replaced by a recorder in every arm, so no refinement
program runs. The driver arm uses the stub harness of
`tests/test_orchestrate_driver.py` with an operation recorded under the
id `refine.refmac`.

Not established: what REFMAC does with the keywords. The controls
establish what each route passes to it.
"""
from __future__ import annotations

import contextlib
import importlib.util
import io
import json
import pathlib

import pytest

from depverdict.orchestrate import driver
from depverdict.refine import refmac

HERE = pathlib.Path(__file__).resolve().parent

SCRIPT = ("refi bref ISOT\nweight  MATRIX 0.01\n"
          "solvent vdwprobe 1.0 ionprobe 0.7 rshrink 0.7\n"
          "temp 0.50\nncyc 7\n")


def _harness():
    spec = importlib.util.spec_from_file_location(
        "drv", HERE / "test_orchestrate_driver.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_the_loop_passes_the_script_with_its_keywords(tmp_path,
                                                      monkeypatch):
    H = _harness()
    script = tmp_path / "dep.refmac"
    script.write_text(SCRIPT)
    seen = {}

    def recorder(**kw):
        seen.update(kw)
        return H.stub_call(**{k: v for k, v in kw.items()
                              if k in ("model", "out_dir")})
    resolved = H.stub_resolved(
        recorder, op_id="refine.refmac",
        optional={"keywords": None, "refinement_script": ""})
    H.patch(monkeypatch, resolved=resolved,
            states=[H.brief(H.SYNTH) for _ in range(4)])
    seq = [H.decision(operation_id="refine.refmac")]
    rec = driver.run(str(H.SYNTH), lambda s, h: seq.pop(0) if seq else None,
                     str(tmp_path / "run"), reflections="data.mtz",
                     secondary=False, r_free_interval=0.0030,
                     phase_gate=False, refinement_script=str(script))
    assert seen.get("keywords") and "weight  MATRIX 0.01" in \
        seen["keywords"], seen.get("keywords")
    assert seen.get("refinement_script") == str(script), (
        f"refmac.run was given the script's keywords and not the script, "
        f"so its record says no script was supplied: "
        f"{sorted(k for k in seen)}")
    row = json.loads((tmp_path / "run" / "decision_log.jsonl")
                     .read_text().splitlines()[0])
    assert "refinement_script" in \
        row["operation"]["arguments_supplied_by_driver"], row["operation"]
    assert rec["cycles_run"] == 1


def _recording_run(monkeypatch):
    seen = {}

    def fake_run(*a, **k):
        seen.update(k)
        seen["args"] = [str(x) for x in a]
        return {"recorded": True}
    monkeypatch.setattr(refmac, "run", fake_run)
    return seen


def test_refine_on_the_command_line_takes_the_script(tmp_path, monkeypatch):
    from depverdict import cli
    seen = _recording_run(monkeypatch)
    script = tmp_path / "dep.refmac"
    script.write_text(SCRIPT)
    model = tmp_path / "m.cif"
    model.write_text("data_x\n")
    sf = tmp_path / "s.mtz"
    sf.write_text("x")
    with contextlib.redirect_stdout(io.StringIO()), \
            contextlib.redirect_stderr(io.StringIO()):
        cli.main([str(model), "--refine", "--sf", str(sf), "--out-dir",
                  str(tmp_path / "out"), "--refinement-script", str(script),
                  "--json"])
    assert seen.get("refinement_script") == str(script), (
        f"--refine --refinement-script did not pass the script: "
        f"{sorted(k for k in seen if k != 'args')}")
    assert "weight  MATRIX 0.01" in (seen.get("keywords") or []), seen
    assert "ncyc 7" in seen["keywords"] and seen.get("ncyc") is None, seen


def test_refine_without_a_script_passes_none(tmp_path, monkeypatch):
    from depverdict import cli
    seen = _recording_run(monkeypatch)
    model = tmp_path / "m.cif"
    model.write_text("data_x\n")
    sf = tmp_path / "s.mtz"
    sf.write_text("x")
    with contextlib.redirect_stdout(io.StringIO()), \
            contextlib.redirect_stderr(io.StringIO()):
        cli.main([str(model), "--refine", "--sf", str(sf), "--out-dir",
                  str(tmp_path / "out"), "--json"])
    assert seen.get("args"), "refmac.run was not called"
    assert not seen.get("refinement_script") and not seen.get("keywords")


def test_the_refine_tool_takes_the_script(tmp_path, monkeypatch):
    pytest.importorskip("mcp")
    from depverdict import server
    seen = _recording_run(monkeypatch)
    script = tmp_path / "dep.refmac"
    script.write_text(SCRIPT)
    server.refine(str(tmp_path / "m.cif"), str(tmp_path / "s.mtz"),
                  str(tmp_path / "out"), refinement_script=str(script))
    assert seen.get("refinement_script") == str(script), sorted(seen)
    assert "weight  MATRIX 0.01" in (seen.get("keywords") or []), seen
    assert seen.get("ncyc") is None, seen
