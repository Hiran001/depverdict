# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""The loop refines under the depositor's protocol when given their
script, and a cycle given no R-free interval takes one from its free set.

On nothing: a script that states no protocol line raises before anything
runs; a run given no script supplies no keywords, so the refinement
keeps its own defaults; a cycle whose states carry no map coefficients
records that no interval was computed rather than a bar of zero.
"""
from __future__ import annotations

import importlib.util
import pathlib

import pytest

from depverdict.orchestrate import driver
from depverdict.refine import protocol

HERE = pathlib.Path(__file__).resolve().parent
SCRIPT = """make hydrogen ALL
refi bref ISOT
scal type SIMP lssc function a sigma n
solvent YES
solvent vdwprobe 1.0 ionprobe 0.7 rshrink 0.7
tlsd waters exclude
weight  MATRIX 0.01
temp 0.50
labin FP=F SIGFP=SIGF FREE=FreeR_flag
! a comment
end
"""


def _harness():
    spec = importlib.util.spec_from_file_location(
        "drv", HERE / "test_orchestrate_driver.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_the_script_s_protocol_lines_become_keywords(tmp_path):
    p = tmp_path / "dep.refmac"
    p.write_text(SCRIPT)
    got = protocol.refinement_keywords(str(p))
    kw = got["keywords"]
    assert "weight  MATRIX 0.01" in kw and "temp 0.50" in kw
    assert "make hydrogen ALL hout NO" in kw
    assert any(k.startswith("ncyc") for k in kw), kw
    assert any(x.startswith("labin") for x in got["left_out"])
    assert "end" in got["left_out"]
    assert not any(k.startswith("!") for k in kw)


def test_a_script_with_no_protocol_line_raises(tmp_path):
    p = tmp_path / "empty.refmac"
    p.write_text("labin FP=F\nend\n")
    with pytest.raises(ValueError):
        protocol.refinement_keywords(str(p))


def _run(tmp_path, monkeypatch, *, script, decision_kwargs=None):
    H = _harness()
    seen = []

    def refine(*, model, out_dir, keywords=None, **kw):
        seen.append(keywords)
        return H.stub_call(model=model, out_dir=out_dir)
    H.patch(monkeypatch,
            resolved=H.stub_resolved(refine, op_id="refine.refmac",
                                     optional={"keywords": None}),
            states=[H.brief(H.SYNTH), H.brief(H.SYNTH)])
    seq = [H.decision(operation_id="refine.refmac",
                      **({"kwargs": decision_kwargs}
                         if decision_kwargs else {}))]
    out = driver.run(str(H.SYNTH), lambda s, h: seq.pop(0) if seq else None,
                     str(tmp_path / "run"), reflections="data.mtz",
                     secondary=False, r_free_interval=0.0030,
                     refinement_script=script)
    return out, seen


def test_the_refinement_runs_under_the_depositor_s_keywords(tmp_path,
                                                             monkeypatch):
    p = tmp_path / "dep.refmac"
    p.write_text(SCRIPT)
    out, seen = _run(tmp_path, monkeypatch, script=str(p))
    assert seen and seen[0] is not None, seen
    assert "weight  MATRIX 0.01" in seen[0]
    assert out["refinement_protocol"]["script"] == str(p)


def test_without_a_script_the_refinement_keeps_its_defaults(tmp_path,
                                                            monkeypatch):
    out, seen = _run(tmp_path, monkeypatch, script=None)
    assert seen == [None], seen
    assert out["refinement_protocol"] is None


def test_a_decision_naming_its_own_keywords_keeps_them(tmp_path,
                                                       monkeypatch):
    p = tmp_path / "dep.refmac"
    p.write_text(SCRIPT)
    _out, seen = _run(tmp_path, monkeypatch, script=str(p),
                      decision_kwargs={"keywords": ["weight AUTO"]})
    assert seen == [["weight AUTO"]], seen


def test_the_cycle_records_where_its_r_free_bar_came_from(tmp_path,
                                                          monkeypatch):
    out, _ = _run(tmp_path, monkeypatch, script=None)
    log = (tmp_path / "run" / "decision_log.jsonl").read_text().splitlines()
    import json
    row = json.loads(log[0])
    assert row["r_free_interval"] == {"value": 0.0030,
                                      "source": "given by the caller"}


def test_with_no_interval_and_no_maps_none_is_computed(tmp_path,
                                                       monkeypatch):
    H = _harness()
    H.patch(monkeypatch, resolved=H.stub_resolved(),
            states=[H.brief(H.SYNTH), H.brief(H.SYNTH)])
    seq = [H.decision()]
    driver.run(str(H.SYNTH), lambda s, h: seq.pop(0) if seq else None,
               str(tmp_path / "run"), reflections="data.mtz",
               secondary=False)
    import json
    row = json.loads((tmp_path / "run" / "decision_log.jsonl")
                     .read_text().splitlines()[0])
    # No map coefficients were recorded for either model, so no
    # definition was compared, which is not the fallback's case: no bar.
    src = row["r_free_interval"]["source"]
    assert row["r_free_interval"]["value"] is None
    assert not driver._is_fallback(src) and "none" in src, src


def test_the_interval_is_computed_from_the_free_set_in_the_cycle():
    import ast
    src = pathlib.Path(driver.__file__).read_text()
    fn = next(n for n in ast.walk(ast.parse(src))
              if isinstance(n, ast.FunctionDef) and n.name == "iterate")
    calls = [n for n in ast.walk(fn) if isinstance(n, ast.Call)
             and isinstance(n.func, ast.Attribute)
             and n.func.attr == "free_set_interval"]
    assert calls, "iterate does not compute the free-set interval"



def test_the_comparison_model_is_measured_under_the_script(tmp_path,
                                                            monkeypatch):
    H = _harness()
    p = tmp_path / "dep.refmac"
    p.write_text(SCRIPT)
    seen = {}

    def fake_state_of(model, **kw):
        if str(kw.get("work_dir", "")).endswith("state_compare_to"):
            seen["keywords"] = kw.get("keywords")
        b = H.brief(H.SYNTH)
        b["model"] = dict(b["model"])
        b["model"]["path"] = str(model)
        b["model"]["sha256_12"] = H.sha12(model)
        return b
    H.patch(monkeypatch, resolved=H.stub_resolved())
    monkeypatch.setattr(driver, "state_of", fake_state_of)
    driver.run(str(H.SYNTH), lambda s, h: None, str(tmp_path / "run"),
               reflections="data.mtz", secondary=False,
               refinement_script=str(p), compare_to=str(H.SYNTH))
    assert seen.get("keywords") and "weight  MATRIX 0.01" in seen["keywords"]
