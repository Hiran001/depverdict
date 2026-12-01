# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""The comparison with the run's input is made, or said not to have been.

Every cycle not judged on geometry alone is also compared with the run's
input. Where that comparison cannot be made because R-free was not
measured on one side, the verdict says NOT COMPARED and carries
`against_input_not_compared`, rather than reading as though it passed. A
model given as `compare_to` whose R-free was not measured does not stop
the run: it is handled as a first round's own input is, every cycle's
comparison with it is NOT COMPARED, and the run record names the reason
(`tests/test_an_unmeasured_comparison_does_not_stop_the_run.py`). The
end-to-end chain converts `compare_to` by the route the model itself
takes (`fetch_report.prepare_inputs`), so an earlier input in PDB format
is measured as mmCIF.

The judge is called directly. The driver is driven with the stub harness
of `tests/test_orchestrate_driver.py`, and the chain with the loop, the
conversion and the report request stubbed. Nothing here needs CCP4 or a
network.

Not established: that the paired interval is right, which
`tests/test_cycle.py` and `tests/test_depositor_protocol_and_rfree_bar.py`
cover.
"""
from __future__ import annotations

import importlib.util
import pathlib

from depverdict import endtoend as E
from depverdict import fetch_report as FR
from depverdict.orchestrate import driver
from depverdict.refine import cycle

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


def _pair():
    before = {"clashscore": 3.0, "rotamer_outlier_percent": 2.0,
              "molprobity_clashes": 10, "rotamer_outliers": 4,
              "ramachandran_outliers": 1, "r_free": 0.2500}
    after = dict(before, molprobity_clashes=7, r_free=0.2510)
    return before, after


def _judge(against):
    before, after = _pair()
    return cycle.judge(before, after, r_free_interval=0.0020,
                       refinement=True, against_input=against)


def test_an_input_without_r_free_is_not_compared_and_says_so():
    v = _judge({"before": None, "after": 0.2510, "interval": None})
    said = [r for r in v["reasons"] if "against the input" in r]
    assert said and "NOT COMPARED" in said[0], v["reasons"]
    assert v.get("against_input_not_compared") is True, v
    assert "the run's input" in v["against_input_not_compared_because"]


def test_a_measured_input_is_compared_and_not_flagged():
    v = _judge({"before": 0.2200, "after": 0.2510, "interval": 0.0020})
    assert v["verdicts"]["r_free"] == "FAIL", v["verdicts"]
    assert v.get("against_input_not_compared") is False, v
    assert not any("NOT COMPARED" in r for r in v["reasons"]), v["reasons"]


def test_no_comparison_owed_is_not_flagged():
    v = _judge(None)
    assert v.get("against_input_not_compared") is False, v
    assert not any("against the input" in r for r in v["reasons"])


def _harness():
    spec = importlib.util.spec_from_file_location(
        "drv", HERE / "test_orchestrate_driver.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_an_unmeasured_compare_to_is_not_compared_and_the_run_proceeds(
        tmp_path, monkeypatch):
    """The same condition as a first round's input without R-free, and the
    same behaviour: the caller is asked, nothing is refused, and the run
    record carries the reason R-free was not measured for the model every
    cycle is compared with. Refusing here would leave a later round of a
    series unable to start on the model its first round runs on."""
    H = _harness()
    asked = []

    def fake_state_of(model, **kw):
        unmeasured = str(kw.get("work_dir", "")).endswith("state_compare_to")
        b = H.brief(H.SYNTH, r_free=None if unmeasured else 0.3087)
        b["model"] = dict(b["model"])
        b["model"]["path"] = str(model)
        b["model"]["sha256_12"] = H.sha12(model)
        return b
    H.patch(monkeypatch, resolved=H.stub_resolved())
    monkeypatch.setattr(driver, "state_of", fake_state_of)

    def choose(state, rows):
        asked.append(len(rows))
        return None
    out = driver.run(str(H.SYNTH), choose, str(tmp_path / "run"),
                     reflections="data.mtz", secondary=False,
                     compare_to=str(H.SYNTH))
    assert asked == [0], "the caller was not asked for a decision"
    assert out["stop_reason"] == "caller_stopped", out["stop_reason"]
    (u,) = [x for x in out["r_free_not_measured"]
            if "compared_with" in x["roles"]]
    assert u["model"] == str(H.SYNTH), u
    assert u["reason"] == "no reflection file was supplied", u


def test_the_chain_converts_compare_to_by_the_model_s_route(tmp_path,
                                                            monkeypatch):
    m = tmp_path / "in.cif"
    m.write_text("data_in\n_entry.id IN\n")
    earlier = tmp_path / "earlier.pdb"
    earlier.write_text("CRYST1    1.000    1.000    1.000  90.00  90.00  "
                       "90.00 P 1\nEND\n")
    converted = []

    def prepare(model, structure_factors=None, out_dir=None):
        p = pathlib.Path(str(model))
        if p.suffix == ".pdb":
            d = pathlib.Path(out_dir)
            d.mkdir(parents=True, exist_ok=True)
            q = d / (p.stem + ".cif")
            q.write_text("data_converted\n")
            converted.append(str(q))
            return {"model": str(q), "structure_factors": structure_factors,
                    "notes": [f"{p.name} was converted"]}
        return {"model": str(model), "structure_factors": structure_factors,
                "notes": []}
    seen = {}

    def fake_run(*a, **k):
        seen.update(k)
        return {"stop_reason": "converged", "cycles_run": 1,
                "cycles_accepted": 0, "model_changed": False,
                "model_out": str(m)}

    def fetch(model, out_dir, **kw):
        d = pathlib.Path(out_dir)
        d.mkdir(parents=True, exist_ok=True)
        x = d / "r.xml"
        x.write_text(REPORT)
        return {"report_xml": str(x), "report_pdf": None,
                "sent": {"model": str(model), "file_count": 1},
                "program": "stub", "how": "stub", "returncode": 0,
                "phenix_version": None, "consent": True, "note": ""}
    monkeypatch.setattr(FR, "prepare_inputs", prepare)
    monkeypatch.setattr(FR, "fetch", fetch)
    monkeypatch.setattr(E.run_mod, "run", lambda *a, **k: CLEAN)
    monkeypatch.setattr(driver, "run", fake_run)
    out = E.chain(str(m), str(tmp_path / "run"),
                  structure_factors=str(tmp_path / "sf.cif"),
                  compare_to=str(earlier), **{FR.CONSENT_ARG: True})
    assert converted, "compare_to was not converted"
    assert seen.get("compare_to") == converted[0], (
        f"the loop was given {seen.get('compare_to')!r}, not the "
        f"converted {converted[0]!r}")
    assert out["converted_for_this_run"]["compare_to_was_converted"] is True
