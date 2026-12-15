# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""The bar on R-free against the run's input is a setting of the run.

The default is `cycle.R_FREE_AGAINST_INPUT_MAX_RISE`, 0.0005. A run may set
another bar from 0 up to the archive comparison's own R-free tolerance,
`endtoend.ARCHIVE_TOLERANCE['DCC_Rfree']`, through `--r-free-max-rise`,
the server's `improve` and `end_to_end` tools (`r_free_max_rise`), and
`endtoend.chain`, `driver.run`, `driver.iterate` and `cycle.judge`.
Anything else is refused before anything runs.

Three groups of arms, each with its counterpart:

- the default: an omitted setting is 0.0005 on every route, and the
  criteria registered at it are the module's `CRITERIA` unchanged. A route
  that substituted another default fails here;
- a relaxed bar changes a decision: a cycle the default rolls back is kept
  at a bar that allows its rise, through the loop itself, and a route that
  drops the setting or a judge that ignores it leaves the default decision
  in place and fails here;
- refusal: every route refuses a value outside the range and writes
  nothing, and the accepted values at both ends of the range are accepted,
  so a check that refused everything would fail here too.

Nothing needs CCP4. The server arms need the `mcp` package and are skipped
with that reason where it is absent.
"""
from __future__ import annotations

import importlib.util
import inspect
import json
import math
import pathlib

import pytest

from depverdict import endtoend as E
from depverdict import fetch_report as FR
from depverdict.orchestrate import driver
from depverdict.refine import cycle

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent
SYNTH = ROOT / "tests" / "synthetic" / "synthetic.cif"
MTZ = ROOT / "tests" / "synthetic" / "synthetic.mtz"
KEY = cycle.R_FREE_AGAINST_INPUT_KEY

# A local correction's measurement on both models, nothing worse.
SAME = {"clashing_pairs": 10, "rotamer_outliers": 17, "r_free": 0.2500,
        "clashscore": 4.0, "rotamer_outlier_percent": 1.0}

REFUSED_VALUES = [0.0021, 0.0030, 1.0, -0.0001, -1.0, math.nan, math.inf,
                  -math.inf, True, False, "x", "", "0.0021", 0.00055,
                  0.00125]
ACCEPTED_VALUES = [(0, 0.0), (0.0, 0.0), (-0.0, 0.0), ("0", 0.0),
                   (0.0001, 0.0001), (0.0005, 0.0005), ("0.0015", 0.0015),
                   (0.0015, 0.0015), (0.002, 0.002), ("0.0020", 0.002)]


def _against(before, after, interval=0.0030):
    return {"before": before, "after": after, "interval": interval}


def _harness():
    spec = importlib.util.spec_from_file_location(
        "drv_rfree_setting", HERE / "test_orchestrate_driver.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def _need_synthetic():
    if not SYNTH.is_file():
        pytest.skip("NOT RUN, not a pass: tests/synthetic/synthetic.cif is "
                    "absent; tests/make_synthetic.py builds it")


# ------------------------------------------------------------- the default

def test_the_default_is_0_0005_and_its_criteria_are_the_modules():
    assert cycle.R_FREE_AGAINST_INPUT_MAX_RISE == 0.0005
    assert cycle.resolve_r_free_max_rise(None) == 0.0005
    assert cycle.r_free_max_rise_ceiling() == E.ARCHIVE_TOLERANCE["DCC_Rfree"]
    # The criteria at the default, omitted or given, are `CRITERIA` itself.
    assert cycle.criteria() is cycle.CRITERIA
    assert cycle.criteria(0.0005) is cycle.CRITERIA
    assert "no more than 0.0005 above" in \
        cycle.CRITERIA["accept_a_cycle_when"][KEY]
    # The counterpart: another bar registers criteria that state it, and
    # leaves the module's own criteria untouched.
    c = cycle.criteria(0.0015)
    assert c != cycle.CRITERIA
    assert "no more than 0.0015 above" in c["accept_a_cycle_when"][KEY]
    assert "the default is 0.0005" in c["accept_a_cycle_when"][KEY]
    assert "more than 0.0015 (the bar this run was given" in \
        c["r_free_policy"]
    assert "no more than 0.0005 above" in \
        cycle.CRITERIA["accept_a_cycle_when"][KEY]
    rec = cycle.r_free_max_rise_record(None)
    assert rec["value"] == 0.0005 and rec["default"] == 0.0005
    assert rec["given_by_the_caller"] is False
    assert rec["differs_from_the_default"] is False
    assert cycle.r_free_max_rise_statement(rec) is None
    rec2 = cycle.r_free_max_rise_record(0.0015)
    assert rec2["differs_from_the_default"] is True
    assert "0.0015 for this run" in cycle.r_free_max_rise_statement(rec2)


@pytest.mark.parametrize("fn", [cycle.judge, driver.iterate, driver.run,
                                E.chain],
                         ids=["judge", "iterate", "run", "chain"])
def test_every_route_takes_the_setting_and_omitting_it_is_the_default(fn):
    p = inspect.signature(fn).parameters.get("r_free_max_rise")
    assert p is not None, f"{fn.__qualname__} does not take r_free_max_rise"
    assert p.default is None, (fn.__qualname__, p.default)


def test_both_server_tools_take_the_setting_and_omitting_it_is_the_default():
    pytest.importorskip("mcp")
    from depverdict import server
    for fn in (server.improve, server.end_to_end):
        p = inspect.signature(fn).parameters.get("r_free_max_rise")
        assert p is not None, f"{fn.__name__} does not take r_free_max_rise"
        assert p.default is None, (fn.__name__, p.default)


# ----------------------------------------------- the judge applies the bar

def test_the_judge_applies_the_bar_it_is_given():
    """+0.0015 against the run's input: rejected at the default, kept at a
    bar of 0.0015 (a rise equal to the bar keeps the cycle), rejected at
    0.0014."""
    rise = _against(0.2500, 0.2515)
    j = cycle.judge(SAME, SAME, r_free_interval=0.0030, against_input=rise)
    assert j["accepted"] is False and j["failed_criteria"] == [KEY]
    assert j["r_free_against_input_bar"]["bar"] == 0.0005
    assert j["r_free_against_input_bar"]["default"] == 0.0005
    j = cycle.judge(SAME, SAME, r_free_interval=0.0030, against_input=rise,
                    r_free_max_rise=0.0015)
    assert j["accepted"] is True, j["reasons"]
    assert j["verdicts"][KEY] == "PASS"
    assert j["r_free_against_input_bar"]["bar"] == 0.0015
    assert j["r_free_against_input_bar"]["default"] == 0.0005
    j = cycle.judge(SAME, SAME, r_free_interval=0.0030, against_input=rise,
                    r_free_max_rise=0.0014)
    assert j["accepted"] is False and j["failed_criteria"] == [KEY]


def test_the_ceiling_and_zero_are_bars_like_any_other():
    j = cycle.judge(SAME, SAME, r_free_interval=0.0030,
                    against_input=_against(0.2500, 0.2521),
                    r_free_max_rise=0.0020)
    assert j["accepted"] is False and j["failed_criteria"] == [KEY]
    j = cycle.judge(SAME, SAME, r_free_interval=0.0030,
                    against_input=_against(0.2500, 0.2520),
                    r_free_max_rise=0.0020)
    assert j["accepted"] is True, j["reasons"]
    # Zero allows no rise, and is not read as the default.
    j = cycle.judge(SAME, SAME, r_free_interval=0.0030,
                    against_input=_against(0.2500, 0.2501),
                    r_free_max_rise=0)
    assert j["accepted"] is False and j["failed_criteria"] == [KEY]
    assert j["r_free_against_input_bar"]["bar"] == 0.0
    j = cycle.judge(SAME, SAME, r_free_interval=0.0030,
                    against_input=_against(0.2500, 0.2500),
                    r_free_max_rise=0)
    assert j["accepted"] is True, j["reasons"]


def test_the_judges_statement_of_its_rule_names_the_bar_it_applied():
    j = cycle.judge(SAME, {**SAME, "r_free": 0.2510}, r_free_interval=0.0010,
                    standard_geometry=True,
                    against_input=_against(0.2500, 0.2510, interval=None),
                    r_free_max_rise=0.0015)
    assert "rises by no more than 0.0015" in j["judged_as"], j["judged_as"]
    assert j["verdicts"][KEY] == "PASS"
    j = cycle.judge(SAME, {**SAME, "r_free": 0.2510}, r_free_interval=0.0010,
                    standard_geometry=True,
                    against_input=_against(0.2500, 0.2510, interval=None))
    assert "rises by no more than 0.0005" in j["judged_as"], j["judged_as"]
    assert j["verdicts"][KEY] == "FAIL"


# ----------------------------------------- through the loop, both decisions

def _one_cycle_run(tmp_path, monkeypatch, name, **run_kw):
    """One cycle raising R-free from 0.2500 to 0.2506 against the run's
    input, through `driver.run` with a stub operation."""
    H = _harness()
    states = [H.brief(SYNTH, r_free=0.2500),          # the run's input
              H.brief(SYNTH, r_free=0.2506)]          # cycle 1, after
    H.patch(monkeypatch, resolved=H.stub_resolved(), states=states)
    seq = [H.decision(operation_id="stub.first")]

    def choose(state, rows):
        return seq.pop(0) if seq else None
    choose.stops_with = "routes_exhausted"
    choose.why = {"because": "the test's decisions are spent"}
    rec = driver.run(str(SYNTH), choose, str(tmp_path / name),
                     reflections="data.mtz", secondary=False,
                     r_free_interval=0.0030, phase_gate=False, **run_kw)
    rows = [json.loads(x) for x in
            pathlib.Path(rec["decision_log"]).read_text().splitlines()]
    reg = json.loads((tmp_path / name / "cycle_registration.json")
                     .read_text())
    md = (tmp_path / name / "DECISION_LOG.md").read_text()
    on_disk = json.loads((tmp_path / name / "run_record.json").read_text())
    return rec, rows, reg, md, on_disk


def test_the_loop_rolls_back_at_the_default_and_records_the_default(
        tmp_path, monkeypatch):
    _need_synthetic()
    rec, rows, reg, md, on_disk = _one_cycle_run(tmp_path, monkeypatch,
                                                 "default")
    assert rec["outcomes"] == ["ROLLED_BACK"], rec["outcomes"]
    assert rows[0]["verdict"]["failed_criteria"] == [KEY]
    assert rows[0]["r_free_max_rise"] == 0.0005
    assert rows[0]["verdict"]["r_free_against_input_bar"]["bar"] == 0.0005
    for r in (rec, on_disk):
        assert r["r_free_max_rise"]["value"] == 0.0005
        assert r["r_free_max_rise"]["differs_from_the_default"] is False
    assert reg["criteria"] == json.loads(json.dumps(cycle.CRITERIA))
    assert reg["r_free_max_rise"]["value"] == 0.0005
    assert "for this run, not the default" not in md


def test_a_relaxed_bar_keeps_the_cycle_the_default_rolls_back(
        tmp_path, monkeypatch):
    _need_synthetic()
    rec, rows, reg, md, on_disk = _one_cycle_run(
        tmp_path, monkeypatch, "relaxed", r_free_max_rise=0.0010)
    assert rec["outcomes"] == ["ACCEPTED"], (
        rec["outcomes"], rows[0].get("why"))
    assert rows[0]["r_free_max_rise"] == 0.0010
    bar = rows[0]["verdict"]["r_free_against_input_bar"]
    assert bar["bar"] == 0.0010 and bar["applied"] is True
    assert bar["rise"] == 0.0006
    for r in (rec, on_disk):
        assert r["r_free_max_rise"]["value"] == 0.0010
        assert r["r_free_max_rise"]["given_by_the_caller"] is True
        assert r["r_free_max_rise"]["differs_from_the_default"] is True
    assert reg["criteria"] == json.loads(json.dumps(cycle.criteria(0.0010)))
    assert reg["criteria"] != json.loads(json.dumps(cycle.CRITERIA))
    assert "no more than 0.0010 above" in \
        md, "the readable log's criteria do not state the run's bar"
    assert ("the bar on R-free against the run's input was 0.0010 for this "
            "run, not the default 0.0005") in md
    assert E.loop_fields(rec)["r_free_max_rise"] == rec["r_free_max_rise"]


def test_a_run_directory_is_not_continued_under_another_bar(tmp_path,
                                                             monkeypatch):
    _need_synthetic()
    _one_cycle_run(tmp_path, monkeypatch, "same")
    with pytest.raises(cycle.CycleAborted, match="0.0015"):
        _one_cycle_run(tmp_path, monkeypatch, "same",
                       r_free_max_rise=0.0015)
    # The counterpart: a second run under the same bar is permitted.
    rec, *_ = _one_cycle_run(tmp_path, monkeypatch, "same")
    assert rec["outcomes"] == ["ROLLED_BACK"]


# ------------------------------------------------------------ refusal

@pytest.mark.parametrize("value", REFUSED_VALUES, ids=repr)
def test_a_value_outside_the_range_is_refused(value):
    with pytest.raises(ValueError, match="0.0020"):
        cycle.resolve_r_free_max_rise(value)
    with pytest.raises(ValueError):
        cycle.judge(SAME, SAME, r_free_interval=0.0030,
                    against_input=_against(0.25, 0.25),
                    r_free_max_rise=value)


@pytest.mark.parametrize("value,expected", ACCEPTED_VALUES, ids=repr)
def test_a_value_inside_the_range_is_accepted(value, expected):
    got = cycle.resolve_r_free_max_rise(value)
    assert got == expected and isinstance(got, float)
    assert math.copysign(1.0, got) == 1.0


def test_the_loop_refuses_before_its_directory_exists(tmp_path):
    def choose(state, rows):
        raise AssertionError("the chooser was consulted")
    for fn, kw in ((driver.run, {"choose": choose}),
                   (driver.iterate, {"decision": {"operation_id": "x"}})):
        out = tmp_path / fn.__name__
        with pytest.raises(ValueError, match="0.0020"):
            fn(str(SYNTH), out_dir=str(out), reflections="data.mtz",
               r_free_max_rise=0.0021, **kw)
        assert not out.exists(), f"{fn.__name__} wrote {out}"


def _chain_stubs(tmp_path, monkeypatch, *, loop=None):
    """The chain's boundaries: the deposition check, the report request and
    the loop, each recording that it was called."""
    seen = {"check": 0, "fetch": 0, "loop": []}
    clean = {"findings": [], "counts": {}, "inputs_intact": True,
             "model": "in.cif", "structure_factors": "", "notes": [],
             "integrity": {"intact": True}}

    def check(*a, **k):
        seen["check"] += 1
        return clean

    def fetch(*a, **k):
        seen["fetch"] += 1
        raise FR.FetchError("no request is made in this test")

    def run(model, choose, out_dir, **k):
        seen["loop"].append(k)
        return dict(loop or {}, model_out=str(model), model_changed=False,
                    stop_reason="routes_exhausted", cycles_run=0,
                    cycles_accepted=0, operations_failed=[])
    monkeypatch.setattr(E.run_mod, "run", check)
    monkeypatch.setattr(FR, "fetch", fetch)
    monkeypatch.setattr(driver, "run", run)
    return seen


REPORT = """<?xml version="1.0" ?>
<wwPDB-validation-information>
  <Entry pdbid="t" PDB-resolution="1.80" clashscore="3.00"
         percent-rota-outliers="1.00" percent-RSRZ-outliers="5.00"
         percent-rama-outliers="0.00" DCC_R="0.2000" DCC_Rfree="0.2500"
         PDB-R="0.1800" PDB-Rfree="0.2200" WilsonBestimate="35.000"
         numMillerIndices="21238" num-free-reflections="1500"/>
</wwPDB-validation-information>
"""
MODEL = ("data_in\n_entry.id IN\n"
         "_refine.pdbx_refine_id 'X-RAY DIFFRACTION'\n"
         "_refine.ls_R_factor_R_work 0.1800\n"
         "_refine.ls_R_factor_R_free 0.2200\n")


def _chain_inputs(tmp_path):
    m = tmp_path / "in.cif"
    m.write_text(MODEL)
    base = tmp_path / "before.xml"
    base.write_text(REPORT)
    return m, base


def test_the_chain_refuses_before_anything_runs_or_is_sent(tmp_path,
                                                           monkeypatch):
    seen = _chain_stubs(tmp_path, monkeypatch)
    m, base = _chain_inputs(tmp_path)
    out = tmp_path / "chain"
    with pytest.raises(E.ChainRefused, match="0.0020"):
        E.chain(str(m), str(out), structure_factors=str(tmp_path / "sf.cif"),
                report_before=str(base), r_free_max_rise=0.0021,
                **{FR.CONSENT_ARG: True})
    assert seen == {"check": 0, "fetch": 0, "loop": []}, seen
    assert not out.exists()


def test_the_chain_passes_the_setting_to_the_loop_and_records_it(
        tmp_path, monkeypatch):
    rec = cycle.r_free_max_rise_record(0.0015)
    seen = _chain_stubs(tmp_path, monkeypatch,
                        loop={"r_free_max_rise": rec})
    m, base = _chain_inputs(tmp_path)
    got = E.chain(str(m), str(tmp_path / "c1"),
                  structure_factors=str(tmp_path / "sf.cif"),
                  report_before=str(base), r_free_max_rise=0.0015,
                  **{FR.CONSENT_ARG: True})
    assert [k.get("r_free_max_rise") for k in seen["loop"]] == [0.0015]
    assert got["local_loop"]["r_free_max_rise"] == rec
    # Omitted, the loop is given None, which it reads as the default.
    seen["loop"].clear()
    E.chain(str(m), str(tmp_path / "c2"),
            structure_factors=str(tmp_path / "sf.cif"),
            report_before=str(base), **{FR.CONSENT_ARG: True})
    assert [k.get("r_free_max_rise") for k in seen["loop"]] == [None]


@pytest.mark.parametrize("raw", ["0.0021", "-0.0001", "nan", "abc", "",
                                 "0.00055"])
def test_the_command_line_refuses_before_anything_runs(tmp_path,
                                                       monkeypatch, capsys,
                                                       raw):
    from depverdict import cli
    called = []
    monkeypatch.setattr(driver, "run",
                        lambda *a, **k: called.append(k) or {})
    out = tmp_path / "run"
    with pytest.raises(SystemExit) as exc:
        cli.main([str(SYNTH), "--improve", "--sf", str(MTZ),
                  "--out-dir", str(out), "--r-free-max-rise", raw])
    err = capsys.readouterr().err
    assert exc.value.code == 2, err
    assert "--r-free-max-rise" in err and "0.0020" in err, err
    assert called == [] and not out.exists()


@pytest.mark.parametrize("action", [["--refine"], ["--triage"], []],
                         ids=["refine", "triage", "check"])
def test_the_command_line_refuses_the_setting_where_nothing_reads_it(
        tmp_path, monkeypatch, capsys, action):
    """Given to an action other than the loop's, the bar would have no
    effect, so it is refused; zero included, which is a value."""
    from depverdict import cli
    called = []
    monkeypatch.setattr(driver, "run",
                        lambda *a, **k: called.append(k) or {})
    out = tmp_path / "run"
    for raw in ("0.0015", "0"):
        rc = cli.main([str(SYNTH), "--sf", str(MTZ), "--out-dir", str(out),
                       "--r-free-max-rise", raw] + action)
        err = capsys.readouterr().err
        assert rc == 2, (rc, err)
        assert "--r-free-max-rise is the decision loop's bar" in err, err
    assert called == [] and not out.exists()


def test_the_command_line_passes_the_setting_on_both_routes(
        tmp_path, monkeypatch, capsys):
    _need_synthetic()
    from depverdict import cli
    called = []

    def run(*a, **k):
        called.append(k)
        bar = k.get("r_free_max_rise")
        return {"stop_reason": "routes_exhausted", "cycles_run": 0,
                "cycles_accepted": 0, "model_changed": False,
                "operations_failed": [],
                "r_free_max_rise": cycle.r_free_max_rise_record(bar)}
    monkeypatch.setattr(driver, "run", run)
    base = [str(SYNTH), "--improve", "--sf", str(MTZ)]
    cli.main(base + ["--out-dir", str(tmp_path / "a")])
    out_default = capsys.readouterr().out
    cli.main(base + ["--out-dir", str(tmp_path / "b"),
                     "--r-free-max-rise", "0.0015"])
    out_set = capsys.readouterr().out
    cli.main(base + ["--out-dir", str(tmp_path / "c"),
                     "--r-free-max-rise", "0"])
    capsys.readouterr()
    assert [k.get("r_free_max_rise") for k in called] == [None, 0.0015, 0.0]
    assert "for this run, not the default" not in out_default
    assert ("the bar on R-free against the run's input was 0.0015 for this "
            "run, not the default 0.0005") in out_set, out_set

    got = {}

    def chain(*a, **k):
        got.setdefault("calls", []).append(k)
        raise E.ChainRefused("stopped by the test")
    monkeypatch.setattr(E, "chain", chain)
    for extra in ([], ["--r-free-max-rise", "0.0020"]):
        rc = cli.main([str(SYNTH), "--end-to-end", "--sf", str(MTZ),
                       "--out-dir", str(tmp_path / "e2e")] + extra)
        assert rc == 1
    capsys.readouterr()
    assert [k.get("r_free_max_rise") for k in got["calls"]] == [None, 0.002]


def test_the_server_refuses_before_anything_runs(tmp_path, monkeypatch):
    pytest.importorskip("mcp")
    from depverdict import server
    seen = _chain_stubs(tmp_path, monkeypatch)
    out = tmp_path / "srv"
    reply = server.improve(str(SYNTH), str(MTZ), str(out),
                           r_free_max_rise=0.0021)
    assert reply.startswith("REFUSED, nothing was run or written"), reply
    assert "0.0020" in reply
    m, base = _chain_inputs(tmp_path)
    reply = server.end_to_end(str(m), str(out), structure_factors=str(MTZ),
                              validation_report=str(base),
                              r_free_max_rise=-0.0001,
                              i_am_sending_this_to_wwpdb=True)
    assert reply.startswith("NOT RUN."), reply
    assert "0.0020" in reply
    assert seen == {"check": 0, "fetch": 0, "loop": []}, seen
    assert not out.exists()


def test_the_server_passes_the_setting_on_both_tools(tmp_path, monkeypatch):
    pytest.importorskip("mcp")
    from depverdict import server
    called = []

    def run(*a, **k):
        called.append(k)
        bar = k.get("r_free_max_rise")
        return {"stop_reason": "routes_exhausted", "cycles_run": 0,
                "cycles_accepted": 0, "model_changed": False,
                "operations_failed": [],
                "r_free_max_rise": cycle.r_free_max_rise_record(bar)}
    monkeypatch.setattr(driver, "run", run)
    r_default = server.improve(str(SYNTH), str(MTZ), str(tmp_path / "a"))
    r_set = server.improve(str(SYNTH), str(MTZ), str(tmp_path / "b"),
                           r_free_max_rise=0.0015)
    server.improve(str(SYNTH), str(MTZ), str(tmp_path / "c"),
                   r_free_max_rise=0)
    assert [k.get("r_free_max_rise") for k in called] == [None, 0.0015, 0]
    assert "for this run, not the default" not in r_default
    assert ("the bar on R-free against the run's input was 0.0015 for this "
            "run, not the default 0.0005") in r_set, r_set

    got = []

    def chain(*a, **k):
        got.append(k)
        raise E.ChainRefused("stopped by the test")
    monkeypatch.setattr(E, "chain", chain)
    for extra in ({}, {"r_free_max_rise": 0.0020}):
        reply = server.end_to_end(str(SYNTH), str(tmp_path / "e2e"),
                                  structure_factors=str(MTZ),
                                  i_am_sending_this_to_wwpdb=True, **extra)
        assert reply.startswith("NOT RUN."), reply
    assert [k.get("r_free_max_rise") for k in got] == [None, 0.0020]
