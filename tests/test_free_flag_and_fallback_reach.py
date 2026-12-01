# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""Controls for which reflections the paired R-free interval calls free, for
where the fallback bar applies, and for how a decision taken on it reads.

  * the free set is the class with the free-flag value the refinement
    program used, read from its own log: REFMAC switches from 0 to 1 where
    the class 0 holds most reflections, and the interval then runs over the
    class 1; a log that cannot be read, two arms that name different values,
    and a class that holds most reflections are each refused, and nothing is
    computed;
  * the fallback bar applies only where a calculated-amplitude definition
    was compared with the printed R-free and none reproduced it; a pair with
    no map coefficients, or no definition that could be compared, has no
    bar; an exception inside the interval computation leaves the cycle NOT
    JUDGED with the exception named;
  * a decision taken on the fallback bar says so in its reason, in the
    decision log's line for the cycle and in the depositor question that
    quotes the reason; the paired twin's comparisons and the readable log
    label a twin's fallback bar.

Every input is built here: invented reflection files with an invented log
beside them, the synthetic model, and stand-in states. One control runs
REFMAC itself on the synthetic data with the free flags inverted, so the
lines read are the program's own, and reports that it could not run where
REFMAC is absent.
"""
import copy
import importlib.util
import json
import pathlib
import shutil

import gemmi
import numpy as np
import pytest

from depverdict import ccp4
from depverdict.orchestrate import driver, questions
from depverdict.refine import composition, cycle, paired, refmac

HERE = pathlib.Path(__file__).resolve().parent
SYNTH = HERE / "synthetic" / "synthetic.cif"
SYNTH_MTZ = HERE / "synthetic" / "synthetic.mtz"

#: The lines REFMAC prints about the free flag, in its own wording.
LOG_TOLD = ("  Free R exclusion - flag equals:     {told}\n"
            "FreeR flag                            {told}\n")
LOG_SWITCH = (" Warning ==>There is a problem with free R set. More than "
              "half of reflections are in free R set.\n"
              " Warning ==> Switching to free flag = {to}\n")


def _load(name):
    spec = importlib.util.spec_from_file_location(name, HERE / f"{name}.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def _mtz(path, fo, fc, flags, amplitude_label="FP"):
    m = gemmi.Mtz(with_base=True)
    m.spacegroup = gemmi.SpaceGroup("P 1")
    m.cell = gemmi.UnitCell(40, 50, 60, 90, 90, 90)
    m.add_dataset("invented")
    for lab, typ in (("FreeR_flag", "I"), (amplitude_label, "F"),
                     ("FC_ALL_LS", "F")):
        m.add_column(lab, typ)
    n = len(fo)
    hkl = np.array([(h, k, l) for h in range(1, 40) for k in range(0, 30)
                    for l in range(0, 30)][:n], dtype=float)
    m.set_data(np.column_stack([hkl, flags, fo, fc]).astype(np.float32))
    pathlib.Path(path).parent.mkdir(parents=True, exist_ok=True)
    m.write_to_file(str(path))
    return str(path)


def _log(directory, told, switched_to=None):
    text = "REFMAC, invented log\n" + LOG_TOLD.format(told=told)
    if switched_to is not None:
        text += LOG_SWITCH.format(to=switched_to)
    p = pathlib.Path(directory) / "refmac.log"
    p.write_text(text)
    return str(p)


def _pair(tmp_path, *, free_value, minority_value, told, switched_to=None,
          amplitude_label="FP", fc_noise=(0.22, 0.215), n=3000):
    """Two scored arms in their own directories, each with a log beside it.
    The class `minority_value` holds about 8 per cent of the reflections.
    The printed R-free is computed over the class `free_value`."""
    rng = np.random.default_rng(11)
    other = 1 - minority_value
    flags = np.where(rng.random(n) < 0.08, float(minority_value),
                     float(other))
    fo = rng.gamma(4.0, 50.0, n)
    fc_a = np.abs(fo * (1 + rng.normal(0, fc_noise[0], n)))
    fc_b = np.abs(fo * (1 + rng.normal(0, fc_noise[1], n)))
    out = []
    for name, fc in (("a", fc_a), ("b", fc_b)):
        d = tmp_path / name
        out.append(_mtz(d / "refined.mtz", fo, fc, flags, amplitude_label))
        _log(d, told, switched_to)
    free = flags == free_value
    r = [round(float(np.abs(fo[free] - fc[free]).sum()
                     / np.abs(fo[free]).sum()), 4) for fc in (fc_a, fc_b)]
    return out[0], out[1], r[0], r[1], int(free.sum())


# ------------------------------------------------------------- the free flag

def test_the_interval_runs_over_the_class_refmac_switched_to(tmp_path):
    """Class 0 holds most reflections, REFMAC's log says it switched to 1:
    the interval is computed over the class 1, which is the free set."""
    a, b, ra, rb, n_free = _pair(tmp_path, free_value=1, minority_value=1,
                                 told=0, switched_to=1)
    iv = paired.free_set_interval(a, b, ra, rb)
    assert iv["interval"] is not None, iv.get("undecided_because")
    assert iv["n_free_reflections"] == n_free, (iv["n_free_reflections"],
                                                n_free)
    assert iv["free_flag"]["value"] == 1
    assert iv["free_flag"]["coarse"]["switched_to"] == 1
    assert iv["by_definition"]["FC_ALL_LS"]["reproduces_the_printed_value"]


def test_a_free_set_of_flag_zero_is_unchanged(tmp_path):
    """Guard: the conventional case, class 0 the minority and no switch,
    reads the class 0, as before."""
    a, b, ra, rb, n_free = _pair(tmp_path, free_value=0, minority_value=0,
                                 told=0, amplitude_label="F")
    iv = paired.free_set_interval(a, b, ra, rb)
    assert iv["interval"] is not None, iv.get("undecided_because")
    assert iv["n_free_reflections"] == n_free


def test_a_free_flag_that_cannot_be_read_computes_nothing(tmp_path):
    a, b, ra, rb, _n = _pair(tmp_path, free_value=1, minority_value=1,
                             told=0, switched_to=1)
    for d in ("a", "b"):
        (tmp_path / d / "refmac.log").unlink()
    with pytest.raises(paired.FreeFlagUnread, match="no refinement log"):
        paired.free_set_interval(a, b, ra, rb)


def test_two_arms_refined_with_different_free_values_are_not_compared(
        tmp_path):
    a, b, ra, rb, _n = _pair(tmp_path, free_value=1, minority_value=1,
                             told=0, switched_to=1)
    _log(tmp_path / "b", told=0)
    with pytest.raises(paired.FreeFlagUnread, match="different free-flag"):
        paired.free_set_interval(a, b, ra, rb)


def test_a_class_holding_most_reflections_is_not_a_free_set(tmp_path):
    """The log names 0 and no switch, while class 0 holds most of the
    reflections: refused, not computed over the working set."""
    a, b, ra, rb, _n = _pair(tmp_path, free_value=0, minority_value=1,
                             told=0)
    with pytest.raises(paired.FreeFlagUnread, match="not a minority"):
        paired.free_set_interval(a, b, ra, rb)


def test_the_overfitting_gap_uses_the_free_value_refmac_used(tmp_path):
    a, b, _ra, _rb, n_free = _pair(tmp_path, free_value=1, minority_value=1,
                                   told=0, switched_to=1)
    gap = paired.overfit_gap_interval(a, b, resamples=200)
    assert gap["n_free"] == n_free, (gap.get("n_free"), n_free)
    assert gap["free_flag"]["value"] == 1


def test_refmac_s_own_log_names_the_value_it_switched_to(tmp_path):
    """REFMAC itself, at zero cycles, on the synthetic model and its data
    with every free flag inverted so that class 0 holds most reflections:
    the log reader returns 1, the value REFMAC switched to."""
    if not (ccp4.find_program("refmac5") or shutil.which("refmac5")):
        pytest.skip("NOT RUN, not a pass: refmac5 is not installed")
    if not (SYNTH.is_file() and SYNTH_MTZ.is_file()):
        pytest.skip("NOT RUN, not a pass: the synthetic fixture has not "
                    "been generated")
    m = gemmi.read_mtz_file(str(SYNTH_MTZ))
    col = m.column_with_label("FreeR_flag")
    fl = np.asarray(col.array).copy()
    assert set(np.unique(fl)) == {0.0, 1.0}
    data = np.array(m, copy=True)
    data[:, m.column_labels().index("FreeR_flag")] = 1.0 - fl
    m.set_data(data)
    inv = tmp_path / "in" / "inverted.mtz"
    inv.parent.mkdir()
    m.write_to_file(str(inv))
    res = refmac.run(str(SYNTH), str(inv), str(tmp_path / "out"), ncyc=0,
                     require_ligands_preserved=False)
    got = paired.free_flag_used(res["log"])
    assert got["told"] == 0 and got["switched_to"] == 1, got
    assert got["value"] == 1


# ------------------------------------------------------- the fallback's reach

def _state(r_free, maps):
    return {"global_fit": {"recalculated": {
        "r_free": {"status": "MEASURED", "value": r_free},
        "map_coefficients": ({"status": "MEASURED", "value": maps}
                             if maps else
                             {"status": "NOT MEASURED", "value": None,
                              "reason": "none in this fixture"})}}}


def test_the_fallback_applies_only_where_a_definition_was_compared(tmp_path):
    # Compared and none reproduces: the printed values are far from both.
    a, b, ra, rb, _n = _pair(tmp_path / "far", free_value=0,
                             minority_value=0, told=0)
    value, source = driver.pair_interval(_state(ra + 0.05, a),
                                         _state(rb + 0.05, b))
    assert value == driver.r_free_fallback_bar() and source["fallback"]
    # No definition could be read: no bar.
    a, b, ra, rb, _n = _pair(tmp_path / "unread", free_value=0,
                             minority_value=0, told=0,
                             amplitude_label="OBS_NOBODY_USES")
    value, source = driver.pair_interval(_state(ra, a), _state(rb, b))
    assert value is None and not driver._is_fallback(source), source
    # No map coefficients: no bar.
    value, source = driver.pair_interval(_state(ra, None), _state(rb, None))
    assert value is None and not driver._is_fallback(source), source


def test_an_exception_in_the_interval_is_recorded_and_not_a_bar(
        tmp_path, monkeypatch):
    def boom(*a, **k):
        raise OSError("planted inside the interval computation")
    monkeypatch.setattr(paired, "free_set_interval", boom)
    value, source = driver.pair_interval(_state(0.2713, "a.mtz"),
                                         _state(0.2714, "b.mtz"))
    assert value is None and not driver._is_fallback(source), source
    assert "planted" in source["exception"]


def _run_one_cycle(tmp_path, monkeypatch, free_set_interval):
    H = _load("test_orchestrate_driver")
    seq = [H.decision()]
    H.patch(monkeypatch, resolved=H.stub_resolved(),
            states=[H.brief(H.SYNTH, maps_out="planted.mtz"),
                    H.brief(H.SYNTH, maps_out="planted.mtz")])
    monkeypatch.setattr(paired, "free_set_interval", free_set_interval)
    driver.run(str(H.SYNTH), lambda s, rows: seq.pop(0) if seq else None,
               str(tmp_path / "run"), reflections=str(SYNTH_MTZ),
               secondary=False)
    rows = [json.loads(x) for x in (tmp_path / "run" / "decision_log.jsonl")
            .read_text().splitlines() if x.strip()]
    md = (tmp_path / "run" / "DECISION_LOG.md").read_text()
    return rows, md


def test_an_exception_in_the_interval_leaves_the_cycle_not_judged(
        tmp_path, monkeypatch):
    def boom(*a, **k):
        raise OSError("planted inside the interval computation")
    rows, md = _run_one_cycle(tmp_path, monkeypatch, boom)
    r = rows[0]
    assert r["outcome"] == driver.NOT_JUDGED, (r["outcome"], r["why"])
    assert "planted" in r["why"]
    assert r["r_free_interval"]["value"] is None
    assert not r.get("r_free_bar_fallback"), r.get("r_free_bar_fallback")
    assert r["r_free_interval_exceptions"][0]["pair"] == "this cycle's pair"
    assert "RAISED, so NOT JUDGED" in md


def _none_reproduces(*a, **k):
    """A pair compared on one definition, none reproducing the printed
    R-free: the case the fallback bar is for."""
    return {"interval": None, "by_definition": {"FC_ALL_LS": {
        "n_shared_free": 120, "discrepancy_against_printed_coarse": 0.0123,
        "discrepancy_against_printed_fine": 0.0121,
        "reproduces_the_printed_value": False}},
        "undecided_because": ("no calculated-amplitude definition "
                              "reproduced the R-free REFMAC printed")}


def test_a_decision_on_the_fallback_says_so_in_its_reason_log_and_question(
        tmp_path, monkeypatch):
    rows, md = _run_one_cycle(tmp_path, monkeypatch, _none_reproduces)
    r = rows[0]
    assert r["outcome"] in (driver.ACCEPTED, driver.ROLLED_BACK), r["why"]
    assert "this cycle's pair" in r["r_free_bar_fallback"]["pairs"]
    assert "FALLBACK" in r["why"], r["why"]
    line = next(x for x in md.splitlines()
                if x.startswith(f"**{r['outcome']}.**"))
    assert "FALLBACK" in line, line
    why, _facts, _gaps = questions.attempt_evidence([r])
    assert any("FALLBACK" in w for w in why), why


def test_the_run_s_input_pair_gets_the_fallback_only_in_its_case(
        tmp_path, monkeypatch):
    """The pair between the run's input and the cycle's model is given the
    labelled fallback where none reproduces, and the exception's record
    (no bar) where the computation raises."""
    H = _load("test_orchestrate_driver")
    for tag, fn in (("none", _none_reproduces), ("raises", None)):
        def boom(*a, **k):
            raise OSError("planted")
        seq = [H.decision()]
        H.patch(monkeypatch, resolved=H.stub_resolved(),
                states=[H.brief(H.SYNTH, maps_out="planted.mtz"),
                        H.brief(H.SYNTH, maps_out="planted.mtz")])
        monkeypatch.setattr(paired, "free_set_interval", fn or boom)
        out = tmp_path / tag
        driver.run(str(H.SYNTH), lambda s, rows: seq.pop(0) if seq else None,
                   str(out), reflections=str(SYNTH_MTZ), secondary=False)
        r = json.loads((out / "decision_log.jsonl").read_text()
                       .splitlines()[0])
        ag = r["r_free_against_input"]
        if tag == "none":
            assert ag["interval_is_fallback"] is True, ag
            assert ag["interval"] == driver.r_free_fallback_bar()
            assert ("the run's input against this cycle's model"
                    in r["r_free_bar_fallback"]["pairs"])
        else:
            assert ag["interval"] is None and not ag.get(
                "interval_is_fallback"), ag
            assert "planted" in ag["interval_source"]["exception"]


# --------------------------------------------- the twin's fallback, labelled

def test_the_twin_s_fallback_bar_is_labelled_in_its_comparison_and_log(
        tmp_path, monkeypatch):
    """A hand correction judged against its paired twin, every pair's bar
    the fallback: the twin's R-free comparisons say the bar is the
    fallback, the readable log flags both twin intervals, and the kept
    correction's reason names it."""
    T = _load("test_paired_twin_judge")
    H = _load("test_orchestrate_driver")
    H.patch(monkeypatch, resolved=T._resolved(H, "write"),
            states=[H.brief(H.SYNTH, clashscore=5.0),
                    H.brief(H.SYNTH, clashscore=5.0)])
    T._contact_lists(monkeypatch)
    monkeypatch.setattr(composition, "agreement",
                        lambda model, s: {"agrees": True, "summary": "stub"})
    fb = driver.r_free_fallback_source("planted: none reproduced",
                                       {"FC_ALL_LS": {"n_shared_free": 9}})
    monkeypatch.setattr(driver, "pair_interval",
                        lambda a, b: (fb["bar"], copy.deepcopy(fb)))
    row = driver.iterate(str(H.SYNTH), H.decision(), str(tmp_path / "it"),
                         state_before=H.brief(H.SYNTH, clashscore=5.0),
                         secondary=True, iteration=1)
    comps = (((row["verdict"].get("declared_composition") or {})
              .get("paired_twin") or {}).get("comparisons") or {})
    for k in ("r_free_against_twin", "twin_r_free_against_input"):
        assert comps[k].get("bar_is_fallback") is True, comps.get(k)
    assert "the paired twin against the corrected model" in \
        row["r_free_bar_fallback"]["pairs"]
    if row["outcome"] == driver.ACCEPTED:
        assert "FALLBACK" in row["why"], row["why"]
    log = tmp_path / "log.jsonl"
    log.write_text(json.dumps(row, default=str) + "\n")
    md = driver._render(str(log), str(tmp_path / "log.md"),
                        {"criteria": {"accept_a_cycle_when": {}},
                         "required_criteria": []})
    md = md if isinstance(md, str) and "Decision log" in md else \
        (tmp_path / "log.md").read_text()
    assert md.count("(FALLBACK)") == 2, md[:2000]
