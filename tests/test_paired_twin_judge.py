# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""Criteria version 10: a correction toward the declared component is
judged against its paired twin.

The twin is the cycle's input through the identical coordinates-only local
refinement without the correction, which the operation runs beside the
correction (its `paired_baseline`). The decision loop measures the twin's
written model with the judge's own instruments (`driver.paired_twin`), and
the cycle is kept when the corrected model agrees with its declared
component, against the twin R-free is not worse beyond that pair's interval
and the clashscore is not higher by more than 1.0, and the twin against the
cycle's input meets the same two bars. A twin that cannot be measured
leaves the cycle NOT JUDGED. A deciding difference within 0.1 of a
clashscore bar or 0.0001 of an R-free bar is labelled AT_THE_BAR.

The judge arms need nothing. The driver arms use the stub harness of
`tests/test_orchestrate_driver.py`: every figure is a state brief built
here, and the operation is a stub that writes a model and, where an arm
asks, a paired baseline. Each driver arm's figures are chosen so that the
version 9 rule (input against corrected model) reaches the other outcome,
so the arm fails on a judge that ignores the twin.

Every measurement here carries MolProbity's contact list, empty, and every
correction names the atoms it moved, so the local contact check counts
none on either model and decides nothing in these arms; its own arms are
in `tests/test_local_contact_check.py`.
"""
from __future__ import annotations

import copy
import importlib.util
import json
import pathlib

import pytest

from depverdict.orchestrate import driver
from depverdict.refine import composition, cycle

HERE = pathlib.Path(__file__).resolve().parent


#: The atoms a stub correction names as moved.
MOVED = {"chain": "A", "seqid": 1, "icode": "", "code": "VAL",
         "atoms": ["CB", "CG1", "CG2", "HB"]}


def _m(clash=3.0, rfree=0.2500, **kw):
    out = {"clashscore": clash, "rotamer_outlier_percent": 2.0,
           "clashing_pairs": 4, "rotamer_outliers": 2,
           "molprobity_clashes": 10, "ramachandran_outliers": 0,
           "r_free": rfree,
           "secondary_detail": {"molprobity_clashes": {
               "n": 0, "rows_unparsed": 0, "pairs": []}}}
    out.update(kw)
    return out


def _twin(measurement, *, interval_c=0.002, interval_i=0.002, **kw):
    out = {"ran": True, "same_keywords": True, "measurement": measurement,
           "interval_against_corrected": interval_c,
           "interval_against_input": interval_i,
           "moved_atoms": dict(MOVED)}
    out.update(kw)
    return out


def _judge(before, after, twin, agrees=True, interval=0.002):
    return cycle.judge(before, after, r_free_interval=interval,
                       require=cycle.PRIMARY_CRITERIA,
                       declared_composition={"agrees": agrees},
                       paired_twin=twin)


# ----------------------------------------------------------- the judge

def test_a_correction_whose_twin_explains_the_change_is_kept():
    """Input 5.0, twin 5.8, corrected 6.2: the cycle's own pair rises 1.2,
    past the bar, and the twin accounts for 0.8 of it; the correction adds
    0.4 against its twin. Kept, with the input comparison reported."""
    v = _judge(_m(5.0), _m(6.2), _twin(_m(5.8)))
    assert v["accepted"] is True and not v["not_judged"], v["reasons"]
    assert v["verdicts"]["clashscore_against_twin"] == "PASS"
    assert v["verdicts"]["twin_clashscore_against_input"] == "PASS"
    assert v["verdicts"]["clashscore"] == "ADVISORY", v["verdicts"]
    assert v["declared_composition"]["at_the_bar"] == []
    pt = v["declared_composition"]["paired_twin"]
    assert pt["comparisons"]["clashscore_against_twin"]["change"] == 0.4


def test_a_correction_that_worsens_clashscore_against_its_twin_rolls_back():
    """Input 5.0, twin 3.8, corrected 5.2: the cycle's own pair rises 0.2,
    and the correction adds 1.4 against the same refinement without it."""
    v = _judge(_m(5.0), _m(5.2), _twin(_m(3.8)))
    assert v["accepted"] is False and not v["not_judged"]
    assert v["failed_criteria"] == ["clashscore_against_twin"], v


def test_a_twin_that_worsens_the_input_rolls_the_cycle_back():
    """The refinement alone worsens the input past a bar, on either
    quantity: the cycle is rolled back whatever the correction adds."""
    v = _judge(_m(3.0), _m(3.8), _twin(_m(4.3)))
    assert v["accepted"] is False and not v["not_judged"]
    assert v["failed_criteria"] == ["twin_clashscore_against_input"], v
    r = _judge(_m(rfree=0.2500), _m(rfree=0.2505), _twin(_m(rfree=0.2530)))
    assert r["accepted"] is False and not r["not_judged"]
    assert r["failed_criteria"] == ["twin_r_free_against_input"], r


@pytest.mark.parametrize("twin,why", [
    (None, "no paired twin was supplied"),
    ({"ran": False, "why_not": "RefmacFailed: a test"}, "did not run"),
    ({"ran": True, "same_keywords": True, "why_not": "no state"},
     "was not measured"),
    (_twin(_m(), same_keywords=False), "not shown to be"),
    (_twin(_m(), same_keywords=None), "not shown to be"),
])
def test_an_unmeasurable_twin_is_not_judged_and_never_a_pass(twin, why):
    v = _judge(_m(), _m(), twin)
    assert v["accepted"] is False and v["not_judged"] is True, v
    assert "paired_twin" in v["required_but_not_compared"], v
    assert any(why in r for r in v["reasons"]), v["reasons"]


def test_a_twin_comparison_that_cannot_be_made_is_not_judged():
    """The twin ran, but a quantity the rule compares is absent from it,
    or a rise against it has no interval: NOT JUDGED, never a pass."""
    no_clash = _m()
    del no_clash["clashscore"]
    v = _judge(_m(), _m(), _twin(no_clash))
    assert v["not_judged"] is True and v["accepted"] is False, v
    assert "clashscore_against_twin" in v["required_but_not_compared"]
    w = _judge(_m(rfree=0.2500), _m(rfree=0.2512),
               _twin(_m(rfree=0.2500), interval_c=None))
    assert w["not_judged"] is True, w["reasons"]
    assert "r_free_against_twin" in w["required_but_not_compared"]


def test_a_twin_measured_by_another_molprobity_copy_is_not_judged():
    a = {"label": "ccp4", "suite": "CCP4", "version": "9.0.015"}
    b = {"label": "phenix", "suite": "Phenix", "version": "2.2.1"}
    v = _judge(_m(molprobity_copy=a), _m(molprobity_copy=a),
               _twin(_m(molprobity_copy=b)))
    assert v["not_judged"] is True and v["accepted"] is False, v
    assert "clashscore_against_twin" in v["required_but_not_compared"]


@pytest.mark.parametrize("after,twin,keep,label", [
    (_m(6.0), _m(5.0), True, "clashscore_against_twin"),
    (_m(6.05), _m(5.00), False, "clashscore_against_twin"),
    (_m(5.90), _m(5.00), True, "clashscore_against_twin"),
    (_m(rfree=0.2420), _m(rfree=0.2400), True, "r_free_against_twin"),
    (_m(rfree=0.2421), _m(rfree=0.2400), False, "r_free_against_twin"),
])
def test_a_decision_at_the_bar_is_labelled_on_both_sides(after, twin, keep,
                                                         label):
    v = _judge(_m(5.0), after, _twin(twin))
    assert v["accepted"] is keep and not v["not_judged"], v["reasons"]
    assert v["declared_composition"]["at_the_bar"] == [label], v
    assert any(r.endswith("AT_THE_BAR") for r in v["reasons"])


def test_a_difference_away_from_the_bar_is_not_labelled():
    for after in (_m(5.85), _m(4.0)):
        v = _judge(_m(5.0), after, _twin(_m(5.0)))
        assert v["declared_composition"]["at_the_bar"] == [], v


def test_a_difference_equal_to_the_bar_in_printed_digits_is_not_beyond_it():
    """R-free printed to four decimals: 0.2403 against 0.2400 is a rise of
    0.0003 in the printed digits and as a binary subtraction a hair more.
    Against an interval of 0.0003 it is not beyond it, and is AT_THE_BAR."""
    assert 0.2403 - 0.2400 > 0.0003
    v = _judge(_m(rfree=0.2400), _m(rfree=0.2403),
               _twin(_m(rfree=0.2400), interval_c=0.0003, interval_i=0.0003))
    assert v["verdicts"]["r_free_against_twin"] == "PASS", v["reasons"]
    assert "r_free_against_twin" in v["declared_composition"]["at_the_bar"]


def test_a_cycle_judged_under_another_rule_is_unchanged_by_a_twin():
    """The twin is read only by the rule for a correction toward the
    declared component: every other judgement is identical with and
    without one."""
    for kw in ({}, {"refinement": True}, {"standard_geometry": True}):
        plain = cycle.judge(_m(3.0), _m(3.5), r_free_interval=0.002,
                            require=cycle.PRIMARY_CRITERIA, **kw)
        withtw = cycle.judge(_m(3.0), _m(3.5), r_free_interval=0.002,
                             require=cycle.PRIMARY_CRITERIA,
                             paired_twin=_twin(_m(1.0)), **kw)
        assert json.dumps(plain, sort_keys=True, default=str) == \
            json.dumps(withtw, sort_keys=True, default=str)
        assert plain["declared_composition"] is None


# --------------------------------------------------------- through the driver

def _H():
    spec = importlib.util.spec_from_file_location(
        "test_orchestrate_driver", HERE / "test_orchestrate_driver.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def _resolved(H, baseline="write"):
    sites = [{"chain": "A", "seqid": 1, "kind": "residue"}]

    def call(**kw):
        rec = H.stub_call(**kw)
        rec["corrects_toward"] = sites
        rec["moved_atoms"] = dict(MOVED)
        if baseline == "write":
            twin = pathlib.Path(kw["out_dir"]) / "paired_baseline" / "t.cif"
            H.write_moved(kw["model"], twin, shift=0.0)
            rec["paired_baseline"] = {"ran": True, "xyzout": str(twin),
                                      "same_keywords": True}
        elif baseline == "missing_file":
            rec["paired_baseline"] = {
                "ran": True, "same_keywords": True,
                "xyzout": str(pathlib.Path(kw["out_dir"]) / "gone.cif")}
        elif baseline is not None:
            rec["paired_baseline"] = dict(baseline)
        return rec
    r = copy.deepcopy(H.stub_resolved(fn=call))
    r["record"]["claim"] = "declared_composition"
    return r


def _contact_lists(monkeypatch):
    """MolProbity's contact list recorded on every model, empty, so the
    local contact check counts none on either model."""
    for fn in ("clashing_pairs", "rotamer_outliers", "molprobity_clashes",
               "ramachandran_outliers"):
        monkeypatch.setattr(cycle, fn, lambda model, copy=None: {
            "n": 0, "rows_unparsed": 0, "pairs": []})


def _cycle(tmp_path, monkeypatch, *, before, after, twin,
           baseline="write", secondary=True):
    """One cycle through `driver.iterate`: `before` handed in, then the
    driver asks for the corrected model's state and the twin's."""
    H = _H()
    H.patch(monkeypatch, resolved=_resolved(H, baseline),
            states=[after] + ([twin] if twin is not None else []))
    _contact_lists(monkeypatch)
    monkeypatch.setattr(composition, "agreement",
                        lambda model, s: {"agrees": True, "summary": "stub"})
    # `raising=False`: on a driver without the twin the arm then fails on
    # its outcome rather than on the missing name.
    monkeypatch.setattr(driver, "pair_interval",
                        lambda a, b: (0.002, {"from": "a test"}),
                        raising=False)
    return driver.iterate(str(H.SYNTH), H.decision(),
                          str(tmp_path / "it"), state_before=before,
                          secondary=secondary, r_free_interval=0.0030,
                          iteration=1)


def test_the_driver_keeps_a_correction_its_twin_explains(tmp_path,
                                                         monkeypatch):
    H = _H()
    row = _cycle(tmp_path, monkeypatch,
                 before=H.brief(H.SYNTH, clashscore=5.0),
                 after=H.brief(H.SYNTH, clashscore=6.2),
                 twin=H.brief(H.SYNTH, clashscore=5.8))
    assert row["outcome"] == driver.ACCEPTED, row["why"]
    assert row["paired_twin"]["measured"] is True
    assert row["paired_twin"]["measurement"]["clashscore"] == 5.8
    # Version 10 introduced the twin rule and versions 11 and 12 keep it
    # unchanged, changing only the rule for a correction by zone
    # refinement.
    # Version 13 changed only the rule for a refinement; version 14 adds
    # a bar on R-free against the run's input for every operation;
    # version 15 changes only what the budget counts.
    assert row["verdict"]["criteria_version"] == 15


def test_the_driver_rolls_back_a_correction_worse_than_its_twin(
        tmp_path, monkeypatch):
    H = _H()
    row = _cycle(tmp_path, monkeypatch,
                 before=H.brief(H.SYNTH, clashscore=5.0),
                 after=H.brief(H.SYNTH, clashscore=5.2),
                 twin=H.brief(H.SYNTH, clashscore=3.8))
    assert row["outcome"] == driver.ROLLED_BACK, row["why"]
    assert row["verdict"]["failed_criteria"] == ["clashscore_against_twin"]
    assert "higher than its paired twin's" in row["why"]


@pytest.mark.parametrize("q,b,a,t,failed", [
    ("clashscore", 3.0, 3.8, 4.3, "twin_clashscore_against_input"),
    ("r_free", 0.2500, 0.2505, 0.2535, "twin_r_free_against_input")])
def test_the_driver_rolls_back_where_the_twin_worsens_the_input(
        tmp_path, monkeypatch, q, b, a, t, failed):
    H = _H()
    row = _cycle(tmp_path, monkeypatch,
                 before=H.brief(H.SYNTH, **{q: b}),
                 after=H.brief(H.SYNTH, **{q: a}),
                 twin=H.brief(H.SYNTH, **{q: t}))
    assert row["outcome"] == driver.ROLLED_BACK, row["why"]
    assert row["verdict"]["failed_criteria"] == [failed], row["verdict"]


@pytest.mark.parametrize("baseline,twin_clash", [
    (None, 4.20), ({"ran": False, "why_not": "RefmacFailed: a test"}, 4.20),
    ("missing_file", 4.20),
    ({"ran": True, "same_keywords": False, "xyzout": None}, 4.20),
    ("write", None)])
def test_the_driver_does_not_judge_a_correction_whose_twin_is_unmeasured(
        tmp_path, monkeypatch, baseline, twin_clash):
    H = _H()
    row = _cycle(tmp_path, monkeypatch, before=H.brief(H.SYNTH),
                 after=H.brief(H.SYNTH),
                 twin=H.brief(H.SYNTH, clashscore=twin_clash),
                 baseline=baseline)
    assert row["outcome"] == driver.NOT_JUDGED, (row["outcome"], row["why"])
    assert row["kept"] is False


def test_the_driver_does_not_judge_a_correction_without_a_contact_list(
        tmp_path, monkeypatch):
    """The figures of the kept arm above, with the secondary counts not
    measured: MolProbity's contact list is not recorded, so the contacts at
    the moved atoms cannot be counted and the cycle is NOT JUDGED."""
    H = _H()
    row = _cycle(tmp_path, monkeypatch,
                 before=H.brief(H.SYNTH, clashscore=5.0),
                 after=H.brief(H.SYNTH, clashscore=6.2),
                 twin=H.brief(H.SYNTH, clashscore=5.8), secondary=False)
    assert row["outcome"] == driver.NOT_JUDGED, (row["outcome"], row["why"])
    assert "local_contacts_against_twin" in \
        row["verdict"]["required_but_not_compared"], row["verdict"]


def test_the_driver_labels_a_decision_at_the_bar_in_the_row_and_the_log(
        tmp_path, monkeypatch):
    H = _H()
    states = [H.brief(H.SYNTH, clashscore=5.0),
              H.brief(H.SYNTH, clashscore=6.0),
              H.brief(H.SYNTH, clashscore=5.0)]
    H.patch(monkeypatch, resolved=_resolved(H), states=states)
    _contact_lists(monkeypatch)
    monkeypatch.setattr(composition, "agreement",
                        lambda model, s: {"agrees": True, "summary": "stub"})
    # `raising=False`: on a driver without the twin the arm then fails on
    # its outcome rather than on the missing name.
    monkeypatch.setattr(driver, "pair_interval",
                        lambda a, b: (0.002, {"from": "a test"}),
                        raising=False)
    seq = [H.decision()]
    driver.run(str(H.SYNTH), lambda s, rows: seq.pop(0) if seq else None,
               str(tmp_path / "run"), reflections="data.mtz",
               secondary=True, r_free_interval=0.0030)
    rows = [json.loads(x) for x in (tmp_path / "run" / "decision_log.jsonl")
            .read_text().splitlines() if x.strip()]
    assert rows[0]["outcome"] == driver.ACCEPTED, rows[0]["why"]
    assert rows[0]["at_the_bar"] == ["clashscore_against_twin"]
    assert "AT_THE_BAR" in rows[0]["why"]
    log = (tmp_path / "run" / "DECISION_LOG.md").read_text()
    assert "**AT_THE_BAR**: clashscore_against_twin" in log, log[-3000:]
    assert "**Paired twin, measured by the judge**" in log


# ----------------------------------------------------- the added contacts

def test_the_contacts_added_against_the_twin_are_named():
    def meas(pairs, unparsed=0):
        return {"secondary_detail": {"molprobity_clashes": {
            "n": len(pairs), "rows_unparsed": unparsed, "pairs": pairs}}}
    shared = ["A/9 LEU CD1", "A/12 VAL CG2", 0.45]
    new = ["A/3 THR OG1", "B/1 LIG C7", 0.471]
    got = driver.contact_difference(meas([shared]), meas([shared]),
                                    meas([shared, new]))
    assert got["listed"] is True and got["net_against_twin"] == 1
    assert got["added_against_twin"] == [
        {"atoms": sorted(new[:2]), "overlap_A": 0.471}]
    assert got["gone_against_twin"] == []
    none = driver.contact_difference(meas([shared]), {}, meas([shared]))
    assert none["listed"] is False and "not recorded" in none["why_not"]
    bad = driver.contact_difference(meas([shared]), meas([shared], 2),
                                    meas([shared]))
    assert bad["listed"] is False and "could not be parsed" in bad["why_not"]


def test_molprobity_s_count_carries_its_members(monkeypatch):
    from depverdict.validate import molprobity as mp
    monkeypatch.setattr(mp, "clash_pairs", lambda model, **kw: {
        "state": "MEASURED", "n_pairs": 1, "rows_unparsed": 0,
        "pairs": [{"overlap": 0.436, "atoms_at": [("A", 3, "OG1"),
                                                  ("B", 1, "C7")],
                   "residues": ["A/THR3", "B/LIG1"], "altloc": ["", "A"]}]})
    got = cycle.molprobity_clashes("m.cif")
    assert got["n"] == 1
    assert got["pairs"] == [["A/3 THR OG1", "B/1 LIG C7 alt A", 0.436]]
