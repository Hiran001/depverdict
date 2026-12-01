#!/usr/bin/env python3
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""One copy of MolProbity measures, chosen by the report's version.

A machine can carry two installations of MolProbity's programs, one in
CCP4 and one in Phenix, and the two are different builds that need not
give one model the same clashscore. A wwPDB validation report states
the build behind its own numbers, so the copy that measures is the one
whose version agrees with the report's, the choice is recorded in every
measurement, and a before and an after measured by different copies
are not compared.

The controls:

  The report's version is read by the package's own reader, from the
  `program` element named `molprobity`, and an absent, ambiguous or
  unparseable statement is NOT READ rather than a version.

  Two fake installations, one per suite, carry their versions on disk
  as the real ones do. Their runners print different clashscores,
  `7.29` and `7.42`, so a number in a record says which copy produced
  it. A report naming `Phenix2.2` selects the Phenix copy and its
  number; no report, an unreadable report, a report naming another
  release and a report naming no suite release all select the fallback,
  and say why. Version components are compared as numbers, so `2.20`
  does not agree with `2.2`.

  Every measurement names its copy: the gate's, the state record's,
  the contact list's, the rotamer evaluator's and the cycle's. The gate
  runs both models with one copy. Two measurements from two copies are
  NOT_JUDGED by `compare`, whether the number rose or fell, while the
  same copy still gives ACCEPT and REFUSE. A cycle whose before and
  after name different copies, or where one side carries MolProbity
  numbers and names no copy, is not judged and not accepted; one whose
  records name no copy on either side is judged as before and the
  record says the check could not be made.

  The driver carries the copy from the state brief into the cycle
  record and runs the secondary MolProbity counts with it, so the guard
  is reached from the driver's own path.

  On this machine, where both installations are present, each copy is
  found with the version its installation states, the version read
  from disk agrees with the one `phenix.version` prints, and each copy
  runs on the synthetic model and is named in the record. Where either
  is absent that arm declares it did not run.
"""
from __future__ import annotations

import pathlib
import shutil
import subprocess
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from depverdict import ccp4, phenix                            # noqa: E402
from depverdict.diagnose.valreport import ValidationReport     # noqa: E402
from depverdict.orchestrate import driver, state               # noqa: E402
from depverdict.refine import cycle                            # noqa: E402
from depverdict.validate import molprobity as MP               # noqa: E402

SYNTH = ROOT / "tests" / "synthetic" / "synthetic.cif"

#: The programs each fake installation ships, named literally so that the
#: fixture does not depend on the module under test.
PROGRAMS = ("molprobity.clashscore", "molprobity.rotalyze",
            "molprobity.ramalyze")

#: What each fake copy prints, different per copy so that a number in a
#: record identifies the copy that produced it.
PRINTS = {"ccp4": {"clashscore": "7.29", "rotamers": "1.85",
                   "version": "2026.11.dev27+unknown"},
          "phenix": {"clashscore": "7.42", "rotamers": "2.67",
                     "version": "2026.9.dev4+unknown"}}


# --------------------------------------------------------------- fixtures

def _report(tmp_path, *versions, name="molprobity") -> str:
    """A validation report XML carrying one `program` element per version."""
    progs = "".join(
        f'<program name="{name}" version="{v}" '
        f'properties="clashscore,percent-rota-outliers"/>' for v in versions)
    xml = ('<?xml version="1.0"?><wwPDB-validation-information>'
           '<programs><program name="validation-pipeline" version="2.51" '
           'properties="pdbid"/>' + progs + '</programs>'
           '<Entry pdbid="TEST" PDB-resolution="2.00" clashscore="7.42"/>'
           '</wwPDB-validation-information>')
    p = tmp_path / f"report_{len(list(tmp_path.glob('report_*')))}.xml"
    p.write_text(xml)
    return str(p)


def _exe(p: pathlib.Path) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("#!/bin/sh\nexit 0\n")
    p.chmod(0o755)


def _fake_runner(suite: str, calls: list):
    """A suite's runner, printing what that copy prints."""
    said = PRINTS[suite]

    def run(argv, timeout=None, cwd=None, **kw):
        calls.append((suite, [str(a) for a in argv]))
        prog = pathlib.Path(str(argv[0])).name
        if "--version" in argv:
            out = said["version"] + "\n"
        elif prog == "molprobity.clashscore":
            out = ("Bad Clashes >= 0.4 Angstrom:\n"
                   " A 144  GLU  HA   A 144  GLU  OE1 :0.601\n"
                   f"clashscore = {said['clashscore']}\n")
        elif prog == "molprobity.rotalyze":
            out = ("residue:occupancy:score%:chi1:chi2:chi3:chi4:"
                   "evaluation:rotamer\n"
                   " A  10  LEU:1.00:0.1:62.0:180.0:::OUTLIER:OUTLIER\n"
                   f"SUMMARY: {said['rotamers']}% outliers "
                   f"(Goal: < 0.3%)\n")
        elif prog == "molprobity.ramalyze":
            out = (" A  10  LEU:1.00:-60.0:120.0:OUTLIER:General\n"
                   "SUMMARY: 100 Favored, 2 Allowed, 1 Outlier out of "
                   "103 residues\n")
        else:
            out = ""
        return (subprocess.CompletedProcess(argv, 0, out, ""),
                f"{suite} runner")
    return run


def _install(tmp_path, monkeypatch, *, phenix_version="2.2.1-6174"):
    """Two installations, laid out as the real ones are, and their runners."""
    c = tmp_path / "ccp4-9"
    for prog in PROGRAMS:
        _exe(c / "bin" / prog)
    (c / "bin" / "ccp4.setup-sh").write_text("# setup\n")
    (c / "lib" / "ccp4").mkdir(parents=True)
    (c / "lib" / "ccp4" / "MAJOR_MINOR").write_text("9.0.015\n")
    ph = tmp_path / f"phenix-{phenix_version}"
    for prog in PROGRAMS:
        _exe(ph / "phenix_bin" / prog)
    (ph / "phenix_env.sh").write_text(
        f"#!/bin/sh\nexport PHENIX={ph}\n"
        f"export PHENIX_VERSION={phenix_version}\n")
    monkeypatch.setattr(shutil, "which", lambda *a, **k: None)
    monkeypatch.setattr(ccp4, "root", lambda: c)
    monkeypatch.setattr(phenix, "root", lambda: ph)
    for k in ("CCP4", "CINCL", "PHENIX"):
        monkeypatch.delenv(k, raising=False)
    calls: list = []
    monkeypatch.setattr(ccp4, "run", _fake_runner("ccp4", calls))
    monkeypatch.setattr(phenix, "run", _fake_runner("phenix", calls))
    return {"ccp4": c, "phenix": ph, "calls": calls}


@pytest.fixture
def two_copies(tmp_path, monkeypatch):
    return _install(tmp_path, monkeypatch)


def _copy(suite, root, version):
    return {"suite": suite, "root": root, "version": version,
            "label": f"{suite} {version}",
            "programs": {"molprobity.clashscore":
                         f"{root}/bin/molprobity.clashscore",
                         "molprobity.rotalyze":
                         f"{root}/bin/molprobity.rotalyze"}}


A = _copy("ccp4", "/opt/ccp4-9", "9.0.015")
B = _copy("phenix", "/opt/phenix-2.2.1", "2.2.1-6174")


# ------------------------------------------------- the report's version

def test_the_report_reader_states_the_molprobity_version(tmp_path):
    rep = _report(tmp_path, "4-5-2 with Phenix2.2")
    progs = ValidationReport(rep).programs()
    assert {"name": "molprobity", "version": "4-5-2 with Phenix2.2",
            "supplies": ["clashscore", "percent-rota-outliers"]} in progs
    got = MP.report_molprobity_version(rep)
    assert got["state"] == "READ" and got["version"] == "4-5-2 with Phenix2.2"

    none = MP.report_molprobity_version(_report(tmp_path, name="eds"))
    assert none["state"] == "NOT READ" and none["version"] is None
    assert "no `program` element named molprobity" in none["why"]

    two = MP.report_molprobity_version(
        _report(tmp_path, "4-5-2 with Phenix2.2", "4-5-2 with Phenix2.0"))
    assert two["state"] == "NOT READ" and two["version"] is None
    assert "2 different" in two["why"]

    junk = tmp_path / "junk.xml"
    junk.write_text("this is not a report")
    bad = MP.report_molprobity_version(str(junk))
    assert bad["state"] == "NOT READ" and bad["version"] is None

    assert MP.report_molprobity_version(None)["state"] == "NOT SUPPLIED"


# ------------------------------------------------------ finding copies

def test_each_installation_is_a_copy_with_its_version(two_copies):
    found = MP.copies()
    assert [c["suite"] for c in found] == ["ccp4", "phenix"], found
    by = {c["suite"]: c for c in found}
    assert by["ccp4"]["version"] == "9.0.015"
    assert by["phenix"]["version"] == "2.2.1-6174"
    assert by["ccp4"]["programs"]["molprobity.clashscore"] == str(
        two_copies["ccp4"] / "bin" / "molprobity.clashscore")
    assert by["phenix"]["programs"]["molprobity.rotalyze"] == str(
        two_copies["phenix"] / "phenix_bin" / "molprobity.rotalyze")


def test_the_copy_agreeing_with_the_report_is_selected(two_copies, tmp_path):
    sel = MP.select(_report(tmp_path, "4-5-2 with Phenix2.2"))
    assert sel["suite"] == "phenix" and sel["matches_report"] is True, sel
    assert sel["report_molprobity_version"]["version"] == \
        "4-5-2 with Phenix2.2"
    verdicts = {c["suite"]: c["matches_report"] for c in sel["candidates"]}
    assert verdicts == {"ccp4": False, "phenix": True}, sel["candidates"]

    # The rule is not Phenix-shaped: a report naming the CCP4 release
    # selects CCP4's copy.
    other = MP.select(_report(tmp_path, "4-5-2 with CCP4 9.0"))
    assert other["suite"] == "ccp4" and other["matches_report"] is True


def test_the_fallback_is_fixed_and_says_why(two_copies, tmp_path):
    first = MP.select(None)
    again = MP.select(None)
    assert first["suite"] == "ccp4" and first["matches_report"] is None
    assert MP.copy_identity(first) == MP.copy_identity(again)
    assert "fallback" in first["selected_because"]

    for version, said in (("4-5-2 with Phenix2.3", "differs from"),
                          ("4.02b-467", "names no Phenix or CCP4 release")):
        sel = MP.select(_report(tmp_path, version))
        assert sel["suite"] == "ccp4", (version, sel)
        assert sel["matches_report"] is False, (version, sel)
        assert "fallback" in sel["selected_because"]
        assert any(said in c["why"] for c in sel["candidates"]), (
            version, sel["candidates"])

    junk = tmp_path / "junk.xml"
    junk.write_text("not xml")
    sel = MP.select(str(junk))
    assert sel["suite"] == "ccp4" and sel["matches_report"] is None


@pytest.mark.parametrize("installed, reported, agrees", [
    ("2.2.1-6174", "Phenix2.2", True),
    ("2.20.1-1", "Phenix2.2", False),
    ("2.2.1-6174", "Phenix2.20", False),
    ("2.2.1-6174", "Phenix2.2.1", True),
    ("2.2.1-6174", "Phenix2.2.2", False),
])
def test_version_components_are_compared_as_numbers(
        tmp_path, monkeypatch, installed, reported, agrees):
    _install(tmp_path, monkeypatch, phenix_version=installed)
    sel = MP.select(_report(tmp_path, f"4-5-2 with {reported}"))
    assert (sel["suite"] == "phenix") is agrees, (installed, reported, sel)
    assert sel["matches_report"] is agrees


# ---------------------------------------- the copy reaches the number

def test_every_measurement_names_the_copy_that_ran(two_copies, tmp_path):
    calls = two_copies["calls"]
    rep = _report(tmp_path, "4-5-2 with Phenix2.2")

    m = MP.measure(str(SYNTH), report=rep)
    assert m["clashscore"] == 7.42 and m["rotamer_outlier_percent"] == 2.67
    assert m["molprobity_copy"]["suite"] == "phenix"
    assert m["molprobity_copy"]["version"] == "2.2.1-6174"
    assert m["programs"]["molprobity.clashscore"].startswith(
        str(two_copies["phenix"]))
    assert {s for s, _ in calls} == {"phenix"}, calls

    calls.clear()
    d = MP.measure(str(SYNTH))
    assert d["clashscore"] == 7.29 and d["molprobity_copy"]["suite"] == "ccp4"
    assert d["molprobity_copy"]["version"] == "9.0.015"
    assert {s for s, _ in calls} == {"ccp4"}, calls

    sel = MP.select(rep)
    for rec in (MP.clashscore(str(SYNTH), copy=sel),
                MP.rotamer_outliers(str(SYNTH), copy=sel),
                MP.ramachandran_outliers(str(SYNTH), copy=sel),
                MP.clash_pairs(str(SYNTH), copy=sel)):
        assert rec["molprobity_copy"]["suite"] == "phenix", rec


def test_the_gate_measures_both_models_with_one_copy(two_copies, tmp_path):
    calls = two_copies["calls"]
    g = MP.gate(str(SYNTH), str(SYNTH),
                report=_report(tmp_path, "4-5-2 with Phenix2.2"))
    assert g["verdict"] == MP.ACCEPT, g
    assert g["molprobity_copy"]["suite"] == "phenix"
    assert g["copy_check"]["state"] == MP.SAME
    assert MP.copy_identity(g["before_measurement"]["molprobity_copy"]) == \
        MP.copy_identity(g["after_measurement"]["molprobity_copy"])
    assert {s for s, _ in calls} == {"phenix"}, calls


def test_two_copies_are_not_compared_by_the_gate(two_copies, tmp_path):
    rep = _report(tmp_path, "4-5-2 with Phenix2.2")
    by_ccp4 = MP.measure(str(SYNTH))
    by_phenix = MP.measure(str(SYNTH), report=rep)

    # 7.29 -> 7.42 would be refused, and 7.42 -> 7.29 accepted, if the
    # two numbers were compared. Neither is a change in the model.
    for b, a in ((by_ccp4, by_phenix), (by_phenix, by_ccp4)):
        v = MP.compare(b, a)
        assert v["verdict"] == MP.NOT_JUDGED, v
        assert v["copy_check"]["state"] == MP.DIFFERENT
        assert "NOT a pass" in v["why"]

    # One side names no copy and carries a clashscore: unknown, not judged.
    bare = {k: by_phenix[k] for k in ("clashscore", "rotamer_outlier_percent")}
    v = MP.compare(by_ccp4, bare)
    assert v["verdict"] == MP.NOT_JUDGED
    assert v["copy_check"]["state"] == MP.ONE_SIDED

    # The same copy is still compared, both ways.
    same = MP.measure(str(SYNTH))
    assert MP.compare(by_ccp4, same)["verdict"] == MP.ACCEPT
    risen = dict(same, clashscore=8.02)
    assert MP.compare(by_ccp4, risen)["verdict"] == MP.REFUSE

    # Neither side names a copy: compared, and the record says the check
    # could not be made.
    bare_b = {"clashscore": 3.0, "rotamer_outlier_percent": 1.0}
    v = MP.compare(bare_b, dict(bare_b))
    assert v["verdict"] == MP.ACCEPT
    assert v["copy_check"]["state"] == MP.NOT_RECORDED


# --------------------------------------------------------- one cycle

def _side(copy, clashscore, rot_pct, **more):
    rec = {"clashscore": clashscore, "rotamer_outlier_percent": rot_pct,
           "clashing_pairs": 10, "rotamer_outliers": 5, **more}
    if copy is not None:
        rec["molprobity_copy"] = copy
    return rec


def test_a_cycle_measured_by_two_copies_is_not_judged():
    # Every quantity falls, which would be accepted from one copy.
    j = cycle.judge(_side(B, 7.42, 2.67), _side(A, 7.29, 1.85))
    assert j["accepted"] is False and j["not_judged"] is True, j
    for key in ("clashscore", "rotamer_outlier_percent", "rotamer_outliers"):
        assert j["verdicts"][key] == "NOT_JUDGED", j["verdicts"]
        assert key not in j["compared"]
    assert j["verdicts"]["clashing_pairs"] == "PASS"
    assert j["molprobity_copy_check"]["state"] == MP.DIFFERENT
    assert "one copy of MolProbity" in j["why_not_judged"]

    same = cycle.judge(_side(B, 7.42, 2.67), _side(B, 7.29, 1.85))
    assert same["accepted"] is True and same["not_judged"] is False, same
    assert same["molprobity_copy_check"]["state"] == MP.SAME

    one_sided = cycle.judge(_side(B, 7.42, 2.67), _side(None, 7.29, 1.85))
    assert one_sided["accepted"] is False and one_sided["not_judged"] is True

    unrecorded = cycle.judge(_side(None, 7.42, 2.67), _side(None, 7.29, 1.85))
    assert unrecorded["accepted"] is True, unrecorded
    assert unrecorded["molprobity_copy_check"]["state"] == MP.NOT_RECORDED


def test_a_refinement_measured_by_two_copies_is_not_judged():
    counts = {"molprobity_clashes": 20, "ramachandran_outliers": 1,
              "r_free": 0.250}
    fewer = {"molprobity_clashes": 15, "ramachandran_outliers": 1,
             "r_free": 0.249}
    j = cycle.judge(_side(A, 7.42, 3.0, **counts),
                    _side(B, 7.29, 2.9, **fewer), refinement=True)
    assert j["accepted"] is False and j["not_judged"] is True, j
    assert j["verdicts"]["total_validation_outliers"] == "NOT_JUDGED"
    assert "total_validation_outliers" not in j["compared"]

    ok = cycle.judge(_side(A, 7.42, 3.0, **counts),
                     _side(A, 7.29, 2.9, **fewer), refinement=True)
    assert ok["accepted"] is True, ok
    assert ok["verdicts"]["total_validation_outliers"] == "PASS"


def _brief(copy, clashscore):
    iq = {"clashscore": state.measured(clashscore, "molprobity.clashscore"),
          "rotamer_outlier_percent": state.measured(
              2.0, "molprobity.rotalyze")}
    if copy is not None:
        iq["molprobity_copy"] = copy
    return {"independent_quality": iq,
            "global_fit": {"recalculated": {
                "r_free": state.measured(0.25, "refmac")}}}


def test_the_driver_carries_the_copy_into_the_cycle(monkeypatch):
    before = driver.measurement(_brief(A, 7.42), str(SYNTH), secondary=False)
    after = driver.measurement(_brief(B, 7.29), str(SYNTH), secondary=False)
    assert before["molprobity_copy"] == A and after["molprobity_copy"] == B
    j = cycle.judge(before, after, require=driver.REQUIRE)
    assert j["accepted"] is False and j["not_judged"] is True, j
    assert j["molprobity_copy_check"]["state"] == MP.DIFFERENT

    # The secondary MolProbity counts run the brief's copy; the local
    # van der Waals count runs no MolProbity program and is not given one.
    seen = {}

    def recorder(key):
        def fn(model, **kw):
            seen[key] = kw.get("copy")
            return {"n": 0}
        return fn
    for key in ("clashing_pairs", "rotamer_outliers", "molprobity_clashes",
                "ramachandran_outliers"):
        monkeypatch.setattr(cycle, key, recorder(key))
    driver.measurement(_brief(B, 7.29), str(SYNTH), secondary=True)
    assert seen == {"clashing_pairs": None, "rotamer_outliers": B,
                    "molprobity_clashes": B, "ramachandran_outliers": B}, seen


def test_the_cycle_record_names_its_copy(two_copies, tmp_path, monkeypatch):
    monkeypatch.setattr(cycle, "clashing_pairs",
                        lambda m: {"n": 0, "worst": 0.0})
    rep = _report(tmp_path, "4-5-2 with Phenix2.2")
    m = cycle.measure(str(SYNTH), report=rep)
    assert m["molprobity_measured"] is True
    assert m["clashscore"] == 7.42
    assert m["molprobity_copy"]["suite"] == "phenix"
    assert m["rotamer_detail"]["molprobity_copy"] == "Phenix 2.2.1-6174"
    assert {s for s, _ in two_copies["calls"]} == {"phenix"}


# ---------------------------------------------------- the state record

def test_the_state_record_runs_and_names_the_selected_copy(two_copies,
                                                           tmp_path):
    calls = two_copies["calls"]
    rep = _report(tmp_path, "4-5-2 with Phenix2.2")
    iq = state.independent_quality(str(SYNTH), report=rep)
    assert iq["clashscore"]["status"] == state.MEASURED
    assert iq["clashscore"]["value"] == 7.42
    assert iq["clashscore"]["measured_by"].startswith(
        str(two_copies["phenix"]))
    assert iq["molprobity_copy"]["suite"] == "phenix"
    assert iq["molprobity_copy"]["matches_report"] is True
    assert iq["clash_pairs"]["molprobity_copy"] == "Phenix 2.2.1-6174"

    lv = state.local_validation(str(SYNTH), copy=iq["molprobity_copy"])
    assert lv["rotamer"]["status"] == state.MEASURED, lv["rotamer"]
    assert lv["rotamer"]["molprobity_copy"] == "Phenix 2.2.1-6174"
    assert lv["rotamer"]["evaluator_version"] == PRINTS["phenix"]["version"]
    assert {s for s, _ in calls} == {"phenix"}, calls

    calls.clear()
    iq = state.independent_quality(str(SYNTH))
    assert iq["clashscore"]["value"] == 7.29
    assert iq["molprobity_copy"]["suite"] == "ccp4"
    assert {s for s, _ in calls} == {"ccp4"}, calls


def test_the_state_brief_runs_one_copy_for_the_score_and_the_residues(
        two_copies, tmp_path):
    rep = _report(tmp_path, "4-5-2 with Phenix2.2")
    rec = state.state_brief(str(SYNTH), report=rep, recalculate=False)
    iq = rec["independent_quality"]
    assert iq["molprobity_copy"]["suite"] == "phenix", iq
    rot = rec["local_validation"]["rotamer"]
    assert rot["status"] == state.MEASURED, rot
    assert rot["molprobity_copy"] == iq["molprobity_copy"]["label"]
    rotalyze = [argv for s, argv in two_copies["calls"]
                if pathlib.Path(argv[0]).name == "molprobity.rotalyze"]
    assert rotalyze and all(argv[0].startswith(str(two_copies["phenix"]))
                            for argv in rotalyze), rotalyze


def test_with_no_copy_nothing_is_measured(tmp_path, monkeypatch):
    monkeypatch.setattr(shutil, "which", lambda *a, **k: None)
    monkeypatch.setattr(ccp4, "root", lambda: None)
    monkeypatch.setattr(phenix, "root", lambda: None)
    for k in ("CCP4", "CINCL", "PHENIX"):
        monkeypatch.delenv(k, raising=False)
    assert MP.copies() == []
    with pytest.raises(MP.MolprobityUnavailable):
        MP.select(None)
    with pytest.raises(MP.MolprobityUnavailable) as exc:
        MP.select(_report(tmp_path, "4-5-2 with Phenix2.2"))
    assert "agrees with the report's version" in str(exc.value)
    iq = state.independent_quality(
        str(SYNTH), report=_report(tmp_path, "4-5-2 with Phenix2.2"))
    assert iq["clashscore"]["status"] == state.NOT_MEASURED
    assert "molprobity_copy" not in iq
    g = MP.gate(str(SYNTH), str(SYNTH))
    assert g["verdict"] == MP.COULD_NOT_RUN


# -------------------------------------------------------- this machine

def test_on_this_machine_each_installed_copy_runs_and_is_named(tmp_path):
    by = {c["suite"]: c for c in MP.copies()}
    missing = [s for s in ("ccp4", "phenix") if s not in by]
    if missing:
        pytest.skip(f"NOT RUN, not a pass: no {' or '.join(missing)} "
                    f"installation with MolProbity's programs was found "
                    f"here, so selection between two real copies was not "
                    f"exercised")
    ph = by["phenix"]
    assert ph["version"], ph
    # The version read from disk agrees with the one the suite prints.
    printed = phenix.version()
    assert printed and ph["version"].startswith(printed), (printed, ph)
    assert by["ccp4"]["version"], by["ccp4"]

    major_minor = ".".join(ph["version"].split("-")[0].split(".")[:2])
    rep = _report(tmp_path, f"4-5-2 with Phenix{major_minor}")
    sel = MP.select(rep)
    assert sel["suite"] == "phenix" and sel["matches_report"] is True, sel
    assert MP.select(None)["matches_report"] is None

    for copy in (sel, by["ccp4"]):
        m = MP.measure(str(SYNTH), copy=copy)
        assert isinstance(m["clashscore"], float), m
        assert m["molprobity_copy"]["root"] == copy["root"]
        assert m["programs"]["molprobity.clashscore"].startswith(
            copy["root"])
