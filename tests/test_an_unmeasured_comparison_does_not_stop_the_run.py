# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""A model to compare with whose R-free cannot be measured does not stop
the run.

A round after the first names the series input as `compare_to`. Where the
zero-cycle refinement that measures R-free cannot run on that model, for
example on a component no restraint dictionary defines, the run proceeds
as a first round does on such an input: every cycle's comparison with the
input is NOT COMPARED, which is not a pass, and each cycle is judged on
its own rule, so a refinement, whose rule needs R-free on both models, is
not kept. The reason is carried to the run record's `r_free_not_measured`,
the end-to-end record and the readable log. Where the remedy is an input
the depositor holds, a restraint dictionary for a component REFMAC names,
atom names matching the library for one it names as not matching, or a
free-set flag, it is also put to the depositor as a question naming the
component as REFMAC's own log names it, with the remedy. A cause the
depositor cannot remedy, REFMAC absent or killed, is recorded and not put
to them.

The driver arms use the stub harness of `tests/test_orchestrate_driver.py`
and need no CCP4. The last arm builds the package's synthetic model with a
component under a code that neither the CCP4 monomer library nor the
Chemical Component Dictionary defines and runs REFMAC on it; without
REFMAC it reports that it did not run.
"""
from __future__ import annotations

import ast
import copy
import importlib.util
import json
import os
import pathlib

import gemmi
import pytest

from depverdict.advise import present as P
from depverdict.orchestrate import driver, state
from depverdict.refine import cycle, refmac

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent

#: A code the wwPDB reserves for depositors and never assigns, so no
#: dictionary defines it.
CODE = "01"
SAID = f"WARNING : residue: {CODE} 1 chain:L - is not in the library"


def _module(name):
    spec = importlib.util.spec_from_file_location(name[:-3], HERE / name)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def _unmeasured_r_free():
    """The node `state.recalculated_fit` writes where REFMAC names `CODE`
    as having no restraint dictionary, its `cause` included."""
    n = state.not_measured(
        "the zero-cycle refinement that recalculates them did not run: "
        "RefmacFailed: refmac5 exited 1",
        f"a restraint dictionary for {CODE}, given with --libin",
        cause="no_restraint_dictionary",
        no_restraint_dictionary_for=[CODE], refmac_said=[SAID])
    return n


def _round(tmp_path, monkeypatch, *, compare_to=None, measured=False,
           claim="conformation", name="run", unmeasured_for=None,
           max_cycles=None):
    """One run of the loop on stub states and a stub operation.

    `measured` False gives every state an unmeasured R-free, as a model
    carrying a component no dictionary defines has throughout a series.
    `unmeasured_for`, where given, decides per model path instead. The
    four secondary counts are fixed, so a refinement's total of
    validation outliers is compared and R-free alone decides whether its
    rule was met.
    """
    H = _module("test_orchestrate_driver.py")

    def fake_state_of(model, **kw):
        b = H.brief(H.SYNTH, r_free=0.3087)
        unmeasured = (unmeasured_for(str(model)) if unmeasured_for
                      else not measured)
        if unmeasured:
            b["global_fit"]["recalculated"]["r_free"] = _unmeasured_r_free()
        b["model"] = dict(b["model"])
        b["model"]["path"] = str(model)
        b["model"]["sha256_12"] = H.sha12(model)
        return b
    resolved = copy.deepcopy(H.stub_resolved())
    resolved["callable"] = H.stub_call
    resolved["record"]["claim"] = claim
    H.patch(monkeypatch, resolved=resolved)
    monkeypatch.setattr(driver, "state_of", fake_state_of)
    for fn in ("clashing_pairs", "rotamer_outliers", "molprobity_clashes",
               "ramachandran_outliers"):
        monkeypatch.setattr(cycle, fn, lambda model, copy=None: {"n": 3})
    # The standard-geometry count a refinement is also judged on (criteria
    # version 13) has its own controls
    # (tests/test_refinement_restraints_and_gate.py). Here it stands in,
    # unchanged, so these R-free controls run where CCP4's Python, which
    # the count needs, is absent.
    monkeypatch.setattr(driver, "standard_geometry_of", lambda p, w: {
        "counted": True, "n": 0, "by_kind": {}, "rows": []})
    seq, asked = [H.decision()], []

    def choose(state_now, rows):
        asked.append(len(rows))
        return seq.pop(0) if seq else None
    out = driver.run(str(H.SYNTH), choose, str(tmp_path / name),
                     reflections="data.mtz", secondary=True,
                     compare_to=(str(compare_to) if compare_to else None),
                     **({} if max_cycles is None
                        else {"max_cycles": max_cycles}))
    # A run that stops before its first cycle writes no decision log.
    log = tmp_path / name / "decision_log.jsonl"
    rows = [json.loads(x) for x in
            (log.read_text().splitlines() if log.is_file() else [])
            if x.strip()]
    return out, rows, asked


def _series_input(tmp_path):
    H = _module("test_orchestrate_driver.py")
    p = tmp_path / "series_input.cif"
    p.write_bytes(H.SYNTH.read_bytes())
    return p


def _same_judgement(row):
    v = row["verdict"]
    return {"outcome": row["outcome"], "kept": row["kept"],
            "verdicts": v["verdicts"], "not_evaluated": v["not_evaluated"],
            "accepted": v["accepted"], "not_judged": v["not_judged"],
            "against_input_not_compared": v["against_input_not_compared"]}


def test_a_later_round_proceeds_and_is_judged_as_the_first_round(
        tmp_path, monkeypatch):
    first, rows1, _ = _round(tmp_path, monkeypatch, name="round1")
    later, rows2, asked = _round(tmp_path, monkeypatch,
                                 compare_to=_series_input(tmp_path),
                                 name="round2")
    assert asked, "the run did not start: the caller was never asked"
    assert len(rows1) == len(rows2) == 1, (rows1, rows2)
    # One condition, one behaviour: the comparison with the input is NOT
    # COMPARED in both rounds and the cycle is judged on its own rule.
    assert _same_judgement(rows2[0]) == _same_judgement(rows1[0]), (
        _same_judgement(rows1[0]), _same_judgement(rows2[0]))
    v = rows2[0]["verdict"]
    assert v["against_input_not_compared"] is True, v
    assert any("R-free against the input was NOT COMPARED" in r
               for r in v["reasons"]), v["reasons"]
    assert "r_free" in v["not_evaluated"], v
    assert v["verdicts"].get("r_free") not in ("PASS",), v["verdicts"]
    # A local correction's rule allows R-free unmeasured.
    assert rows2[0]["outcome"] == driver.ACCEPTED, rows2[0]["why"]
    assert later["cycles_accepted"] == first["cycles_accepted"] == 1


def test_a_refinement_whose_rule_needs_r_free_is_not_kept(
        tmp_path, monkeypatch):
    out, rows, asked = _round(tmp_path, monkeypatch, claim="refinement",
                              compare_to=_series_input(tmp_path))
    assert asked and len(rows) == 1, rows
    assert rows[0]["outcome"] == driver.NOT_JUDGED, rows[0]["why"]
    assert rows[0]["kept"] is False
    assert "r_free" in rows[0]["verdict"]["required_but_not_compared"]
    assert out["model_changed"] is False
    # The same refinement with R-free measured is judged, so the absence
    # of R-free is what kept it out.
    out, rows, _ = _round(tmp_path, monkeypatch, claim="refinement",
                          compare_to=_series_input(tmp_path), measured=True,
                          name="measured")
    assert rows[0]["outcome"] == driver.ACCEPTED, rows[0]["why"]


def _question(summary):
    found = [q["choice"] for q in summary["questions_for_the_depositor"]
             if "R-free could not be measured"
             in (q.get("choice") or {}).get("question", "")]
    assert len(found) <= 1, found
    return found[0] if found else None


def test_the_reason_reaches_the_run_record_and_the_depositor(
        tmp_path, monkeypatch):
    series_input = _series_input(tmp_path)
    out, _, _ = _round(tmp_path, monkeypatch, compare_to=series_input)
    got = {tuple(u["roles"]): u for u in out["r_free_not_measured"]}
    assert set(got) == {("compared_with",), ("run_input",)}, got
    ref = got[("compared_with",)]
    assert ref["model"] == str(series_input), ref
    assert ref["no_restraint_dictionary_for"] == [CODE], ref
    assert ref["refmac_said"] == [SAID], ref
    assert "--libin" in ref["what_would_supply_it"], ref
    assert out["compared_with"] == str(series_input)
    on_disk = json.loads((tmp_path / "run" / "run_record.json").read_text())
    assert on_disk["r_free_not_measured"] == out["r_free_not_measured"]
    ch = _question(out)
    assert ch is not None, [q.get("choice", {}).get("question")
                            for q in out["questions_for_the_depositor"]]
    assert CODE in ch["question"], ch["question"]
    keys = {o["key"]: o for o in ch["options"]}
    assert set(keys) == {"supply", "leave_unmeasured"}, keys
    assert "--libin" in keys["supply"]["summary"], keys["supply"]
    assert ch["default_if_unanswered"] == "leave_unmeasured"
    assert any(SAID in w for w in ch["why_asked"]), ch["why_asked"]
    # REFMAC names the component as having no dictionary; the sentence
    # says that, and not that REFMAC named no dictionary.
    assert any(f"names {CODE} as having no restraint dictionary" in w
               for w in ch["why_asked"]), ch["why_asked"]
    assert "dictionary describes the compound" in ch["because"], ch
    assert P.verify(ch)["ok"] is True, P.verify(ch)
    log = (tmp_path / "run" / "DECISION_LOG.md").read_text()
    assert "R-free NOT MEASURED" in log and CODE in log
    assert f"REFMAC names {CODE} as having no restraint dictionary" in log
    assert "names no restraint dictionary" not in log
    assert "R-free could not be measured" in log


def test_the_verdict_table_says_the_comparison_with_the_input_was_not_made(
        tmp_path, monkeypatch):
    """The cycle's table has a row for the comparison with the input where
    it was NOT COMPARED, so the table does not read as having compared
    it. A first round, whose input lacks R-free, reaches it as a later
    round does."""
    out, rows, _ = _round(tmp_path, monkeypatch)
    assert rows[0]["verdict"]["against_input_not_compared"] is True
    log = (tmp_path / "run" / "DECISION_LOG.md").read_text()
    # The whole table, to the blank line that ends it: a fixed character
    # window would move the row out of view whenever a criterion is added.
    table = log[log.find("| criterion"):].split("\n\n")[0]
    assert ("| `r_free` against the input | NOT COMPARED, which is not a "
            "pass |") in table, table
    out, rows, _ = _round(tmp_path, monkeypatch, measured=True,
                          name="measured")
    assert rows[0]["verdict"]["against_input_not_compared"] is False
    log = (tmp_path / "measured" / "DECISION_LOG.md").read_text()
    assert "against the input | NOT COMPARED" not in log


def test_a_measured_r_free_and_an_owed_none_raise_no_question(
        tmp_path, monkeypatch):
    out, _, _ = _round(tmp_path, monkeypatch, measured=True,
                       compare_to=_series_input(tmp_path))
    assert out["r_free_not_measured"] == [], out["r_free_not_measured"]
    assert _question(out) is None
    H = _module("test_orchestrate_driver.py")
    H.patch(monkeypatch, resolved=H.stub_resolved(), states=[H.brief(H.SYNTH)])
    out = driver.run(str(H.SYNTH), lambda s, h: None, str(tmp_path / "none"))
    assert out["r_free_not_measured"] is None and out["compared_with"] is None


def test_no_module_names_a_driver_attribute_that_does_not_exist():
    """No module names `driver.CompareToUnmeasured`, which the driver does
    not define. An `except` clause naming an absent attribute evaluates
    it when any other exception reaches the clause, and then raises
    AttributeError in its place."""
    assert not hasattr(driver, "CompareToUnmeasured")
    named = []
    for p in sorted((ROOT / "depverdict").rglob("*.py")):
        for n in ast.walk(ast.parse(p.read_text())):
            if isinstance(n, ast.Attribute) and n.attr == "CompareToUnmeasured":
                named.append(f"{p.relative_to(ROOT)}:{n.lineno}")
    assert not named, named


def test_the_end_to_end_record_carries_the_reason(tmp_path, monkeypatch):
    from depverdict import endtoend as E
    from depverdict import fetch_report as FR
    T = _module("test_against_input_not_compared.py")
    m = tmp_path / "in.cif"
    m.write_text("data_in\n_entry.id IN\n")
    unmeasured = [{"model": "earlier.cif", "roles": ["compared_with"],
                   "reason": "the zero-cycle refinement did not run",
                   "what_would_supply_it": "a restraint dictionary",
                   "no_restraint_dictionary_for": [CODE],
                   "refmac_said": [SAID], "what_this_means": ["x"]}]

    def fake_run(*a, **k):
        return {"stop_reason": "routes_exhausted", "cycles_run": 0,
                "cycles_accepted": 0, "model_changed": False,
                "model_out": str(m), "operations_failed": [],
                "questions_for_the_depositor": [],
                "r_free_not_measured": unmeasured,
                "compared_with": "earlier.cif"}

    def fetch(model, out_dir, **kw):
        d = pathlib.Path(out_dir)
        d.mkdir(parents=True, exist_ok=True)
        x = d / "r.xml"
        x.write_text(T.REPORT)
        return {"report_xml": str(x), "report_pdf": None,
                "sent": {"model": str(model), "file_count": 1},
                "program": "stub", "how": "stub", "returncode": 0,
                "phenix_version": None, "consent": True, "note": ""}
    monkeypatch.setattr(FR, "prepare_inputs",
                        lambda model, structure_factors=None, out_dir=None: {
                            "model": str(model),
                            "structure_factors": structure_factors,
                            "notes": []})
    monkeypatch.setattr(FR, "fetch", fetch)
    monkeypatch.setattr(E.run_mod, "run", lambda *a, **k: T.CLEAN)
    monkeypatch.setattr(driver, "run", fake_run)
    out = E.chain(str(m), str(tmp_path / "run"),
                  structure_factors=str(tmp_path / "sf.cif"),
                  compare_to="earlier.cif", **{FR.CONSENT_ARG: True})
    assert out["local_loop"]["r_free_not_measured"] == unmeasured, sorted(
        out["local_loop"])
    assert out["local_loop"]["compared_with"] == "earlier.cif"


def test_refmac_s_own_message_names_the_component():
    stop = " Refmac:  New ligand has been encountered. Stopping now\n"
    log = ("    For new ligands \"ideal restraint\" values will be taken "
           "from the energetic libary ener_lib.cif\n"
           f"  WARNING : residue: {CODE}                  1  chain:L    - "
           "is not in the library\n"
           f"                    program will create complete description "
           f"for:{CODE}\n"
           "  WARNING : residue: AB7                 12  chain:B    - has "
           "the minimal description\n" + stop)
    got = refmac.no_restraint_dictionary_for(log)
    assert [g["code"] for g in got] == [CODE, "AB7"], got
    assert got[0]["where"] == "L/1" and got[0]["refmac_said"] == SAID, got
    # Without REFMAC's stop nothing is named, and the banner every run
    # prints is not the stop.
    assert refmac.no_restraint_dictionary_for(log.replace(stop, "")) == []
    assert refmac.no_restraint_dictionary_for(stop) == []


def test_the_measurement_names_the_component_and_the_remedy(
        tmp_path, monkeypatch):
    H = _module("test_orchestrate_driver.py")
    named = [{"code": CODE, "where": "L/1", "refmac_said": SAID}]

    def refused(*a, **k):
        exc = refmac.RefmacFailed("refmac5 exited 1. See refmac.log")
        exc.no_restraint_dictionary_for = named
        raise exc
    from depverdict import maps_from_model
    monkeypatch.setattr(refmac, "run", refused)
    monkeypatch.setattr(maps_from_model, "compute",
                        lambda *a, **k: (_ for _ in ()).throw(
                            RuntimeError("not computed in this control")))
    rec = state.recalculated_fit(str(H.SYNTH), "data.mtz",
                                 work_dir=str(tmp_path / "w"))
    rf = rec["r_free"]
    assert rf["status"] == state.NOT_MEASURED
    assert rf["no_restraint_dictionary_for"] == [CODE], rf
    assert rf["refmac_said"] == [SAID], rf
    assert CODE in rf["what_would_supply_it"] \
        and "--libin" in rf["what_would_supply_it"], rf


def _model_with_an_undefined_component(path: pathlib.Path) -> pathlib.Path:
    """The synthetic model with a four-atom component coded `CODE`."""
    st = gemmi.read_structure(str(HERE / "synthetic" / "synthetic.cif"))
    ch, res = gemmi.Chain("L"), gemmi.Residue()
    res.name, res.seqid, res.het_flag = CODE, gemmi.SeqId("1"), "H"
    for n, xyz in (("C1", (30.0, 30.0, 30.0)), ("C2", (31.5, 30.0, 30.0)),
                   ("C3", (32.0, 31.4, 30.0)), ("O4", (33.4, 31.5, 30.0))):
        a = gemmi.Atom()
        a.name, a.element = n, gemmi.Element(n[0])
        a.pos, a.occ, a.b_iso = gemmi.Position(*xyz), 1.0, 30.0
        res.add_atom(a)
    ch.add_residue(res)
    st[0].add_chain(ch)
    st.setup_entities()
    path.parent.mkdir(parents=True, exist_ok=True)
    st.make_mmcif_document().write_file(str(path))
    return path


def test_refmac_on_a_built_model_names_the_component(tmp_path):
    """The real path: REFMAC on a component no dictionary defines."""
    try:
        refmac.find_refmac()
    except refmac.RefmacNotFound as exc:
        pytest.skip(f"REFMAC is not installed here ({exc}). NOT A PASS: "
                    f"the measurement on a built model did not run")
    mtz = HERE / "synthetic" / "synthetic.mtz"
    if not mtz.is_file():
        pytest.skip(f"{mtz} is absent; run tests/make_synthetic.py. NOT A "
                    f"PASS: the measurement on a built model did not run")
    mon = os.environ.get("CLIBD_MON", "")
    assert not (mon and (pathlib.Path(mon) / CODE[0].lower()
                         / f"{CODE}.cif").exists()), (
        f"the premise fails: the monomer library defines {CODE}")
    model = _model_with_an_undefined_component(tmp_path / "in" / "m.cif")
    out = driver.run(str(model), lambda s, h: None, str(tmp_path / "run"),
                     reflections=str(mtz), compare_to=str(model),
                     secondary=False)
    (u,) = out["r_free_not_measured"]
    assert u["roles"] == ["compared_with", "run_input"], u
    assert u["no_restraint_dictionary_for"] == [CODE], u
    assert any("is not in the library" in s for s in u["refmac_said"]), u
    ch = _question(out)
    assert ch is not None and CODE in ch["question"], ch


# ---- who is asked, by cause


def _through_the_measurement(tmp_path, monkeypatch, outcome):
    """`state.recalculated_fit` with `refmac.run` replaced, then the run
    record's entry and the question built from it.

    `outcome` is an exception for `refmac.run` to raise, or the result it
    returns. The map route is made to fail, so the node is the one the
    refinement's outcome alone decides.
    """
    H = _module("test_orchestrate_driver.py")
    from depverdict import maps_from_model
    from depverdict.orchestrate import questions

    def run(*a, **k):
        if isinstance(outcome, BaseException):
            raise outcome
        return outcome
    monkeypatch.setattr(refmac, "run", run)
    monkeypatch.setattr(maps_from_model, "compute",
                        lambda *a, **k: (_ for _ in ()).throw(
                            RuntimeError("not computed in this control")))
    rec = state.recalculated_fit(str(H.SYNTH), "data.mtz",
                                 work_dir=str(tmp_path / "w"))
    (u,) = driver.r_free_not_measured(
        [("compared_with", "series_input.cif",
          {"global_fit": {"recalculated": rec}})])
    return u, questions.r_free_question([u], [])


def _failed(**named):
    exc = refmac.RefmacFailed("refmac5 exited 1. See refmac.log")
    for k, v in named.items():
        setattr(exc, k, v)
    return exc


def test_a_cause_the_depositor_cannot_remedy_is_recorded_and_not_asked(
        tmp_path, monkeypatch):
    for exc in (refmac.RefmacNotFound("refmac5 not found on PATH"),
                refmac.RefmacFailed("refmac5 exited -9. See refmac.log"),
                ValueError("the reflection file states both amplitudes "
                           "and intensities; pass observation")):
        u, ch = _through_the_measurement(tmp_path, monkeypatch, exc)
        assert ch is None, (type(exc).__name__, ch and ch["question"])
        assert type(exc).__name__ in u["reason"], u["reason"]
        assert u["cause"] == "refinement_did_not_run", u
        assert u["put_to_the_depositor"] is False, u


def test_each_cause_the_depositor_holds_is_asked_with_its_own_remedy(
        tmp_path, monkeypatch):
    gol = [{"code": "GOL", "where": "M/1",
            "refmac_said": "WARNING : residue: GOL 1 chain:M - rename"}]
    cases = {
        "library_description_mismatch": (
            _failed(library_description_mismatch_for=gol),
            "GOL", "atom names for GOL that are the library's",
            "its code and atom names, is the depositor's"),
        "no_r_free_in_the_log": (
            {"r_final": 0.21, "rfree_final": None, "hklout": None,
             "keywords": []},
            "free-set flag", "the free-set flag the model was refined",
            "only the depositor's own reflection file"),
        "no_restraint_dictionary": (
            _failed(no_restraint_dictionary_for=[
                {"code": CODE, "where": "L/1", "refmac_said": SAID}]),
            CODE, "restraint dictionary for 01",
            "dictionary describes the compound"),
    }
    for cause, (outcome, named, remedy, because) in cases.items():
        u, ch = _through_the_measurement(tmp_path, monkeypatch, outcome)
        assert ch is not None, cause
        assert named in ch["question"], (cause, ch["question"])
        keys = {o["key"]: o for o in ch["options"]}
        assert remedy in keys["supply"]["summary"], (
            cause, keys["supply"]["summary"])
        assert "REFMAC installation" not in keys["supply"]["summary"]
        assert because in ch["because"], (cause, ch["because"])
        # A sentence about a dictionary is given only where a dictionary
        # is what is missing.
        assert ("dictionary describes the compound" in ch["because"]) == (
            cause == "no_restraint_dictionary"), (cause, ch["because"])
        assert P.verify(ch)["ok"] is True, (cause, P.verify(ch))
        assert u["cause"] == cause and u["put_to_the_depositor"], u


NAME_CLASH_LOG = (
    "  WARNING : residue: GOL                 1  chain:M\n"
    "            atom: \"C1  \" is absent in coord_file\n"
    "            atom: \"X1  \" is absent in lib description.\n"
    "  WARNING : GOL              : program can not match library "
    "description....\n"
    "  WARNING : residue: GOL                 1  chain:M    - rename\n"
    "           \"GOL             \" --> \"GOL_N1          \"\n"
    "===> Error: Problem with ligand name: name clash with existing "
    "library entries\n")


def test_refmac_s_own_name_clash_names_the_component():
    got = refmac.library_description_mismatch_for(NAME_CLASH_LOG)
    assert [(g["code"], g["where"]) for g in got] == [("GOL", "M/1")], got
    assert got[0]["refmac_said"] == ("WARNING : residue: GOL 1 chain:M - "
                                     "rename"), got
    # The header line naming the residue before its atoms is not the
    # statement, and without REFMAC's stop nothing is named.
    stop = NAME_CLASH_LOG.splitlines()[-1]
    assert refmac.library_description_mismatch_for(
        NAME_CLASH_LOG.replace(stop, "")) == []
    # Each reader reads its own stop only.
    assert refmac.no_restraint_dictionary_for(NAME_CLASH_LOG) == []


def test_refmac_on_a_name_clash_names_the_component(tmp_path):
    """The real path: a library code on atoms whose names are not the
    library's."""
    try:
        refmac.find_refmac()
    except refmac.RefmacNotFound as exc:
        pytest.skip(f"REFMAC is not installed here ({exc}). NOT A PASS: "
                    f"the measurement on a built model did not run")
    mtz = HERE / "synthetic" / "synthetic.mtz"
    if not mtz.is_file():
        pytest.skip(f"{mtz} is absent; run tests/make_synthetic.py. NOT A "
                    f"PASS: the measurement on a built model did not run")
    mon = os.environ.get("CLIBD_MON", "")
    if not (mon and (pathlib.Path(mon) / "g" / "GOL.cif").is_file()):
        pytest.skip("the monomer library defining GOL was not found "
                    "through $CLIBD_MON. NOT A PASS: the name clash was not "
                    "exercised")
    st = gemmi.read_structure(str(HERE / "synthetic" / "synthetic.cif"))
    ch, res = gemmi.Chain("M"), gemmi.Residue()
    res.name, res.seqid, res.het_flag = "GOL", gemmi.SeqId("1"), "H"
    for k, el in enumerate("COCOCO"):
        a = gemmi.Atom()
        a.name, a.element = f"X{k + 1}", gemmi.Element(el)
        a.pos = gemmi.Position(5.0 + 1.45 * k, 30.0 + 0.3 * (k % 2), 30.0)
        a.occ, a.b_iso = 1.0, 30.0
        res.add_atom(a)
    ch.add_residue(res)
    st[0].add_chain(ch)
    st.setup_entities()
    model = tmp_path / "in" / "m.cif"
    model.parent.mkdir(parents=True)
    st.make_mmcif_document().write_file(str(model))
    out = driver.run(str(model), lambda s, h: None, str(tmp_path / "run"),
                     reflections=str(mtz), secondary=False)
    (u,) = out["r_free_not_measured"]
    assert "REFMAC installation" not in u["what_would_supply_it"], u
    assert "--libin" in u["what_would_supply_it"], u
    found = [q["choice"] for q in out["questions_for_the_depositor"]
             if "GOL" in (q.get("choice") or {}).get("question", "")]
    assert len(found) == 1, [q.get("choice", {}).get("question")
                             for q in out["questions_for_the_depositor"]]
    assert u.get("library_description_does_not_match") == ["GOL"], u
    assert u.get("cause") == "library_description_mismatch", u


# ---- a run that measured nothing, and the mixed case


def test_a_run_that_stopped_before_measuring_does_not_claim_r_free(
        tmp_path, monkeypatch):
    out, rows, asked = _round(tmp_path, monkeypatch, measured=True,
                              max_cycles=0)
    assert out["stop_reason"] == "budget" and not rows and not asked, out
    (u,) = out["r_free_not_measured"]
    assert u["roles"] == ["compared_with", "run_input"], u
    assert u["cause"] == "not_measured_by_this_run", u
    assert "budget" in u["reason"], u["reason"]
    assert u["put_to_the_depositor"] is False
    assert _question(out) is None


def test_a_series_input_unmeasured_beside_measured_models_decides_nothing(
        tmp_path, monkeypatch):
    """The series input's R-free unmeasured and the round's own models
    measured: the comparison with the input is NOT COMPARED and decides no
    cycle, and the refinement is judged on its own pair. That is the
    registered rule (criteria version 8, unchanged for a comparison with
    the input in versions 9 to 13: 9 to 12 change only the rules for a
    correction toward the declared component and for a correction by zone
    refinement, and 13 adds the individual criteria of a refinement), the
    same as a first round whose input alone lacks R-free; a measured
    comparison that rises past its interval rejects
    (`test_against_input_not_compared.py`). Version 14 adds a bar on
    R-free against the input for every operation, which is not applied
    where the input's R-free was not measured, so this case is unchanged.
    Version 15 changes only what the budget counts."""
    assert cycle.CRITERIA_VERSION == 15
    series_input = _series_input(tmp_path)
    out, rows, asked = _round(
        tmp_path, monkeypatch, claim="refinement", compare_to=series_input,
        unmeasured_for=lambda m: m == str(series_input))
    assert asked and len(rows) == 1, rows
    v = rows[0]["verdict"]
    assert v["against_input_not_compared"] is True, v
    assert v["required_but_not_compared"] == [], v
    assert rows[0]["outcome"] == driver.ACCEPTED, rows[0]["why"]
    assert rows[0]["kept"] is True
    assert [u["roles"] for u in out["r_free_not_measured"]] == [
        ["compared_with"]], out["r_free_not_measured"]
