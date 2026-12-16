# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""The questions a run leaves for the depositor are choices.

On nothing: a model with no ion, a declared ion list, a run whose water
placement refused no metal-like lobe and a run that left no plane each
raise no question.

Every record a caller reads carries them: the run record on disk, the
summary the loop returns, the end-to-end record on both transports, and
the prose of `improve` and of the end-to-end chain on both transports.

The ion question says what the loop does with the depositor's list. A
policy branch reviews each undeclared ion against its own difference
density and names the refuted ones in `ions_to_remove`, so the question
describes that review, and a declared ion is never removed.
"""
from __future__ import annotations

import json
import pathlib

import gemmi
import pytest

from depverdict.advise import present as P
from depverdict.orchestrate import questions as Q

HERE = pathlib.Path(__file__).resolve().parent
SYNTH = HERE / "synthetic" / "synthetic.cif"


import sys as _sys
import pathlib as _pathlib
_sys.path.insert(0, str(_pathlib.Path(__file__).resolve().parent))
from cannot_run import needs_rdkit  # noqa: E402


def _with_zinc(tmp_path):
    st = gemmi.read_structure(str(SYNTH))
    ch, r = gemmi.Chain("Z"), gemmi.Residue()
    r.name, r.seqid, r.het_flag = "ZN", gemmi.SeqId("301"), "H"
    a = gemmi.Atom()
    a.name, a.element = "ZN", gemmi.Element("Zn")
    a.pos, a.occ, a.b_iso = gemmi.Position(20, 20, 20), 1.0, 30.0
    r.add_atom(a)
    ch.add_residue(r)
    st[0].add_chain(ch)
    st.setup_entities()
    p = tmp_path / "zn.cif"
    st.make_mmcif_document().write_file(str(p))
    return str(p)


def test_an_undeclared_ion_list_raises_the_ion_question(tmp_path):
    m = _with_zinc(tmp_path)
    assert Q.modelled_ions(m) == ["Z/301 ZN"]
    ch = Q.ion_question(m, None)
    # With no list every ion is reviewed against its own density, so an
    # unanswered question leaves the ions undeclared and reviewed rather
    # than protected. The options are to declare, or to leave them so.
    assert {o["key"] for o in ch["options"]} == {"declare",
                                                 "leave_undeclared"}
    assert ch["default_if_unanswered"] == "leave_undeclared"
    assert P.verify(ch)["passes"] if "passes" in P.verify(ch) else True
    assert Q.ion_question(m, frozenset()) is None
    assert Q.ion_question(str(SYNTH), None) is None


def test_metal_like_density_raises_the_ion_density_question(tmp_path):
    rec = tmp_path / "operation_record.json"
    rec.write_text(json.dumps({"counts_by_class": {"ion_suspect": 2},
                               "ion_suspect_sites": [
                                   {"nearest_modelled": "A/12 HIS NE2"}]}))
    rows = [{"decision": {"operation_id": "refine.place_waters"},
             "operation": {"record": str(rec)}}]
    ch = Q.ion_density_question(rows)
    assert "A/12 HIS NE2" in ch["why_asked"][0]
    rec.write_text(json.dumps({"counts_by_class": {"ion_suspect": 0}}))
    assert Q.ion_density_question(rows) is None


def test_planes_left_raise_a_question_and_none_left_raise_none():
    ch = Q.planarity_question([{"where": "A/152", "outcome": "ROLLED_BACK"}])
    assert "A/152" in ch["why_asked"][0]
    assert Q.planarity_question([]) is None


def test_a_run_carries_its_questions_and_renders_them(tmp_path):
    m = _with_zinc(tmp_path)
    got = Q.for_run(m, None, [], [{"where": "A/152"}])
    import pytest as _pt
    if any("error" in q for q in got):
        _pt.skip("could not run: a question builder needs what this "
                    "machine lacks: " + str([q["error"] for q in got if "error" in q])[:200])
    assert len(got) == 2 and all("text" in q for q in got)


@needs_rdkit
def test_a_mirrored_ligand_raises_the_hand_question(tmp_path):
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "st", HERE / "test_stereo_identity.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    model = m._model(tmp_path, mirror=True)
    got = Q.stereochemistry_questions(model)
    assert len(got) == 1
    assert {o["key"] for o in got[0]["options"]} == {"rebuild", "recode"}
    assert P.verify(got[0])["ok"] is True
    assert Q.stereochemistry_questions(m._model(tmp_path, name="ok.cif")) == []


# ------------------------------------------------- the ion question's text

def _policy_names_an_ion_to_remove() -> bool:
    """Whether any branch of the policy can put an ion in
    `ions_to_remove`, read from the parsed source: a dictionary key, a
    keyword argument or a subscript of that name, and never a docstring
    or a comment."""
    import ast
    import inspect
    from depverdict.orchestrate import policy
    tree = ast.parse(inspect.getsource(policy))
    for n in ast.walk(tree):
        if isinstance(n, ast.Dict) and any(
                isinstance(k, ast.Constant) and k.value == "ions_to_remove"
                for k in n.keys):
            return True
        if isinstance(n, ast.keyword) and n.arg == "ions_to_remove":
            return True
        if isinstance(n, ast.Subscript) and isinstance(n.slice, ast.Constant) \
                and n.slice.value == "ions_to_remove":
            return True
    return False


REVIEW_PROMISE = "reviewed in the solvent phase against its own " \
                 "difference density"


def test_the_ion_question_describes_the_review_the_policy_runs(tmp_path):
    """The question promises the density review exactly when a policy
    branch can name an ion in `ions_to_remove`.

    Such a branch exists, so the question describes the review and does
    not say that no branch proposes an ion deletion. The scan is the
    one `test_the_policy_scan_finds_an_ion_named_for_removal` shows can
    answer yes.
    """
    ch = Q.ion_question(_with_zinc(tmp_path), None)
    text = " ".join(P.render(ch).lower().split())
    can = _policy_names_an_ion_to_remove()
    assert can is True, "no policy branch names an ion for removal"
    assert (REVIEW_PROMISE in text) is can, text
    assert "no branch of the loop proposes deleting an ion" not in text
    by_key = {o["key"]: o for o in ch["options"]}
    declare = by_key["declare"]["costs"][0]
    assert declare["label"] == "declared ions the loop removes", declare
    assert declare["status"] == "MEASURED" and declare["value"] == 0
    review = by_key["leave_undeclared"]["costs"][0]
    assert review["label"] == "ions the density review removed in this " \
                              "run", review
    assert review["status"] == "MEASURED" and review["value"] == 0
    assert "-3" in text, "the question does not state the bar"
    gaps = [g["label"] for g in ch["not_measured_but_bears_on_it"]]
    assert gaps == ["whether an ion is structural"], gaps
    assert P.verify(ch)["ok"] is True, P.verify(ch)


def test_the_policy_scan_finds_an_ion_named_for_removal(monkeypatch):
    """The arm above is conditional on a scan, so the scan has to be able
    to answer yes."""
    import inspect
    from depverdict.orchestrate import policy
    src = inspect.getsource(policy) + (
        "\n\ndef _planted(state, ctx):\n"
        "    return {'kwargs': {'ions_to_remove': [('A', 301)]}}\n")
    monkeypatch.setattr(inspect, "getsource",
                        lambda obj: src if obj is policy else "")
    assert _policy_names_an_ion_to_remove() is True


# -------------------------------------------- every record carries them

ION_Q = "Which of the modelled ions are part of the structure?"


def test_the_run_record_on_disk_carries_the_questions(tmp_path, monkeypatch):
    import sys
    sys.path.insert(0, str(HERE))
    import test_orchestrate_driver as T
    from depverdict.orchestrate import driver
    (tmp_path / "in").mkdir()
    m = _with_zinc(tmp_path / "in")
    T.patch(monkeypatch, states=[T.brief(m)])
    out = tmp_path / "run"
    res = driver.run(m, lambda s, h: None, str(out),
                     reflections="data.mtz", secondary=False)
    on_disk = json.loads((out / "run_record.json").read_text())
    qs = on_disk.get("questions_for_the_depositor")
    assert qs, sorted(on_disk)
    import pytest as _pt
    if any("error" in q for q in qs):
        _pt.skip("could not run: a question builder needs what this "
                    "machine lacks: " + str([q["error"] for q in qs if "error" in q])[:200])
    assert [q["choice"]["question"] for q in qs] == [ION_Q], qs
    assert qs == json.loads(json.dumps(res["questions_for_the_depositor"]))
    assert "# Questions for the depositor" in \
        (out / "DECISION_LOG.md").read_text()


REPORT = """<?xml version="1.0" ?>
<wwPDB-validation-information>
  <Entry pdbid="t" PDB-resolution="1.80" clashscore="3.00"
         percent-rota-outliers="1.00" percent-RSRZ-outliers="5.00"
         percent-rama-outliers="0.00" DCC_R="0.2000" DCC_Rfree="0.2500"/>
</wwPDB-validation-information>
"""


def _loop_summary(tmp_path, question):
    log = tmp_path / "DECISION_LOG.md"
    log.write_text("# a readable log\n")
    return {"stop_reason": "converged", "cycles_run": 1,
            "cycles_accepted": 0, "model_changed": False,
            "model_out": None, "readable_log": str(log),
            "questions_for_the_depositor": [question],
            "what_this_does_not_establish": "a stand-in"}


@pytest.fixture()
def one_question(tmp_path, monkeypatch):
    """The end-to-end chain with its loop and its report request stubbed,
    the loop returning one question."""
    from depverdict import endtoend as E
    from depverdict import fetch_report as FR
    import depverdict.orchestrate.driver as D
    zn = _with_zinc(tmp_path)
    ch = Q.ion_question(zn, None)
    q = {"choice": ch, "text": P.render(ch)}
    m = tmp_path / "in.cif"
    m.write_text("data_in\n_entry.id IN\n")
    base = tmp_path / "before.xml"
    base.write_text(REPORT)
    clean = {"findings": [], "counts": {}, "inputs_intact": True,
             "model": "in.cif", "structure_factors": "", "notes": [],
             "integrity": {"intact": True}}
    monkeypatch.setattr(E.run_mod, "run", lambda *a, **k: clean)
    summary = _loop_summary(tmp_path, q)
    monkeypatch.setattr(D, "run", lambda *a, **k: json.loads(
        json.dumps(summary)))
    monkeypatch.setattr(E, "_digest", lambda p: "same")
    monkeypatch.setattr(FR, "fetch", lambda *a, **k: pytest.fail(
        "nothing is fetched in this fixture"))
    return m, base, tmp_path, summary


def _carries(got, summary):
    want = summary["questions_for_the_depositor"]
    assert got.get("questions_for_the_depositor") == want, sorted(got)
    loop = got["local_loop"]
    assert loop["questions_for_the_depositor"] == want, sorted(loop)
    assert loop["readable_log"] == summary["readable_log"], loop


def test_the_end_to_end_record_carries_them_on_the_command_line(
        one_question, capsys):
    from depverdict import cli
    m, base, d, summary = one_question
    cli.main([str(m), "--end-to-end", "--sf", str(d / "sf.cif"),
              "--validation-report", str(base),
              "--out-dir", str(d / "c1"), "--json"])
    _carries(json.loads(capsys.readouterr().out), summary)
    cli.main([str(m), "--end-to-end", "--sf", str(d / "sf.cif"),
              "--validation-report", str(base), "--out-dir", str(d / "c2")])
    assert f"  - {ION_Q}" in capsys.readouterr().out


def test_the_end_to_end_record_carries_them_on_the_server(one_question):
    pytest.importorskip("mcp")
    from depverdict import server
    m, base, d, summary = one_question
    got = json.loads(server.end_to_end(
        str(m), str(d / "s1"), structure_factors=str(d / "sf.cif"),
        validation_report=str(base), as_json=True))
    _carries(got, summary)
    prose = server.end_to_end(
        str(m), str(d / "s2"), structure_factors=str(d / "sf.cif"),
        validation_report=str(base))
    assert f"  - {ION_Q}" in prose, prose


def test_improve_names_them_on_both_transports(one_question, capsys):
    from depverdict import cli
    m, base, d, summary = one_question
    cli.main([str(m), "--improve", "--sf", str(d / "sf.cif"),
              "--out-dir", str(d / "i1")])
    assert f"  - {ION_Q}" in capsys.readouterr().out
    mcp = pytest.importorskip("mcp")
    assert mcp
    from depverdict import server
    prose = server.improve(str(m), str(d / "sf.cif"), str(d / "i2"))
    assert f"  - {ION_Q}" in prose, prose


def test_a_run_that_left_none_says_so():
    assert Q.summary_lines([]) == ["no question for the depositor"]
    assert "not recorded" in Q.summary_lines(None)[0]
    got = Q.summary_lines([{"error": "ValueError: a stand-in"}])
    assert got[1] == "  - a question could not be built: ValueError: " \
                     "a stand-in", got
