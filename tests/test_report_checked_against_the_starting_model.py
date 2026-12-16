# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""The decision loop checks the report against its starting model first.

`orchestrate.driver.run` compares every residue row of the validation report
with the residue the starting model carries at that chain, number and
insertion code (`driver.report_identity`, by the package's one residue-name
policy, `diagnose.binding.compare_resnames`), before the run's directory
exists and before any row can guide a decision. What each arm establishes:

  * **The repository's mismatched pair is refused.** `sample_validation.xml`
    names LEU at A/10 and ALA at A/11, where `synthetic.cif` carries SER and
    ASP. Triage refuses the pair, and so does the loop, on every route: the
    library raises `ReportDoesNotDescribeModel`, the command line exits 2,
    the server replies NOT RUN, and the end-to-end chain records a loop that
    was not performed. Nothing is created and the chooser is never asked.
  * **One different name refuses the run.** A report agreeing everywhere
    but one position is refused, because the loop reads every row and no
    single filter covers all of its readers.
  * **A residue the model no longer carries does not refuse.** Rows on
    waters and additives removed from the model are counted, and the run
    proceeds. A report NONE of whose rows the model carries is refused, by
    the policy's `all_absent` rule, as the triage refuses it.
  * **Microheterogeneity agrees.** A position modeled with two residue
    names agrees with a report naming either.
  * **A matching report proceeds and is recorded.** The run record carries
    the comparison under `report_identity`.
"""
from __future__ import annotations

import io
import pathlib
import sys
from contextlib import redirect_stderr, redirect_stdout

import gemmi
import pytest

_HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE.parent))
sys.path.insert(0, str(_HERE))

from depverdict.orchestrate import driver  # noqa: E402

from test_orchestrate_driver import SYNTH, brief, patch  # noqa: E402

ROOT = _HERE.parent
MISMATCHED = ROOT / "tests" / "synthetic" / "sample_validation.xml"


def _need_fixture():
    if not (SYNTH.is_file() and MISMATCHED.is_file()):
        pytest.skip("NOT RUN, not a pass: tests/synthetic is absent; "
                    "tests/make_synthetic.py writes it")


def report_for(model, dest, *, rename=None, extra=(), only_extra=False):
    """A validation report with one row per residue of `model`, named as the
    model names it, except at the positions in `rename` ({(chain, num):
    name}); `extra` adds rows (chain, num, name) the model may not carry."""
    st = gemmi.read_structure(str(model))
    rows = []
    if not only_extra:
        for ch in st[0]:
            for r in ch:
                name = (rename or {}).get((ch.name, r.seqid.num), r.name)
                rows.append((ch.name, r.seqid.num, name))
    rows += list(extra)
    body = "".join(
        f'<ModelledSubgroup chain="{c}" resnum="{n}" resname="{nm}" '
        f'rsrz="0.10" rscc="0.95" rama="Favored" rota="Favored"/>'
        for c, n, nm in rows)
    dest = pathlib.Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(
        '<?xml version="1.0"?><wwPDB-validation-information>'
        '<Entry pdbid="TEST" PDB-resolution="2.00"/>' + body
        + '</wwPDB-validation-information>')
    return dest


def _asked(calls):
    def choose(state, history):
        calls.append(1)
        return None
    return choose


SF = ROOT / "tests" / "synthetic" / "synthetic.mtz"


def _quiet_policy(monkeypatch, calls):
    """The package's chooser, as the command line, the server and the chain
    take it, replaced by one that records being asked and stops. On a
    route that refuses first, it is never asked."""
    from depverdict.orchestrate import policy

    def chooser():
        def choose(state, rows):
            calls.append(1)
            return None
        choose.why = {}
        choose.stops_with = "routes_exhausted"
        return choose
    monkeypatch.setattr(policy, "chooser", chooser)


# ------------------------------------- the repository's mismatched pair

def test_triage_refuses_the_mismatched_pair():
    _need_fixture()
    from depverdict.triage.run import triage
    with pytest.raises(ValueError) as e:
        triage(str(SYNTH), str(MISMATCHED))
    assert "does not describe this model" in str(e.value)


def test_the_loop_refuses_the_mismatched_pair_before_anything(
        tmp_path, monkeypatch):
    _need_fixture()
    patch(monkeypatch, states=[brief(SYNTH)])
    calls = []
    out = tmp_path / "run"
    with pytest.raises(driver.ReportDoesNotDescribeModel) as e:
        driver.run(str(SYNTH), _asked(calls), str(out),
                   report=str(MISMATCHED), secondary=False)
    msg = str(e.value)
    assert "report says LEU, model has SER" in msg, msg
    assert not out.exists(), "a directory was created for a refused run"
    assert calls == [], "the chooser was asked"


def test_the_command_line_refuses_the_mismatched_pair(tmp_path,
                                                     monkeypatch):
    _need_fixture()
    from depverdict import cli
    patch(monkeypatch, states=[brief(SYNTH)])
    calls = []
    _quiet_policy(monkeypatch, calls)
    out = tmp_path / "run"
    err = io.StringIO()
    with redirect_stderr(err), redirect_stdout(io.StringIO()):
        rc = cli.main([str(SYNTH), "--sf", str(SF),
                       "--validation-report", str(MISMATCHED),
                       "--improve", "--out-dir", str(out)])
    assert rc == 2, (rc, err.getvalue())
    assert "does not describe the model" in err.getvalue(), err.getvalue()
    assert not out.exists() and calls == []


def test_the_server_refuses_the_mismatched_pair(tmp_path, monkeypatch):
    _need_fixture()
    pytest.importorskip("mcp", reason="NOT RUN, not a pass: the mcp "
                                      "package is not installed")
    from depverdict import server
    patch(monkeypatch, states=[brief(SYNTH)])
    calls = []
    _quiet_policy(monkeypatch, calls)
    out = tmp_path / "run"
    got = server.improve(str(SYNTH), str(SF), str(out),
                         validation_report=str(MISMATCHED))
    assert got.startswith("NOT RUN"), got
    assert "does not describe the model" in got, got
    assert not out.exists() and calls == []


def test_the_end_to_end_chain_records_the_loop_as_not_performed(
        tmp_path, monkeypatch):
    _need_fixture()
    from depverdict import endtoend
    patch(monkeypatch, states=[brief(SYNTH)])
    calls = []
    _quiet_policy(monkeypatch, calls)
    got = endtoend.chain(
        str(SYNTH), str(tmp_path / "chain"),
        structure_factors=str(SF), report_before=str(MISMATCHED))
    loop = got.get("local_loop") or {}
    assert calls == [], "the chooser was asked"
    assert loop.get("ran") is False, got.get("local_loop")
    assert "ReportDoesNotDescribeModel" in str(loop.get("why_not")), loop
    assert got.get("fetches_performed") == 0, got.get("fetches_performed")


# -------------------------------------------- one different name refuses

def test_one_different_name_among_agreements_refuses(tmp_path, monkeypatch):
    _need_fixture()
    rep = report_for(SYNTH, tmp_path / "in" / "r.xml", rename={("A", 12): "TRP"})
    patch(monkeypatch, states=[brief(SYNTH)])
    with pytest.raises(driver.ReportDoesNotDescribeModel) as e:
        driver.run(str(SYNTH), _asked([]), str(tmp_path / "run"),
                   report=str(rep), secondary=False)
    assert "1 of" in str(e.value) and "report says TRP" in str(e.value)


# ------------------------------- a residue the model no longer carries

def test_rows_on_removed_waters_and_additives_do_not_refuse(tmp_path,
                                                            monkeypatch):
    _need_fixture()
    rep = report_for(SYNTH, tmp_path / "in" / "r.xml",
                     extra=[("A", 901, "HOH"), ("A", 902, "HOH"),
                            ("A", 950, "GOL"), ("A", 951, "SO4")])
    rec = driver.report_identity(str(SYNTH), str(rep))
    assert rec["disagrees"] == 0 and rec["absent_from_model"] == 4, rec
    assert rec["agrees"] > 0 and rec["status"] == "agrees", rec
    patch(monkeypatch, states=[brief(SYNTH)])
    out = driver.run(str(SYNTH), _asked([]), str(tmp_path / "run"),
                     report=str(rep), secondary=False)
    assert out["report_identity"]["absent_from_model"] == 4


def test_a_report_none_of_whose_rows_the_model_carries_is_refused(
        tmp_path, monkeypatch):
    """Every row on another chain: what a renamed chain looks like. The
    triage's `all_absent` rule refuses this pair, and so does the loop,
    before the chooser is asked and before the run directory exists."""
    _need_fixture()
    st = gemmi.read_structure(str(SYNTH))
    rows = [("Z", r.seqid.num, r.name) for ch in st[0] for r in ch]
    rep = report_for(SYNTH, tmp_path / "in" / "r.xml", only_extra=True,
                     extra=rows)
    with pytest.raises(driver.ReportDoesNotDescribeModel) as e:
        driver.report_identity(str(SYNTH), str(rep))
    assert "none of its" in str(e.value), str(e.value)
    patch(monkeypatch, states=[brief(SYNTH)])
    calls = []
    with pytest.raises(driver.ReportDoesNotDescribeModel):
        driver.run(str(SYNTH), _asked(calls), str(tmp_path / "run"),
                   report=str(rep), secondary=False)
    assert not calls and not (tmp_path / "run").exists()


# ------------------------------------------------------ microheterogeneity

def test_a_position_with_two_names_agrees_with_either(tmp_path):
    _need_fixture()
    st = gemmi.read_structure(str(SYNTH))
    ch = st[0][0]
    first = ch[0]
    twin = gemmi.Residue()
    twin.name = "ALA" if first.name != "ALA" else "GLY"
    twin.seqid = first.seqid
    twin.entity_type = first.entity_type
    for atom in first:
        if atom.name in ("N", "CA", "C", "O"):
            twin.add_atom(atom)
    ch.add_residue(twin, 1)
    model = tmp_path / "microhet.pdb"
    st.write_pdb(str(model))
    for name in (first.name, twin.name):
        rep = report_for(model, tmp_path / f"r_{name}.xml",
                         rename={(ch.name, first.seqid.num): name})
        rec = driver.report_identity(str(model), str(rep))
        assert rec["disagrees"] == 0, (name, rec)


# --------------------------------------- a matching report is recorded

def test_a_matching_report_proceeds_and_is_recorded(tmp_path, monkeypatch):
    _need_fixture()
    rep = report_for(SYNTH, tmp_path / "in" / "r.xml")
    patch(monkeypatch, states=[brief(SYNTH)])
    calls = []
    out = driver.run(str(SYNTH), _asked(calls), str(tmp_path / "run"),
                     report=str(rep), secondary=False)
    ident = out["report_identity"]
    assert ident["status"] == "agrees" and ident["disagrees"] == 0, ident
    assert ident["agrees"] == ident["rows_compared"] > 0, ident
    assert calls, "the chooser was never asked on a matching report"
