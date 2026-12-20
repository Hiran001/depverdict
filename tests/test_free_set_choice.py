# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""Where a reflection file's two descriptions of its test set name
different reflections, the run stops before any edit and the user chooses.

A structure-factor mmCIF can state its test set twice: `_refln.status`
marks a test reflection 'f', and the free-flag column
(`_refln.pdbx_r_free_flag`) carries a value per reflection. Where the two
name different test sets over the reflections with an observation, which
one a refinement holds out is the user's choice, made with `free_set`
('status' or 'flag'; `--free-set` on the command line). What each arm
establishes:

  * **Without a choice nothing is refined against such a file**: the
    reader raises `FreeSetsDisagree`, whose message names both sets with
    their sizes over one stated denominator, in neutral words.
  * **'status' takes the reflections marked 'f', 'flag' the free-flag
    column's own test set**, each as REFMAC reads the file it is handed,
    and REFMAC's own log counts the chosen set as free (needs CCP4).
  * **A file whose two columns agree is read exactly as without a
    choice**, byte for byte, whatever the choice.
  * **A free-flag column that names no test set of its own** leaves only
    'status' usable, and the message says so.
  * **The decision loop and the end-to-end chain stop before anything is
    written or sent**, the loop's run record and every row of its
    decision log carry the choice, and the readable log states it.
  * **Both transports take the choice**: the command line's `--free-set`
    with `--improve` and `--end-to-end` only, and the `free_set`
    parameter of the `improve` and `end_to_end` tools.

The fixture follows one published pattern: a two-valued flag whose
minority value marks a small test set, and a status column marking a much
larger set of reflections, all of which carry the flag's majority value.
Every fixture is built here from the synthetic reflections. One arm
runs REFMAC and reports could-not-run without CCP4; none needs the
network.
"""
from __future__ import annotations

import ast
import hashlib
import importlib.util
import json
import pathlib
import sys

import numpy as np
import pytest

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))

from depverdict.orchestrate import driver  # noqa: E402
from depverdict.refine import refmac  # noqa: E402

SYNTH = HERE / "synthetic" / "synthetic.cif"

#: Words a message about two columns that name different test sets does
#: not use: it states what the file carries, and assigns no fault.
BLAME = ("faulty", "wrong", "erroneous", "error", "incorrect", "invalid",
         "corrupt", "inconsistent", "mistake", "bad ")


def _load(name):
    spec = importlib.util.spec_from_file_location(name, HERE / f"{name}.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def _T():
    """The fixture writers of the deposited test-set suite."""
    return _load("test_deposited_test_set_reaches_refinement")


def _need(name):
    """A name this suite exercises, or a failure naming it. Looked up when
    an arm runs, so each arm fails on its own on a package without it."""
    got = getattr(refmac, name, None)
    assert got is not None, f"refmac.{name} does not exist"
    return got


def _two_sets(n):
    """The two columns of the fixture over `n` reflections: a flag taking
    1 on one reflection in 40 and 0 elsewhere, and a status marking 'f'
    two reflections in five among those carrying flag 0."""
    i = np.arange(n)
    flags = np.where((i * 7) % 40 == 0, 1, 0)
    status = np.where((flags == 0) & ((i * 3) % 5 < 2), "f", "o")
    return flags, status


def _disagreeing(tmp_path, name="sets-sf.cif"):
    T = _T()
    _src, a, _lab = T._source()
    flags, status = _two_sets(len(a))
    p = T.sf_cif(tmp_path / "in" / name, flags=flags, status=status)
    return T, p, flags, status, a


def _sha(p):
    return hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()


def _tree(d):
    d = pathlib.Path(d)
    return sorted(str(x.relative_to(d)) for x in d.rglob("*"))


# ------------------------------------------- without a choice, nothing runs

def test_without_a_choice_the_reader_stops_and_names_both_sets(tmp_path):
    T, p, flags, status, a = _disagreeing(tmp_path)
    disagree = _need("FreeSetsDisagree")
    before = _tree(tmp_path)
    with pytest.raises(disagree) as got:
        refmac.reflections_for_refinement(p)
    rec = got.value.record
    n = len(a)
    want_status = int((status == "f").sum())
    want_flag = int((flags == 1).sum())
    assert rec["reflections_with_an_observation"] == n, rec
    assert rec["status_column_test_set"] == want_status, rec
    assert rec["flag_column_test_set"] == want_flag, rec
    assert rec["flag_column_test_value"] == 1, rec
    msg = str(got.value)
    assert "name different test sets" in msg, msg
    for what in ("status column", "free-flag column", str(n),
                 str(want_status), str(want_flag), "--free-set",
                 "free_set"):
        assert what in msg, (what, msg)
    low = msg.lower()
    assert not [w for w in BLAME if w in low], (
        [w for w in BLAME if w in low], msg)
    # The question is asked without writing anything.
    q = _need("free_set_question")(p)
    assert q["status_column_test_set"] == want_status
    assert q["message"] == msg
    assert _tree(tmp_path) == before


def test_status_takes_the_reflections_marked_f(tmp_path):
    T, p, flags, status, _a = _disagreeing(tmp_path)
    with _need("free_set_choice")("status"):
        mtz, rec = T.handed(p, tmp_path)
    got, v = T.as_refmac_reads(mtz)
    assert got == T.deposited(flags, status), (len(got), v)
    assert rec["disagreement"]["chosen"] == "status", rec
    assert "free_set='status'" in rec["source"], rec["source"]
    assert rec["verified_per_index"] is True, rec


def test_flag_takes_the_free_flag_columns_own_test_set(tmp_path):
    T, p, flags, _status, a = _disagreeing(tmp_path)
    with _need("free_set_choice")("flag"):
        mtz, rec = T.handed(p, tmp_path)
    got, v = T.as_refmac_reads(mtz)
    assert got == T.index_set(a[:, :3], flags == 1), (len(got), v)
    assert rec["disagreement"]["chosen"] == "flag", rec
    assert "free_set='flag'" in rec["source"], rec["source"]
    # REFMAC already reads flag 1 on this file, so nothing is rewritten.
    assert rec["rewritten"] is False and rec["verified_per_index"], rec


def test_refmac_itself_holds_out_the_chosen_test_set(tmp_path):
    """REFMAC at zero cycles on the synthetic model, once per choice: the
    percentage of free reflections its own log reports is the chosen
    set's. That line is read rather than the first count of free
    reflections, because under 'flag' REFMAC first counts flag 0, finds it
    on more than half of the reflections and switches to flag 1, and the
    log says so. Needs CCP4's refmac5, and reports could-not-run without
    it."""
    import re
    T, p, flags, status, a = _disagreeing(tmp_path)
    T._refmac_or_skip()
    for c, want, value in (("status", int((status == "f").sum()), 0),
                           ("flag", int((flags == 1).sum()), 1)):
        with _need("free_set_choice")(c):
            res = refmac.run(str(SYNTH), str(p), str(tmp_path / f"out_{c}"),
                             ncyc=0, require_ligands_preserved=False)
        text = pathlib.Path(res["log"]).read_text(errors="replace")
        pct = re.findall(r"Percentage of free reflections\s*=\s*([\d.]+)",
                         text)
        assert pct, f"{c}: REFMAC's log states no percentage of free"
        assert round(float(pct[-1]) * len(a) / 100) == want, (
            c, pct[-1], want, len(a))
        assert res["test_set"]["disagreement"]["chosen"] == c
        assert res["test_set"]["refmac_log_states"]["value"] == value, (
            c, res["test_set"]["refmac_log_states"])


def test_a_file_whose_columns_agree_is_read_as_without_a_choice(tmp_path):
    """The deposited test-set suite's own fixture: status 'f' marks every
    reflection carrying the test value and no other."""
    T = _T()
    _src, a, _lab = T._source()
    fl = T.scheme(len(a))
    p = T.sf_cif(tmp_path / "in" / "agree-sf.cif", flags=fl,
                 status=T.marked(fl))
    choice = _need("free_set_choice")
    out = {}
    for c in (None, "status", "flag"):
        with choice(c):
            T.handed(p, tmp_path, name=f"o_{c}")
            rec = refmac.reflections_for_refinement(p)[3]
        out[c] = (_sha(tmp_path / f"o_{c}" / "reflections_from_mmcif.mtz"),
                  json.dumps(rec, sort_keys=True))
        assert "disagreement" not in rec and rec["flag_and_status_agree"]
    assert out["status"] == out[None] and out["flag"] == out[None], out


def test_a_flag_naming_no_test_set_of_its_own_leaves_only_status(tmp_path):
    T = _T()
    _src, a, _lab = T._source()
    flags, status = _two_sets(len(a))
    flags = np.where(flags == 1, 1, (np.arange(len(a)) % 3) * 2)  # 0, 2, 4
    p = T.sf_cif(tmp_path / "in" / "many-sf.cif", flags=flags,
                 status=status)
    disagree = _need("FreeSetsDisagree")
    with pytest.raises(disagree) as got:
        refmac.reflections_for_refinement(p)
    assert got.value.record["flag_column_test_set"] is None
    assert "does not name a test set on its own" in str(got.value)
    assert "--free-set flag" not in str(got.value), str(got.value)
    with _need("free_set_choice")("flag"):
        with pytest.raises(refmac.TestSetNotIdentified) as flag:
            refmac.reflections_for_refinement(p)
    assert not isinstance(flag.value, disagree), flag.value
    with _need("free_set_choice")("status"):
        mtz, rec = T.handed(p, tmp_path)
    got_set, _v = T.as_refmac_reads(mtz)
    assert got_set == T.deposited(flags, status)


def test_the_choice_is_validated_and_scoped():
    resolve = _need("resolve_free_set")
    assert [resolve(v) for v in (None, "status", "flag")] == [
        None, "status", "flag"]
    for bad in ("", "Status", "both", 1):
        with pytest.raises(ValueError):
            resolve(bad)
    choice, now = _need("free_set_choice"), _need("free_set_in_force")
    assert now() is None
    with choice("flag"):
        assert now() == "flag"
        with choice(None):
            assert now() is None
        assert now() == "flag"
    assert now() is None
    with pytest.raises(ValueError):
        with choice("both"):
            pass
    assert now() is None


# ------------------------------------------ the loop and the end-to-end chain

def test_the_loop_stops_before_anything_is_written(tmp_path):
    if not SYNTH.is_file():
        pytest.skip("NOT RUN, not a pass: tests/synthetic/synthetic.cif is "
                    "absent; tests/make_synthetic.py builds it")
    _T_, p, flags, status, _a = _disagreeing(tmp_path)
    digests = (_sha(SYNTH), _sha(p))
    out = tmp_path / "run"
    with pytest.raises(driver.DriverError) as got:
        driver.run(str(SYNTH), lambda s, rows: None, str(out),
                   reflections=str(p), secondary=False)
    msg = str(got.value)
    assert "name different test sets" in msg, msg
    assert str(int((status == "f").sum())) in msg
    assert str(int((flags == 1).sum())) in msg
    assert "before anything was written" in msg, msg
    assert not out.exists(), _tree(out)
    with pytest.raises(ValueError):
        driver.run(str(SYNTH), lambda s, rows: None, str(out),
                   reflections=str(p), secondary=False, free_set="both")
    assert not out.exists()
    assert (_sha(SYNTH), _sha(p)) == digests


@pytest.mark.parametrize("which", ["flag", "status", "neither", "absent"])
def test_the_question_sets_the_model_headers_count_beside_both_sets(
        tmp_path, which):
    """The header's free-reflection count is stated with the set it equals.
    It informs the choice: whatever it says, the run stops without one, and
    with one the chosen set is used."""
    import gemmi
    _T_, p, flags, status, _a = _disagreeing(tmp_path)
    sizes = {"flag": int((flags == 1).sum()),
             "status": int((status == "f").sum())}
    n = sizes.get(which, 7)
    assert len({*sizes.values(), 7}) == 3
    model = tmp_path / "model.cif"
    doc = gemmi.cif.Document()
    b = doc.add_new_block("m")
    b.set_pair("_refine.entry_id", "m")
    b.set_pair("_refine.pdbx_refine_id", "'X-RAY DIFFRACTION'")
    if which != "absent":
        b.set_pair("_refine.ls_number_reflns_R_free", str(n))
    loop = b.init_loop("_atom_site.", [
        "group_PDB", "id", "type_symbol", "label_atom_id", "label_alt_id",
        "label_comp_id", "label_asym_id", "label_entity_id", "label_seq_id",
        "Cartn_x", "Cartn_y", "Cartn_z", "occupancy", "B_iso_or_equiv",
        "auth_seq_id", "auth_asym_id", "pdbx_PDB_model_num"])
    loop.add_row(["ATOM", "1", "C", "CA", ".", "ALA", "A", "1", "1", "0",
                  "0", "0", "1", "20", "1", "A", "1"])
    doc.write_file(str(model))
    with pytest.raises(driver.DriverError) as got:
        driver.free_set_for_the_run(str(p), None, str(model))
    msg = str(got.value)
    said = {"flag": f"reports {n} free reflections, the size of the "
                    f"free-flag column's set",
            "status": f"reports {n} free reflections, the size of the "
                      f"status column's set",
            "neither": f"reports {n} free reflections, which is the size "
                       f"of neither set"}
    if which == "absent":
        assert "header reports" not in msg, msg
    else:
        assert said[which] in msg, msg
    assert not [w for w in BLAME if w in msg.lower()], msg
    for choice in ("status", "flag"):
        e = driver.free_set_for_the_run(str(p), choice, str(model))
        assert e["applied"] is True and e["test_set"] == sizes[choice]
        assert e["question"]["model_header"]["equals"] == (
            which if which in sizes else None)


def test_the_loop_and_the_chain_hand_the_model_to_the_question():
    """Both callers pass the model, so the count is in the message a user
    reads and not only in the function's answer."""
    for mod in ("orchestrate/driver.py", "endtoend.py"):
        tree = ast.parse((ROOT / "depverdict" / mod).read_text())
        calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call)
                 and (getattr(n.func, "id", None) == "free_set_for_the_run"
                      or getattr(n.func, "attr", None)
                      == "free_set_for_the_run")]
        assert len(calls) == 1, (mod, len(calls))
        assert len(calls[0].args) == 3, (mod, ast.dump(calls[0])[:200])


def test_the_run_record_and_every_row_carry_the_choice(tmp_path,
                                                       monkeypatch):
    if not SYNTH.is_file():
        pytest.skip("NOT RUN, not a pass: tests/synthetic/synthetic.cif is "
                    "absent; tests/make_synthetic.py builds it")
    H = _load("test_orchestrate_driver")
    _T_, p, flags, status, _a = _disagreeing(tmp_path)
    for c, size in (("status", int((status == "f").sum())),
                    ("flag", int((flags == 1).sum()))):
        H.patch(monkeypatch, resolved=H.stub_resolved(),
                states=[H.brief(H.SYNTH) for _ in range(4)])
        seq = [H.decision(operation_id="stub.op")]

        def choose(state, rows):
            return seq.pop(0) if seq else None
        out = tmp_path / f"run_{c}"
        got = driver.run(str(H.SYNTH), choose, str(out),
                         reflections=str(p), secondary=False,
                         phase_gate=False, free_set=c)
        rec = json.loads((out / "run_record.json").read_text())
        for summary in (got, rec):
            fs = summary["free_set"]
            assert fs["chosen"] == c and fs["applied"] is True, fs
            assert fs["test_set"] == size, (c, fs)
        rows = [json.loads(x) for x in pathlib.Path(
            rec["decision_log"]).read_text().splitlines()]
        assert rows and all(r["free_set"] == c for r in rows), [
            r.get("free_set") for r in rows]
        md = (out / "DECISION_LOG.md").read_text()
        assert f"free_set='{c}'" in md and "name different test sets" in md


def test_a_choice_on_a_file_that_needs_none_is_recorded_as_not_applied(
        tmp_path, monkeypatch):
    if not SYNTH.is_file():
        pytest.skip("NOT RUN, not a pass: tests/synthetic/synthetic.cif is "
                    "absent; tests/make_synthetic.py builds it")
    H = _load("test_orchestrate_driver")
    H.patch(monkeypatch, resolved=H.stub_resolved(),
            states=[H.brief(H.SYNTH)])
    out = tmp_path / "run"
    got = driver.run(str(H.SYNTH), lambda s, rows: None, str(out),
                     reflections=str(HERE / "synthetic" / "synthetic.mtz"),
                     secondary=False, free_set="flag")
    assert got["free_set"]["applied"] is False, got["free_set"]
    assert got["free_set"]["chosen"] == "flag"
    assert "no choice is needed" in got["free_set"]["why"]


def test_the_chain_stops_before_anything_is_sent(tmp_path, monkeypatch):
    if not SYNTH.is_file():
        pytest.skip("NOT RUN, not a pass: tests/synthetic/synthetic.cif is "
                    "absent; tests/make_synthetic.py builds it")
    from depverdict import endtoend, fetch_report
    _T_, p, _flags, _status, _a = _disagreeing(tmp_path)
    sent = []
    monkeypatch.setattr(fetch_report, "fetch",
                        lambda *a, **k: sent.append(a) or {})
    out = tmp_path / "e2e"
    for kw in ({}, {fetch_report.CONSENT_ARG: True}):
        with pytest.raises(endtoend.ChainRefused) as got:
            endtoend.chain(str(SYNTH), str(out), structure_factors=str(p),
                           **kw)
        assert "name different test sets" in str(got.value), got.value
        assert "Nothing has been sent" in str(got.value)
    with pytest.raises(endtoend.ChainRefused):
        endtoend.chain(str(SYNTH), str(out), structure_factors=str(p),
                       free_set="both")
    assert not sent and not out.exists()


# ------------------------------------------------- both transports take it

class _Ran:
    def __init__(self, returncode, stdout, stderr):
        self.returncode, self.stdout, self.stderr = returncode, stdout, stderr


def _cli(*args, cwd):
    """The command line, in this process, so that it runs the package this
    suite imported (a child interpreter would import the installed one)."""
    import contextlib
    import io
    import os
    from depverdict import cli
    out, err = io.StringIO(), io.StringIO()
    here = os.getcwd()
    os.chdir(str(cwd))
    try:
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            try:
                rc = cli.main(list(args))
            except SystemExit as exc:
                rc = exc.code
    finally:
        os.chdir(here)
    return _Ran(rc, out.getvalue(), err.getvalue())


def test_the_command_line_stops_the_loop_and_takes_the_choice(tmp_path):
    if not SYNTH.is_file():
        pytest.skip("NOT RUN, not a pass: tests/synthetic/synthetic.cif is "
                    "absent; tests/make_synthetic.py builds it")
    _T_, p, _flags, _status, _a = _disagreeing(tmp_path)
    out = tmp_path / "improve"
    r = _cli(str(SYNTH), "--improve", "--sf", str(p), "--out-dir", str(out),
             cwd=tmp_path)
    assert r.returncode == 2, (r.returncode, r.stderr[-800:])
    assert "name different test sets" in r.stderr, r.stderr[-800:]
    assert not out.exists()
    # Read by --improve and --end-to-end only.
    r = _cli(str(SYNTH), "--sf", str(p), "--free-set", "status",
             cwd=tmp_path)
    assert r.returncode == 2 and "--free-set" in r.stderr, r.stderr[-800:]
    r = _cli(str(SYNTH), "--improve", "--sf", str(p), "--out-dir", str(out),
             "--free-set", "both", cwd=tmp_path)
    assert r.returncode == 2 and "invalid choice" in r.stderr, r.stderr
    assert not out.exists()


def _server_functions():
    tree = ast.parse((ROOT / "depverdict" / "server.py").read_text())
    return {n.name: n for n in ast.walk(tree)
            if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))}


@pytest.mark.parametrize("tool", ["improve", "end_to_end"])
def test_each_loop_tool_declares_the_choice_and_passes_it_on(tool):
    """Each tool, by name: the parity suite establishes only that some
    server function declares the parameter."""
    fn = _server_functions()[tool]
    a = fn.args
    params = [x.arg for x in (*a.posonlyargs, *a.args, *a.kwonlyargs)]
    assert "free_set" in params, (tool, params)
    passed = [kw for node in ast.walk(fn) if isinstance(node, ast.Call)
              for kw in node.keywords if kw.arg == "free_set"
              and isinstance(kw.value, ast.Name)
              and kw.value.id == "free_set"]
    assert passed, f"{tool} declares free_set and passes it to no call"
