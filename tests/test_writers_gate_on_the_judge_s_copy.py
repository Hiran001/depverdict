# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""A writer's own MolProbity gate measures with the copy the judge uses.

Inside one cycle two MolProbity readings bear on the same property: the
writer's pre-write gate, which can refuse the write or choose the arm that
ships, and the judge, which keeps or rolls back the cycle. The judge's
copy is chosen by the report's version and named in the state record
under `independent_quality.molprobity_copy`. The driver passes that record
to every operation that declares `molprobity_copy`, and each writer runs
every MolProbity measurement of its gate with it.

The controls:

  `gate` and `verdict_for_write` measure with a copy they are given, and
  name it, with no report to select by.

  The driver passes the state's copy to an operation that declares the
  argument and records it on the row; an operation that does not declare
  it is given none and the row says why; a decision naming its own copy
  is refused before anything runs.

  Every catalogue writer whose module measures with MolProbity declares
  the argument, so the driver reaches each of them.

  `geometry.declash` runs its plan, both scores and the refitted model's
  contact list with the copy given, and names it in its record.
  `refine.external.solve` runs both arms' scores and counts with it, with
  REFMAC replaced by a stand-in that writes nothing.

  Read from the source: every call into MolProbity's measuring functions
  in `depverdict/geometry` and `depverdict/refine` passes a copy, and the
  copy is a parameter of the function making the call, so a writer added
  later that measures without one fails here.

On nothing: a state that names no copy passes none, and the writer
selects as before; that arm is the negative half of the driver control.
"""
from __future__ import annotations

import ast
import pathlib
import sys

import pytest

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))

import test_molprobity_copy as MC                               # noqa: E402
import test_orchestrate_driver as T                             # noqa: E402

from depverdict.orchestrate import catalogue, driver              # noqa: E402
from depverdict.validate import molprobity as MP                  # noqa: E402

SYNTH = ROOT / "tests" / "synthetic" / "synthetic.cif"

#: MolProbity's measuring functions, by the names its module defines.
MEASURING = ("measure", "clash_pairs", "clashscore", "rotamer_outliers",
             "ramachandran_outliers", "gate", "verdict_for_write")

#: The two packages whose writers carry a pre-write MolProbity gate.
WRITER_PACKAGES = ("geometry", "refine")


@pytest.fixture
def two_copies(tmp_path, monkeypatch):
    return MC._install(tmp_path, monkeypatch)


def _phenix(two_copies, tmp_path):
    sel = MP.select(MC._report(tmp_path, "4-5-2 with Phenix2.2"))
    assert sel["suite"] == "phenix", sel
    return MP.copy_record(sel)


# ------------------------------------------------- the gate takes a copy

def test_the_gate_measures_with_the_copy_it_is_given(two_copies, tmp_path):
    copy = _phenix(two_copies, tmp_path)
    two_copies["calls"].clear()
    g = MP.gate(str(SYNTH), str(SYNTH), copy=copy)
    assert g["verdict"] == MP.ACCEPT, g
    assert g["molprobity_copy"]["suite"] == "phenix", g["molprobity_copy"]
    assert {s for s, _ in two_copies["calls"]} == {"phenix"}
    v = MP.verdict_for_write(str(SYNTH), str(SYNTH), copy=copy)
    assert v["molprobity_copy"]["label"] == copy["label"], v
    # Without a copy or a report the fallback measures, which is the
    # other copy here, so the arm above is caused by the argument.
    assert MP.gate(str(SYNTH), str(SYNTH))["molprobity_copy"]["suite"] \
        == "ccp4"


# ------------------------------------------- the driver passes the copy

def _brief_naming(copy):
    b = T.brief(SYNTH)
    if copy is not None:
        b["independent_quality"]["molprobity_copy"] = copy
    return b


def test_the_driver_passes_the_judge_s_copy_to_a_writer_that_declares_it(
        tmp_path, monkeypatch):
    seen = []

    def writer(*, model, out_dir, molprobity_copy=None):
        seen.append(molprobity_copy)
        return T.stub_call(model=model, out_dir=out_dir)
    b = _brief_naming(MC.B)
    row = T.run_one(tmp_path, monkeypatch, states=[b, b], op=writer)
    assert seen == [MC.B], seen
    op = row["operation"]
    assert "molprobity_copy" in op["arguments_supplied_by_driver"], op
    assert op["molprobity_copy_for_its_own_gate"] == MC.B["label"], op


def test_no_copy_is_passed_where_none_is_declared_or_none_was_measured(
        tmp_path, monkeypatch):
    got = []

    def undeclared(*, model, out_dir, **kw):
        got.append(kw.get("molprobity_copy"))
        return T.stub_call(model=model, out_dir=out_dir)
    b = _brief_naming(MC.B)
    row = T.run_one(tmp_path / "a", monkeypatch, states=[b, b],
                    op=undeclared)
    assert got == [None], got
    assert "declares no molprobity_copy" in \
        row["operation"]["molprobity_copy_for_its_own_gate"]

    seen = []

    def writer(*, model, out_dir, molprobity_copy=None):
        seen.append(molprobity_copy)
        return T.stub_call(model=model, out_dir=out_dir)
    nb = _brief_naming(None)
    row = T.run_one(tmp_path / "b", monkeypatch, states=[nb, nb], op=writer)
    assert seen == [None], seen
    assert "names no MolProbity copy" in \
        row["operation"]["molprobity_copy_for_its_own_gate"]


def test_a_decision_naming_its_own_copy_is_refused():
    with pytest.raises(driver.DecisionRefused) as exc:
        driver._build_kwargs(T.stub_resolved(),
                             T.decision(kwargs={"molprobity_copy": MC.A}),
                             model="m.cif", out_dir="o", maps=None,
                             reflections=None)
    assert "molprobity_copy" in str(exc.value)


def test_every_catalogue_writer_that_measures_declares_the_copy():
    """The driver passes the copy by the declared argument, so a writer
    whose module measures with MolProbity and does not declare it would
    gate on a different copy from the judge."""
    measuring = set()
    for pkg in WRITER_PACKAGES:
        for f in (ROOT / "depverdict" / pkg).glob("*.py"):
            measuring |= {(f"depverdict.{pkg}.{f.stem}", fn)
                          for fn in _measuring_functions(f)}
    reached, missing = [], []
    for o in catalogue.OPERATIONS:
        try:
            r = driver.resolve(o.id)
        except Exception:                                 # noqa: BLE001
            continue
        if (r["call"]["module"], r["call"]["function"]) not in measuring:
            continue
        if o.kind != catalogue.WRITES:
            continue
        (reached if driver._declares_molprobity_copy(r)
         else missing).append(o.id)
    assert not missing, missing
    assert {"geometry.declash", "real_space.torsion_refit",
            "refine.place_waters", "refine.external.solve"} <= set(reached), \
        reached


# ------------------------------------------- the writers forward the copy

def test_declash_runs_every_measurement_with_the_copy(monkeypatch, tmp_path):
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "refit", HERE / "test_declash_applies_its_refit.py")
    refit = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(refit)
    from depverdict.geometry import declash
    seen = []

    def plan(*a, **k):
        seen.append(("plan", k.get("molprobity_copy")))
        return {"state": "MEASURED",
                "contacts": [{"act": True, "overlap": 0.600,
                              "residues": list(refit.PAIR),
                              "weak_side": ["A", 10]}],
                "residues_to_act": [("A", 10)]}
    rec, _calls, _out = refit._resolve(monkeypatch, tmp_path, {
        "applied": True, "refined_chis": [60.0], "gain": 0.4})
    # `_resolve` installs its own stubs; reinstall recording ones over
    # them and run again with a copy.
    monkeypatch.setattr(declash, "plan", plan)
    monkeypatch.setattr(declash._mp, "measure", lambda *a, **k: (
        seen.append(("measure", k.get("copy"))) or
        {"clashscore": 3.0, "rotamer_outlier_percent": 2.0}))
    monkeypatch.setattr(declash._mp, "clash_pairs", lambda *a, **k: (
        seen.append(("clash_pairs", k.get("copy"))) or
        {"pairs": [{"residues": list(refit.PAIR), "overlap": 0.100}]}))
    rec = declash.resolve("model.cif", object(),
                          str(tmp_path / "with_copy.cif"),
                          molprobity_copy=MC.B)
    assert [k for k, _ in seen] == ["plan", "measure", "measure",
                                    "clash_pairs"], seen
    assert all(c == MC.B for _, c in seen), seen
    assert rec["molprobity_copy"]["label"] == MC.B["label"], rec


def test_external_solve_gates_both_arms_with_the_copy(monkeypatch, tmp_path):
    from depverdict.refine import cycle as _cycle
    from depverdict.refine import external as X
    from depverdict.refine import local as _local
    model = tmp_path / "in.cif"
    model.write_bytes(SYNTH.read_bytes())
    seen = []

    def counted(key):
        def fn(m, copy=None, **k):
            seen.append((key, copy))
            return {"n": 0, "molprobity_copy": (copy or {}).get("label")}
        return fn
    for key in ("molprobity_clashes", "rotamer_outliers",
                "ramachandran_outliers"):
        monkeypatch.setattr(_cycle, key, counted(key))
    monkeypatch.setattr(MP, "measure", lambda m, **k: (
        seen.append(("measure", k.get("copy"))) or
        {"clashscore": 3.0, "rotamer_outlier_percent": 2.0,
         "molprobity_copy": k.get("copy")}))
    target = {"chain": "A", "seqid": 1, "atoms": ["N", "CA", "C"]}
    monkeypatch.setattr(X, "restraint_lines", lambda t, **k: {
        "lines": ["external angle stand-in"], "n_sent": 1,
        "sent": [target], "skipped": []})
    monkeypatch.setattr(X, "measure_angle", lambda *a, **k: {
        "measured": False, "why": "a stand-in"})
    monkeypatch.setattr(X, "_library_counts", lambda m: {})
    monkeypatch.setattr(X, "_standard_geometry", lambda *a, **k: {
        "state": "NOT MEASURED", "why": "a stand-in"})
    monkeypatch.setattr(X, "_per_target", lambda *a, **k: {})
    monkeypatch.setattr(X, "imposed_count", lambda *a, **k: {
        "status": "MEASURED", "value": 1})

    def refine_locally(model, sf, out_dir, **k):
        d = pathlib.Path(out_dir)
        d.mkdir(parents=True, exist_ok=True)
        xyz = d / "out.cif"
        xyz.write_bytes(pathlib.Path(model).read_bytes())
        return {"restrained": {"xyzout": str(xyz), "log": None,
                               "r_final": 0.2, "rfree_final": 0.25,
                               "r_initial": 0.2, "rfree_initial": 0.25}}
    monkeypatch.setattr(_local, "refine_locally", refine_locally)
    rec = X.solve(str(model), str(tmp_path / "data.mtz"), [target],
                  str(tmp_path / "out"), molprobity_copy=MC.B)
    assert rec["ran"] is True, rec
    for name in ("restrained", "control"):
        arm = rec["arms"][name]
        assert arm["ran"] is True, arm
        assert arm["molprobity_before"]["molprobity_copy"] == MC.B
        assert arm["molprobity_after"]["molprobity_copy"] == MC.B
    assert seen and all(c == MC.B for _, c in seen), seen
    assert {k for k, _ in seen} == {"measure", "molprobity_clashes",
                                    "rotamer_outliers",
                                    "ramachandran_outliers"}, seen
    assert rec["molprobity_copy"]["label"] == MC.B["label"]


# ------------------------------------------------------ read from source

def _aliases(tree) -> set:
    out = set()
    for n in ast.walk(tree):
        if isinstance(n, ast.ImportFrom) and (n.module or "").endswith(
                "validate"):
            for a in n.names:
                if a.name == "molprobity":
                    out.add(a.asname or a.name)
    return out


def _calls(path) -> list:
    """`(function, line, call, copy argument)` for every call into
    MolProbity's measuring functions, with the enclosing function."""
    tree = ast.parse(pathlib.Path(path).read_text())
    al = _aliases(tree)
    if not al:
        return []
    out = []
    for fn in ast.walk(tree):
        if not isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        # A copy is the caller's when it is a parameter, and the judge's
        # own when it is a name bound to `molprobity.select(...)`.
        params = {a.arg for a in (fn.args.posonlyargs + fn.args.args
                                  + fn.args.kwonlyargs)}
        for n in ast.walk(fn):
            if (isinstance(n, ast.Assign)
                    and isinstance(n.value, ast.Call)
                    and isinstance(n.value.func, ast.Attribute)
                    and isinstance(n.value.func.value, ast.Name)
                    and n.value.func.value.id in al
                    and n.value.func.attr == "select"):
                params |= {t.id for t in n.targets
                           if isinstance(t, ast.Name)}
        for n in ast.walk(fn):
            if (isinstance(n, ast.Call)
                    and isinstance(n.func, ast.Attribute)
                    and isinstance(n.func.value, ast.Name)
                    and n.func.value.id in al
                    and n.func.attr in MEASURING):
                kw = {k.arg: k.value for k in n.keywords}
                if None in kw:
                    arg = "**"
                elif isinstance(kw.get("copy"), ast.Name) and \
                        kw["copy"].id in params:
                    arg = kw["copy"].id
                elif "copy" in kw:
                    arg = "not a parameter"
                else:
                    arg = None
                out.append((fn.name, n.lineno, n.func.attr, arg))
    return out


def _measuring_functions(path) -> set:
    """Functions of one module that call a MolProbity measuring function,
    directly or through another function of the same module."""
    tree = ast.parse(pathlib.Path(path).read_text())
    direct = {fn for fn, _, _, _ in _calls(path)}
    calls = {}
    for fn in ast.walk(tree):
        if isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
            calls[fn.name] = {n.func.id for n in ast.walk(fn)
                              if isinstance(n, ast.Call)
                              and isinstance(n.func, ast.Name)}
    out, grew = set(direct), True
    while grew:
        grew = False
        for name, callees in calls.items():
            if name not in out and callees & out:
                out.add(name)
                grew = True
    return out


def test_every_molprobity_measurement_in_a_writer_passes_a_copy():
    bare, found = [], 0
    for pkg in WRITER_PACKAGES:
        for f in sorted((ROOT / "depverdict" / pkg).glob("*.py")):
            for fn, line, call, arg in _calls(f):
                found += 1
                if arg in (None, "not a parameter"):
                    bare.append(f"depverdict/{pkg}/{f.name}:{line} {fn} "
                                f"calls {call} with copy={arg}")
    assert found >= 10, f"the scan found {found} call(s); it reads nothing"
    assert not bare, "\n".join(bare)


def test_the_source_scan_finds_a_bare_call(tmp_path):
    """The scan above can fail: a measuring call with no copy is found."""
    f = tmp_path / "writer.py"
    f.write_text("from ..validate import molprobity as _mp\n"
                 "def write(model, molprobity_copy=None):\n"
                 "    _mp.measure(model)\n"
                 "    _mp.clash_pairs(model, copy=molprobity_copy)\n"
                 "    _mp.gate(model, model, copy=OTHER)\n"
                 "def judge(model, report):\n"
                 "    copy = _mp.select(report)\n"
                 "    _mp.measure(model, copy=copy)\n"
                 "def caller(model):\n"
                 "    return write(model)\n")
    got = _calls(f)
    assert [(fn, c, a) for fn, _, c, a in got] == [
        ("write", "measure", None),
        ("write", "clash_pairs", "molprobity_copy"),
        ("write", "gate", "not a parameter"),
        ("judge", "measure", "copy")], got
    assert _measuring_functions(f) == {"write", "judge", "caller"}
