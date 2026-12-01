# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""A failing arm reaches every runner as a failure.

The coverage scan runs a suite that has a `__main__` block as a script and
reads its exit status. A suite whose script mode reports a failing
assertion as not run, or whose assertions run in a child interpreter that
imports another copy of the package, exits 0 over a mutation it would
catch under pytest, and the check then reads as unconstrained. A file
whose pytest functions its script mode never calls is invisible to the
scan in the same way. The arms here hold four properties:

  - no file under `tests/` passes `AssertionError`, or a class it derives
    from, to `cannot_run` as its not-run signal, which would make every
    failed assert read as not run, and `cannot_run` refuses such a class
    when it is passed;
  - the suites whose script mode runs through `cannot_run.run_script_arms`
    exit 1 when one arm fails, run the way the scan runs a script suite,
    and print no closing sentence;
  - no suite starts the package in a child with `-I` unless it is
    declared in ISOLATED_CHILD_SUITES with its reason, because such a
    child imports the installed package rather than the copy under test;
  - the scan runs a file both ways when its script mode leaves some of
    its pytest functions unrun, and counts a kill by either run.

Each static rule is also run on a planted source and required to fire,
so a rule that could not fire fails here.

Not established: that any suite's assertions are the right ones, or that
any suite constrains any particular check. That is the scan's question.
"""

from __future__ import annotations

import ast
import importlib.util
import io
import os
import pathlib
import shutil
import subprocess
import sys
import tempfile
from contextlib import redirect_stdout

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))

import cannot_run                                           # noqa: E402
from cannot_run import not_run                              # noqa: E402

#: The classes an `assert` raises or derives from. Passed as the not-run
#: signal, any of them makes a failed assertion indistinguishable from a
#: control that could not run.
ASSERTION_CLASSES = {"AssertionError", "Exception", "BaseException"}

#: The argument position of the signal class in each helper.
SIGNAL_ARG = {"not_run": 1, "skip_types": 0, "run_script_arms": 1}

#: Suites whose script mode goes through `run_script_arms`, planted with
#: a failing arm by the behavioural arm below.
SCRIPT_RUNNER_SUITES = ("test_ccp4_resolver.py", "test_report_chain_claims.py",
                        "test_stop_conditions_named.py",
                        "test_four_survivors.py")

_ISOLATED = ("its children are started with -I, so with the package "
             "installed editable they import the installed tree; inside "
             "the coverage scan's sandbox their assertions cannot detect "
             "a change to the copy under test")

#: Suites that start the package in an `-I` child, each with the
#: reason it is listed. A suite that stops doing so must leave this list,
#: and a suite that starts doing so must be added here or use
#: `child_interpreter` instead.
ISOLATED_CHILD_SUITES = {
    "test_advise_ligand_geometry_reachable.py": _ISOLATED,
    "test_build_package.py": _ISOLATED,
    "test_integrity_governs.py": _ISOLATED,
    "test_ligands.py": _ISOLATED,
    "test_multistructure_notes.py": _ISOLATED,
    "test_refine_end_to_end.py": _ISOLATED,
    "test_refine_writes_are_guarded.py": _ISOLATED,
    "test_waters_end_to_end.py": _ISOLATED,
}


def _sources(pattern: str = "*.py"):
    for q in sorted(HERE.rglob(pattern)):
        if "__pycache__" in q.parts:
            continue
        yield q.relative_to(ROOT).as_posix(), q.read_text(errors="replace")


def assertion_signals(src: str, name: str) -> list:
    """Calls that hand `cannot_run` a class every failed assert raises."""
    out = []
    for node in ast.walk(ast.parse(src)):
        if not isinstance(node, ast.Call):
            continue
        f = node.func
        fname = (f.id if isinstance(f, ast.Name)
                 else f.attr if isinstance(f, ast.Attribute) else None)
        if fname not in SIGNAL_ARG:
            continue
        pos = SIGNAL_ARG[fname]
        cand = (node.args[pos] if len(node.args) > pos
                else next((k.value for k in node.keywords
                           if k.arg == "fallback"), None))
        if isinstance(cand, ast.Name) and cand.id in ASSERTION_CLASSES:
            out.append(f"{name}:{node.lineno}: {fname}(..., {cand.id})")
    return out


def isolated_children(src: str, name: str) -> list:
    """Argument lists that start `-m depverdict...` under `-I`."""
    out = []
    for node in ast.walk(ast.parse(src)):
        if not isinstance(node, (ast.List, ast.Tuple)):
            continue
        vals = [e.value if isinstance(e, ast.Constant)
                and isinstance(e.value, str) else None for e in node.elts]
        if "-I" not in vals:
            continue
        if any(v == "-m" and str(vals[i + 1] or "").startswith("depverdict")
               for i, v in enumerate(vals[:-1])):
            out.append(f"{name}:{node.lineno}")
    return out


# ------------------------------------------------------------ signal ----
def test_no_file_passes_an_assertion_class_as_its_not_run_signal() -> None:
    bad, looked = [], 0
    for name, src in _sources():
        looked += 1
        bad += assertion_signals(src, name)
    assert looked, "no file under tests/ was read"
    assert not bad, (
        "these calls pass a class that every failed assert raises as the "
        "not-run signal, so in script mode a failure reads as not run and "
        "the suite exits 0:\n  " + "\n  ".join(bad))
    print(f"  ok   none of {looked} files under tests/ passes an assertion "
          f"class as its not-run signal")


def test_the_signal_rule_fires_on_a_planted_call() -> None:
    planted = ("from cannot_run import not_run, skip_types\n"
               "_s = skip_types(AssertionError)\n"
               "not_run('absent', AssertionError)\n"
               "not_run('absent', fallback=Exception)\n"
               "class Mine(Exception):\n    pass\n"
               "not_run('absent', Mine)\n")
    got = assertion_signals(planted, "planted.py")
    assert len(got) == 3, got
    print("  ok   the signal rule names three planted calls and passes "
          "the one with the suite's own class")


def test_cannot_run_refuses_an_assertion_class() -> None:
    for cls in (AssertionError, Exception):
        for call in (lambda c: cannot_run.not_run("absent", c),
                     lambda c: cannot_run.skip_types(c)):
            try:
                call(cls)
            except TypeError:
                continue
            except BaseException as e:                       # noqa: BLE001
                raise AssertionError(
                    f"{cls.__name__} raised {type(e).__name__}, not the "
                    f"TypeError that refuses it") from None
            raise AssertionError(f"{cls.__name__} was accepted")
    print("  ok   cannot_run refuses AssertionError and Exception as a "
          "not-run signal")


# ------------------------------------------------------- script runner ----
class _Absent(Exception):
    pass


def _runner(arms) -> tuple:
    buf = io.StringIO()
    with redirect_stdout(buf):
        rc = cannot_run.run_script_arms(arms, _Absent, "CLOSING SENTENCE")
    return rc, buf.getvalue()


def test_the_script_runner_reports_each_outcome() -> None:
    def ok():
        pass

    def bad():
        assert False, "a planted failure"

    def absent():
        raise _Absent("an input is absent")

    def crash():
        raise KeyError("a planted crash")

    cases = [((ok, bad), 1, False), ((ok, crash), 1, False),
             ((absent, bad), 1, False), ((absent,), 2, False),
             ((ok, absent), 0, False), ((ok, ok), 0, True)]
    for arms, want_rc, closes in cases:
        rc, out = _runner(arms)
        names = [a.__name__ for a in arms]
        assert rc == want_rc, (names, rc, out)
        assert ("CLOSING SENTENCE" in out) is closes, (names, out)
    rc, out = _runner((ok, bad))
    assert "FAIL" in out and "a planted failure" in out, out
    print("  ok   a failure exits 1, nothing run exits 2, and the closing "
          "sentence is printed only when every arm ran and passed")


def _plant(src: str) -> tuple:
    """`src` with its first listed arm replaced by a failing one."""
    tree = ast.parse(src)
    first = None
    for node in tree.body:
        if (isinstance(node, ast.Assign)
                and any(isinstance(t, ast.Name) and t.id == "ARMS"
                        for t in node.targets)):
            first = node.value.elts[0].id
    assert first, "the suite defines no ARMS tuple"
    anchor = "\nARMS = ("
    assert src.count(anchor) == 1, "ARMS is not defined exactly once"
    planted = src.replace(
        anchor, f"\ndef {first}():\n    assert False, 'PLANTED FAILURE'\n\n"
        + anchor)
    assert "PLANTED FAILURE" in planted
    return first, planted


def test_a_planted_failure_exits_one_in_script_mode() -> None:
    """Each script-runner suite, one arm made to fail, run as the scan runs it.

    The sandbox holds the planted suite and the two helpers it imports,
    and links the package. A child started inside it imports the linked
    tree, whose resolved path lies outside the sandbox, so the arms that
    start a child report themselves as not run there; the planted arm
    runs in the suite's own process and fails. A failing arm exits 1
    whatever else ran.
    """
    with tempfile.TemporaryDirectory() as td:
        box = pathlib.Path(td)
        (box / "tests").mkdir()
        try:
            (box / "depverdict").symlink_to(ROOT / "depverdict",
                                          target_is_directory=True)
        except OSError:
            # A platform without unprivileged links gets a copy. A child
            # then imports the sandbox's own copy, so the arms that start
            # one run as well; the planted arm fails either way.
            shutil.copytree(ROOT / "depverdict", box / "depverdict",
                            ignore=shutil.ignore_patterns("__pycache__",
                                                          "*.pyc"))
        for helper in ("cannot_run.py", "child_interpreter.py"):
            (box / "tests" / helper).write_text((HERE / helper).read_text())
        env = dict(os.environ)
        env["PYTHONPATH"] = str(box)
        for suite in SCRIPT_RUNNER_SUITES:
            first, planted = _plant((HERE / suite).read_text())
            (box / "tests" / suite).write_text(planted)
            r = subprocess.run(
                [sys.executable, "-E", "-s", "-c",
                 "import sys, runpy; sys.path.insert(0, '.'); "
                 f"runpy.run_path('tests/{suite}', run_name='__main__')"],
                cwd=str(box), capture_output=True, text=True, timeout=600,
                env=env)
            out = (r.stdout or "") + (r.stderr or "")
            assert r.returncode == 1, (
                f"{suite} with {first} failing exited {r.returncode} in "
                f"script mode, so the scan would read the failure as a "
                f"pass:\n{out[-800:]}")
            assert any("FAIL" in ln and first in ln and "PLANTED" in ln
                       for ln in out.splitlines()), (
                f"{suite} exited 1 without naming the planted arm:\n"
                f"{out[-800:]}")
    print(f"  ok   each of {len(SCRIPT_RUNNER_SUITES)} suites exits 1 on a "
          f"planted failure in script mode and names the arm")


# --------------------------------------------------------- -I children ----
def test_no_undeclared_suite_starts_an_isolated_child() -> None:
    found = {}
    for name, src in _sources("test_*.py"):
        hits = isolated_children(src, name)
        if hits:
            found[pathlib.Path(name).name] = hits
    undeclared = {k: v for k, v in found.items()
                  if k not in ISOLATED_CHILD_SUITES}
    stale = sorted(k for k in ISOLATED_CHILD_SUITES if k not in found)
    assert not undeclared, (
        f"these suites start `-m depverdict` under -I and are not declared: "
        f"{undeclared}. {_ISOLATED}. Start the child with "
        f"child_interpreter.CHILD_FLAGS from the tree and check "
        f"child_interpreter.imports_tree first.")
    assert not stale, (
        f"these suites are declared as starting an -I child and do not, "
        f"so the declaration is out of date: {stale}")
    print(f"  ok   {len(found)} suite(s) start an -I child of the package, "
          f"each declared with its reason; none undeclared")


def test_the_isolated_child_rule_fires_on_a_planted_call() -> None:
    planted = ("import sys, subprocess\n"
               "subprocess.run([sys.executable, '-I', '-m', 'depverdict', 'm'])\n"
               "subprocess.run([sys.executable, '-s', '-m', 'depverdict', 'm'])\n"
               "subprocess.run([sys.executable, '-I', 'tests/x.py'])\n")
    got = isolated_children(planted, "planted.py")
    assert got == ["planted.py:2"], got
    print("  ok   the -I rule names the planted -m depverdict child and "
          "passes the -s child and the -I script")


# ---------------------------------------------- the scan runs both ways ----
def _scan():
    spec = importlib.util.spec_from_file_location(
        "_mutscan_for_invocation", ROOT / "bench" / "measure_mutation_coverage.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_the_scan_runs_a_file_both_ways_where_script_mode_misses_a_test() -> None:
    mc = _scan()
    replay = ("def test_a():\n    assert True\n"
              "def main():\n"
              "    for k, v in sorted(globals().items()):\n"
              "        if k.startswith('test_'):\n            v()\n"
              "    return 0\n"
              "if __name__ == '__main__':\n    raise SystemExit(main())\n")
    wrapper = ("def check_a():\n    assert True\n"
               "def test_a():\n    check_a()\n"
               "def main():\n    check_a()\n    return 0\n"
               "if __name__ == '__main__':\n    raise SystemExit(main())\n")
    missed = ("def check_a():\n    assert True\n"
              "def test_a():\n    check_a()\n"
              "def test_b():\n    assert 1 + 1 == 2\n"
              "def main():\n    check_a()\n    return 0\n"
              "if __name__ == '__main__':\n    raise SystemExit(main())\n")
    by_pytest = ("import pytest\ndef test_a():\n    assert True\n"
                 "if __name__ == '__main__':\n"
                 "    raise SystemExit(pytest.main([__file__]))\n")
    only_tests = "def test_a():\n    assert True\n"
    want = {"replay": ("script", replay), "wrapper": ("script", wrapper),
            "missed": ("both", missed), "by_pytest": ("script", by_pytest),
            "only_tests": ("pytest", only_tests)}
    for label, (expect, src) in want.items():
        got = mc.invocation_of_source(src)
        assert got == expect, (label, got, expect)
    assert mc.tests_script_mode_misses(missed) == ["test_b"], \
        mc.tests_script_mode_misses(missed)
    combine = mc.combine_verdicts
    assert combine("passed", "killed") == "killed"
    assert combine("killed", "passed") == "killed"
    assert combine("passed", "passed") == "passed"
    assert combine("could_not_run", "passed") == "passed"
    assert combine("could_not_run", "could_not_run") == "could_not_run"
    assert combine("timeout", "passed") == "timeout"
    print("  ok   a file whose script mode misses a pytest function is run "
          "both ways, and a kill by either run counts")


def test_the_scan_counts_a_kill_by_the_pytest_half_of_a_mixed_suite() -> None:
    """The scan's own suite runner, on a file whose script mode passes and
    whose unrun pytest function fails, records a kill; with that function
    passing it records a pass."""
    mc = _scan()
    src = ("def check_a():\n    assert True\n"
           "def test_a():\n    check_a()\n"
           "def test_b():\n    assert {verdict}, 'the pytest half'\n"
           "def main():\n    check_a()\n    return 0\n"
           "if __name__ == '__main__':\n    raise SystemExit(main())\n")
    rel = "tests/test_planted_mixed.py"
    try:
        import pytest  # noqa: F401
    except ImportError:
        not_run("pytest is not importable, so the pytest half cannot run",
                NotRunHere)
    for verdict, want in (("False", "killed"), ("True", "passed")):
        with tempfile.TemporaryDirectory() as td:
            box = pathlib.Path(td)
            (box / "tests").mkdir()
            (box / rel).write_text(src.format(verdict=verdict))
            mc.INVOCATION[rel] = mc.invocation_of_source(
                (box / rel).read_text())
            assert mc.INVOCATION[rel] == "both", mc.INVOCATION[rel]
            got, detail = mc._run_suite(rel, box)
        assert got == want, (verdict, got, detail)
    print("  ok   the scan records a kill made only by the pytest half of a "
          "mixed suite, and a pass when that half passes")


ARMS = (
    test_no_file_passes_an_assertion_class_as_its_not_run_signal,
    test_the_signal_rule_fires_on_a_planted_call,
    test_cannot_run_refuses_an_assertion_class,
    test_the_script_runner_reports_each_outcome,
    test_a_planted_failure_exits_one_in_script_mode,
    test_no_undeclared_suite_starts_an_isolated_child,
    test_the_isolated_child_rule_fires_on_a_planted_call,
    test_the_scan_runs_a_file_both_ways_where_script_mode_misses_a_test,
    test_the_scan_counts_a_kill_by_the_pytest_half_of_a_mixed_suite,
)


class NotRunHere(Exception):
    """This file's signal that an arm could not run. Never a failure."""


if __name__ == "__main__":
    raise SystemExit(cannot_run.run_script_arms(
        ARMS, NotRunHere,
        "a failing arm reaches the script runner, the scan and pytest as a "
        "failure"))
