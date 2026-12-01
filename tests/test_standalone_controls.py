#!/usr/bin/env python3
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""Every standalone control in this directory is run by an ordinary test run.

Most controls here are scripts with a `main()` rather than pytest functions,
so `pytest -q` collects nothing from them and a file is exercised only if
some gate names it. A list of names in a gate has to be edited by hand when a
file is added, so the list is discovered instead: every `tests/test_*.py`
that defines `main()` is run here in a fresh interpreter. That includes a
file that also defines pytest functions, because pytest collects those
functions and never calls `main()`, so a check that only `main()` makes
would otherwise run nowhere but in a script run. A file one of whose own
pytest functions calls `main()` is left to pytest, which runs it there.

Exit status is the contract. This project's convention is: 0 passes, 2 means
the control could not run, 3 means the cohort it needs is absent, and
anything else fails. Both 2 and 3 are reported as a skip with the control's
own output, and both are required to declare in that output that nothing was
established, in any of the phrases `DECLARATIONS` lists. A skip is not
counted as a pass.

Controls needing CCP4, a Chemical Component Dictionary or the network declare
themselves by returning 2, so nothing about them is hardcoded here.

Not run here: the files named in EXCLUDED, SLOW and REPLAYED_BY_PYTEST,
each with its reason, which `test_coverage_is_printed` lists. A file that
defines `main()` and is none of these, is not run here, and whose `main()`
no pytest function calls fails `test_every_main_is_reached`.

Run: ./.venv/bin/python -I -m pytest tests/test_standalone_controls.py -q
"""
from __future__ import annotations

import ast
import pathlib
import subprocess
import sys

import pytest

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent

# Reasons, not a convenience list. Each entry says why running the file here
# would measure something other than the control.
EXCLUDED = {
    "test_standalone_controls.py": "this file",
    "test_water_sensitivity.py": "its entry points take arguments and it "
                                 "contributes pytest functions of its own",
}
# A control that is slow enough to change what an ordinary test run costs.
# Named with its reason so the coverage line can report it.
SLOW = {
    "test_ligands.py": "the ligand chemistry suite, which pytest collects "
                       "directly",
    "test_refine_end_to_end.py": "runs REFMAC",
    "test_waters_end_to_end.py": "runs REFMAC",
}


#: A file whose `main()` runs only checks that pytest functions of the
#: same file also run. Running it here would run each of them twice.
REPLAYED_BY_PYTEST = {
    "test_molprobity_gate.py": "its main() runs the PORTABLE and "
                               "NEEDS_THE_CASE tables, and every entry of "
                               "both is called by a pytest function of the "
                               "same file; the case entries run MolProbity "
                               "on the case models",
}


def _tree(path: pathlib.Path):
    try:
        return ast.parse(path.read_text(errors="replace"))
    except SyntaxError:
        return None


def defines_main(tree) -> bool:
    return any(isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
               and n.name == "main" for n in tree.body)


def main_called_by_a_test(tree) -> bool:
    """A top-level pytest function of the file calls `main()`."""
    for n in tree.body:
        if (isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
                and n.name.startswith("test_")):
            for c in ast.walk(n):
                if (isinstance(c, ast.Call) and isinstance(c.func, ast.Name)
                        and c.func.id == "main"):
                    return True
    return False


def runs_here(path: pathlib.Path) -> bool:
    """Defines main(), and no pytest function of its own calls it."""
    tree = _tree(path)
    return (tree is not None and defines_main(tree)
            and not main_called_by_a_test(tree))


def _not_run_here() -> dict:
    return {**EXCLUDED, **SLOW, **REPLAYED_BY_PYTEST}


def discover() -> list:
    return sorted(p for p in HERE.glob("test_*.py")
                  if p.name not in _not_run_here() and runs_here(p))


CONTROLS = discover()


def test_something_was_discovered():
    """An empty list would make every case below vacuous."""
    assert CONTROLS, (
        f"no standalone control was discovered under {HERE}. NOT A PASS: "
        f"nothing was run.")


# The declaration a control makes when it cannot run, and the phrases it
# may be made in. The control states in its own output that it did not run,
# so that a reader of the log can tell a skip from a pass. This file holds
# the rule and not a copy of any control's text, and the rule accepts each
# phrase the project uses: `test_report_matches_model.py`, for example, ends
# an exit-3 run with "NOT A PASS: every control could not run".
DECLARATIONS = ("NOT RUN", "NOT A PASS", "COULD NOT RUN", "DID NOT RUN")


def _declared(tail: str) -> bool:
    up = tail.upper()
    return any(d in up for d in DECLARATIONS)


@pytest.mark.parametrize("path", CONTROLS, ids=lambda p: p.name)
def test_standalone_control(path):
    p = subprocess.run([sys.executable, "-I", str(path)],
                       cwd=str(ROOT), capture_output=True, text=True,
                       timeout=1800)
    tail = (p.stdout or "")[-2000:] + (p.stderr or "")[-2000:]
    # Both could-not-run statuses require the declaration. A control that
    # exits 2 or 3 without it cannot be told from a pass in the log.
    if p.returncode in (2, 3):
        assert _declared(tail), (
            f"{path.name} exited {p.returncode} without saying it did not "
            f"run, so a control that could not run is indistinguishable "
            f"from one that passed. Say so in one of {DECLARATIONS}:"
            f"\n{tail}")
        why = ("could not run" if p.returncode == 2
               else "needs a cohort that is absent")
        pytest.skip(f"{path.name} {why} (exit {p.returncode}):"
                    f"\n{tail[-600:]}")
    assert p.returncode == 0, f"{path.name} exited {p.returncode}:\n{tail}"


def test_every_main_is_reached():
    """Every file that defines `main()` has it run by an ordinary test run.

    A file's `main()` is reached when this file runs it, when one of the
    file's own pytest functions calls it, or when the file is declared
    above with its reason. A `main()` reached by none of these runs only
    when someone runs the file as a script.
    """
    unreached = []
    for p in sorted(HERE.glob("test_*.py")):
        tree = _tree(p)
        if tree is None or not defines_main(tree):
            continue
        if p in CONTROLS or p.name in _not_run_here() \
                or main_called_by_a_test(tree):
            continue
        unreached.append(p.name)
    assert not unreached, (
        f"these files define main() and no ordinary test run calls it, so "
        f"a check that only main() makes is never run by pytest: "
        f"{unreached}")
    stale = sorted(n for n in _not_run_here() if not (HERE / n).is_file())
    assert not stale, f"declared files that do not exist: {stale}"


def test_the_declaration_rule_can_fail():
    """The declaration rule rejects a silent skip.

    The predicate is exercised on text that makes no declaration and on
    text that makes one, so an edit that made `_declared` always true
    would fail here.
    """
    assert not _declared("finished in 0.4 s\n3 of 3 controls passed\n")
    assert _declared("  NOT A PASS: every control could not run.")
    assert _declared("NOT RUN: tests/refine_fixture.json is absent")


def test_coverage_is_printed(capsys):
    """What this file does not run is printed: the excluded and the slow
    controls, each with its reason."""
    with capsys.disabled():
        print(f"\n  standalone controls discovered: {len(CONTROLS)}")
        for name, why in sorted(_not_run_here().items()):
            if name == "test_standalone_controls.py":
                continue
            print(f"  not run here: {name} ({why})")
    assert True
