# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""How a suite starts the package in a child interpreter, and the premise
that the child imports the tree the suite sits in.

A child started with `-I` ignores the working directory and PYTHONPATH.
With the package installed editable it then resolves `depverdict` to the
installed tree. Inside the coverage scan's sandbox that is not the copy
under test, so an assertion the child carries cannot detect a change made
to the sandbox, and the suite passes for a reason unrelated to the check.

A child started with `CHILD_FLAGS` and the tree as its working directory
imports the tree: `-m` places the working directory first on `sys.path`,
and `-s` keeps the user site directory out.

`imports_tree(root)` asks such a child where `depverdict` comes from. A
suite calls it before it reports anything a child decided, and reports
the suite as not run when the answer lies outside the tree, because a
status from another copy of the package cannot be told apart from a
status from this one.
"""
from __future__ import annotations

import pathlib
import subprocess
import sys

#: The flags a suite gives a child that runs the package.
CHILD_FLAGS = ("-s",)

#: (root -> (imports the tree, where it imports from)), filled on first use.
_ANSWERS: dict = {}


def imports_tree(root) -> tuple:
    """(True, path) when a child started in `root` imports `root/depverdict`.

    (False, path or reason) otherwise. The probe runs once per root and
    the answer is reused, because every child a suite starts uses the
    same flags and the same working directory.
    """
    root = pathlib.Path(root).resolve()
    key = str(root)
    if key in _ANSWERS:
        return _ANSWERS[key]
    try:
        probe = subprocess.run(
            [sys.executable, *CHILD_FLAGS, "-c",
             "import depverdict; print(depverdict.__file__)"],
            capture_output=True, text=True, cwd=str(root), timeout=120)
    except subprocess.TimeoutExpired:
        _ANSWERS[key] = (False, "the import probe did not finish")
        return _ANSWERS[key]
    lines = (probe.stdout or "").strip().splitlines()
    where = lines[-1] if lines else (
        f"no path; the probe exited {probe.returncode}: "
        f"{(probe.stderr or '').strip()[-160:]}")
    try:
        ok = pathlib.Path(where).resolve().is_relative_to(root)
    except (OSError, ValueError):
        ok = False
    _ANSWERS[key] = (bool(ok), where)
    return _ANSWERS[key]


def premise_failure(root) -> str:
    """The reason a child's result would describe another copy, or ''."""
    ok, where = imports_tree(root)
    if ok:
        return ""
    return (f"a child run with {list(CHILD_FLAGS)} from {str(root)!r} "
            f"imports depverdict from {where!r}, outside that tree, so "
            f"what it reports would describe a different copy of the "
            f"package")
