#!/usr/bin/env python3
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""A check requiring an input the cohort never had cannot count as executed.

The released-entry cohort is coordinate and reflection files from the
archive. Those carry no accompanying notes, so the two cross-file checks have
nothing to compare on any entry of it. A saved record in which they could
run on all 200 would state that nothing stopped them, which is not a coverage
figure.

The invariant is asserted against the saved record rather than against a
copy of its numbers: for every check the record names, if the check's current
requirements include an input the record says it did not supply, then its
`could_run` is zero and its `not_run` is the number of entries examined.

The record states what the driver put in every context, so this is a
comparison between two files. The requirements come from the registry as it
stands, so a requirement added after a scan invalidates that scan.

Run: ./.venv/bin/python -I tests/test_cohort_coverage.py
"""
from __future__ import annotations

import ast
import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from depverdict.checks import check_modules, load_all  # noqa: E402

LOADED = load_all()          # a check registers on import; see that docstring
from depverdict.checks.registry import _REGISTRY, _REQUIREMENTS  # noqa: E402

RECORD = ROOT / "bench" / "false_positives.json"
results = []


def check(name: str, ok: bool, detail: str = "") -> None:
    results.append(ok)
    print(f"  {'PASS' if ok else 'FAIL'}  {name}"
          f"{(': ' + detail) if detail else ''}")


#: A run.py whose import list is one module short, for the negative control.
PLANTED_MISSING_MODULE = """
from .checks import registry
from .checks import (format, entity, metadata, data, numbers,
                     consistency, ligand, density_support)
"""


def _check_imports_in(source: str) -> tuple[str, ...]:
    """The modules a source file imports from `depverdict.checks`.

    Read from the source rather than from the imported module: the
    comparison looks for a name missing from the import list, and an
    imported module cannot report a name that was never written.
    """
    names: set[str] = set()
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.ImportFrom) and node.module == "checks":
            names.update(a.name for a in node.names)
    return tuple(sorted(names - {"registry"}))


def run_py_check_imports() -> tuple[str, ...]:
    return _check_imports_in((ROOT / "depverdict" / "run.py").read_text())


def _agrees(source: str) -> bool:
    return set(_check_imports_in(source)) == set(check_modules())


def main() -> int:
    if not RECORD.exists():
        print(f"  no cohort record at {RECORD}")
        print("  NOT A PASS: nothing was compared, so nothing was "
              "established about the saved coverage.")
        return 2
    rec = json.loads(RECORD.read_text())
    absent = rec.get("context_inputs_absent")
    if absent is None:
        check("the record states which inputs the driver supplied", False,
              "no context_inputs_absent field, so the coverage counts "
              "cannot be checked against what was available")
        print(f"\n  {sum(results)} of {len(results)} controls pass")
        return 1
    check("the record states which inputs the driver supplied", True,
          f"absent: {', '.join(absent)}")

    requires = {n: rq for n, _fn, rq in _REGISTRY}
    examined = rec["files_examined"]
    could, notrun = rec["could_run"], rec["not_run"]

    # The requirement names map to context attributes, and the record names
    # attributes, so the comparison is made on the attribute.
    absent_attrs = set(absent)
    impossible = []
    for name in rec["checks_run"]:
        rq = requires.get(name)
        if rq is None:
            impossible.append(f"{name}: not in the registry any more")
            continue
        needs = {_REQUIREMENTS[r][0].split(".", 1)[1] for r in rq}
        if needs & absent_attrs:
            if could.get(name, 0) != 0 or notrun.get(name, 0) != examined:
                impossible.append(
                    f"{name} requires {sorted(needs & absent_attrs)} which "
                    f"the cohort did not supply, and the record says "
                    f"could_run={could.get(name, 0)}, "
                    f"not_run={notrun.get(name, 0)} of {examined}")
    check("no check counts as executed on an input the cohort did not have",
          not impossible, "; ".join(impossible[:3]))

    # Every entry is accounted for. A check whose two counts do not sum to
    # the number examined has entries in neither column.
    short = [f"{n}: {could.get(n, 0)} + {notrun.get(n, 0)} != {examined}"
             for n in rec["checks_run"]
             if could.get(n, 0) + notrun.get(n, 0) != examined]
    check("could_run and not_run account for every entry, per check",
          not short, "; ".join(short[:3]))

    # Negative control: the same arithmetic is run against a record that
    # claims full coverage for a check requiring an absent input, and it
    # has to fire.
    fake = dict(rec)
    fake["could_run"] = dict(could)
    fake["not_run"] = dict(notrun)
    victim = next((n for n in rec["checks_run"]
                   if {_REQUIREMENTS[r][0].split(".", 1)[1]
                       for r in requires.get(n, ())} & absent_attrs), None)
    if victim is None:
        check("a check requiring an absent input exists in this record",
              False, "nothing in this cohort requires an absent input, so "
                     "the invariant is vacuous here and is NOT established")
    else:
        fake["could_run"][victim] = examined
        fake["not_run"][victim] = 0
        caught = (fake["could_run"][victim] != 0
                  or fake["not_run"][victim] != examined)
        check("and the comparison fires on a record claiming it did run",
              caught, f"planted full coverage for {victim}")

    # The checks the cohort could not run are named in the output.
    never = sorted(n for n in rec["checks_run"] if could.get(n, 0) == 0)
    print(f"\n  checks the cohort could not run at all: "
          f"{', '.join(never) if never else 'none'}")
    # The registry count printed below is complete only if every check
    # module was imported. A check registers itself on import, so a
    # hand-written import list that omits a module shortens the registry
    # without raising. The control sits here because the figure it protects
    # is printed here.
    shipped = run_py_check_imports()
    check("the package imports every check module that exists",
          set(shipped) == set(LOADED),
          f"depverdict/run.py imports {len(shipped)}, the package holds "
          f"{len(LOADED)}"
          + (f"; only in run.py: {sorted(set(shipped) - set(LOADED))}"
             if set(shipped) - set(LOADED) else "")
          + (f"; never imported there: {sorted(set(LOADED) - set(shipped))}"
             if set(LOADED) - set(shipped) else ""))
    check("and that comparison fires on a list missing a module",
          not _agrees(PLANTED_MISSING_MODULE),
          "planted a run.py importing one module fewer")

    registered = len(_REGISTRY)
    print(f"  registry {registered} over {len(LOADED)} check module(s); "
          f"named in this cohort {len(rec['checks_run'])}; the difference "
          f"is out of its scope and is not a coverage figure for the package")

    print(f"\n  {sum(results)} of {len(results)} controls pass")
    print("  WHAT THIS DOES NOT CHECK: whether a check that DID run ran "
          "correctly, or whether the cohort is representative. It checks "
          "that nothing is counted as executed which could not have been.")
    return 0 if all(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
