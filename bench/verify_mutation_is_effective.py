#!/usr/bin/env python3
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""Does the mutation actually disable the check it names?

`measure_mutation_coverage.py` raises `LookupError` when its edit matches
nothing, so a mutation that does not apply is recorded as NOT MUTATED
rather than as SURVIVED. That establishes that the text changed. It does
not establish that the check was disabled, and the difference decides what
a survivor means:

  - if the mutation disables the check and no suite fails, nothing in the
    suite depends on that check. That is what a SURVIVED count reports.
  - if the mutation does not disable it, no suite is expected to fail, so
    the outcome carries no information and "N checks are unconstrained"
    is unsupported.

The property checked belongs to the source rather than to a run: after
mutation, the first statement of the named check's function is
`return []`. A function whose first statement returns cannot reach anything
below it, so the test is decisive without constructing a context. It also
detects the two ways an insertion can change the text without disabling
the check: landing in the wrong function, and landing at an indentation
that makes it a different block or a syntax error.

Usage: verify_mutation_is_effective.py [--all | check.name ...]
       with no argument, the checks the record lists as SURVIVED.
Exit:  0 every mutation examined is effective, 1 one or more is not,
       2 nothing was examined: no check was discovered, or no check was
       named and the record is absent or lists no survivor. `--help`
       also exits 2.
"""
from __future__ import annotations

import ast
import json
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
from bench.measure_mutation_coverage import discover, mutate  # noqa: E402

RECORD = HERE / "mutation_coverage.json"


def first_statement_returns_empty(src: str, check: str) -> tuple[bool, str]:
    """Is the first statement of `check`'s function `return []`?"""
    try:
        tree = ast.parse(src)
    except SyntaxError as e:
        return False, f"the mutated source does not parse: {e}"
    for node in ast.walk(tree):
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        named = False
        for dec in node.decorator_list:
            if (isinstance(dec, ast.Call)
                    and dec.args
                    and isinstance(dec.args[0], ast.Constant)
                    and dec.args[0].value == check):
                named = True
        if not named:
            continue
        if not node.body:
            return False, f"{node.name} has an empty body"
        head = node.body[0]
        if (isinstance(head, ast.Return)
                and isinstance(head.value, ast.List)
                and not head.value.elts):
            return True, f"{node.name} begins with `return []`"
        return False, (f"{node.name}'s first statement is "
                       f"{type(head).__name__}, not a `return []`")
    return False, f"no function decorated for {check} in the mutated source"


def main(argv: list[str]) -> int:
    if "--help" in argv or "-h" in argv:
        print(__doc__)
        return 2
    fams = dict(discover())
    if not fams:
        print("  COULD NOT RUN: no registered checks were discovered")
        return 2
    names = [a for a in argv if not a.startswith("-")]
    if "--all" in argv:
        names = sorted(fams)
    if not names:
        if not RECORD.is_file():
            print(f"  COULD NOT RUN: {RECORD.name} is absent, so there is no "
                  f"survivor list to examine. Pass check names or --all.")
            return 2
        names = list(json.loads(RECORD.read_text()).get("survived") or [])
        if not names:
            print("  the record lists no survivor, so nothing was examined.")
            print("  NOT A PASS: this says the record is empty of survivors,")
            print("  not that mutation is effective. Pass --all to check all.")
            return 2
        print(f"  examining the {len(names)} check(s) the record lists as "
              f"SURVIVED")
    bad = 0
    for check in names:
        fam = fams.get(check)
        if fam is None:
            print(f"  NOT IN THE REGISTRY  {check}")
            bad += 1
            continue
        src = (ROOT / "depverdict" / "checks" / f"{fam}.py").read_text()
        try:
            mutated = mutate(src, check)
        except LookupError as e:
            print(f"  NOT MUTATED          {check}: {e}")
            bad += 1
            continue
        if mutated == src:
            print(f"  NO-OP                {check}: the text did not change")
            bad += 1
            continue
        ok, why = first_statement_returns_empty(mutated, check)
        print(f"  {'effective' if ok else 'INEFFECTIVE':20s} {check}: {why}")
        if not ok:
            bad += 1
    print()
    if bad:
        print(f"  {bad} of {len(names)} mutation(s) are NOT demonstrably "
              f"effective. Any SURVIVED verdict among them is unsupported: "
              f"no suite failing is expected when the check still runs.")
        return 1
    print(f"  all {len(names)} mutation(s) are effective: each names a real "
          f"check and makes its first statement `return []`, so the check "
          f"cannot return a finding. A SURVIVED verdict for these therefore "
          f"means no control depends on the check.")
    print("  WHAT THIS DOES NOT CHECK: that the suite which ran was the "
          "right suite, or that a KILLED verdict was earned by the mutation "
          "rather than by an unrelated failure. The record's closing "
          "baseline answers the second.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
