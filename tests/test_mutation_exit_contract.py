#!/usr/bin/env python3
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""A suite that could not run does not kill a mutation.

The coverage scan replaces each check with a stub and asks which control
suites then fail. Failure is read from the exit status, and this project's
convention puts two could-not-run states in the non-zero range. Exit 2
means a control could not run. Exit 3 means the cohort it needs is absent.
Neither is evidence that anything depends on the check.

The rule mirrors the one this package applies to its own checks. A check
that could not run is not a pass, and a suite that could not run is not a
kill.

Whether a given suite can run depends on whether its fixture exists in the
sandbox, so a rule that counted a could-not-run exit as a kill would make
the recorded coverage depend on the environment rather than on the suite.
The record therefore names every suite that could not run at baseline, so
that the denominator a reader takes from `suites` can be corrected to the
one the result rests on.

Run: ./.venv/bin/python -I tests/test_mutation_exit_contract.py
"""
from __future__ import annotations

import importlib.util
import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
GEN = ROOT / "bench" / "measure_mutation_coverage.py"
RECORD = ROOT / "bench" / "mutation_coverage.json"
results = []


def check(name: str, ok: bool, detail: str = "") -> None:
    results.append(ok)
    print(f"  {'PASS' if ok else 'FAIL'}  {name}"
          f"{(': ' + detail) if detail else ''}")


def generator():
    sys.path.insert(0, str(ROOT))
    sys.path.insert(0, str(ROOT / "bench"))
    spec = importlib.util.spec_from_file_location("mutgen", GEN)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def main() -> int:
    if not GEN.exists():
        print(f"{GEN} is absent. NOT A PASS: this control did not run.")
        return 2
    m = generator()

    want = {0: "passed", 1: "killed", 2: "could_not_run",
            3: "could_not_run", 4: "killed"}
    wrong = {c: m.classify_exit(c) for c, w in want.items()
             if m.classify_exit(c) != w}
    check("every exit status is classified as this project defines it",
          not wrong, f"{wrong}")

    # The two halves are checked separately, so that each direction of
    # the rule is visible in the output.
    check("a could-not-run exit does not kill",
          all(m.classify_exit(c) != "killed" for c in m.CANNOT_RUN),
          f"{ {c: m.classify_exit(c) for c in m.CANNOT_RUN} }")
    check("and an ordinary failure still does",
          m.classify_exit(1) == "killed")
    check("and a pass is neither", m.classify_exit(0) == "passed")

    # The record carries the denominator it rests on. A suite that could
    # not run at baseline constrains nothing, and a reader counting
    # `suites` would include it.
    if not RECORD.exists():
        check("the record names the suites that could not run", False,
              f"{RECORD} is absent")
    else:
        rec = json.loads(RECORD.read_text())
        has = "suites_that_could_not_run_at_baseline" in rec
        check("the record names the suites that could not run at baseline",
              has,
              f"{rec.get('suites_that_could_not_run_at_baseline')}"
              if has else "the field is absent, so the record predates "
                          "this rule and its counts are not comparable")
        if has:
            cnr = rec["suites_that_could_not_run_at_baseline"]
            check("and no check is recorded as killed by one of them",
                  not [r for r in rec.get("results", [])
                       for s in r.get("killed_by", [])
                       if any(s in x for x in cnr)],
                  f"{cnr}")

    print(f"\n  {sum(results)} of {len(results)} controls pass")
    print("  WHAT THIS DOES NOT CHECK: that a suite exiting 1 failed "
          "BECAUSE of the mutation. A suite that fails for its own reasons "
          "fails for every mutation, which is what the baseline is for.")
    return 0 if all(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
