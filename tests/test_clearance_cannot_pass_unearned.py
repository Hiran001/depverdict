#!/usr/bin/env python3
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""The clearance test must be able to report a failure to clear.

The series' target set and the evaluator's outlier set are keyed by the
same five fields: chain, number, insertion code, alternate conformation and
component. Keys of different widths would make the two sets disjoint by
shape. `targeted - oa` would then return `targeted` whatever the model said
and `targeted & oa` would be empty, so `n_cleared` would equal `n_targeted`
by arithmetic and no entry could report a still-flagged target.

The comparison is exercised on constructed evaluator output rather than on
a structure, so the control needs no CCP4, no map and no model:

  1. a target that is still an outlier afterwards reports zero cleared and
     is named as still flagged. This is the negative control.
  2. a target that is absent from the evaluator's output afterwards is
     counted as not scored and is not credited as cleared.
  3. a target that is not an outlier before the edit is counted and not
     judged, because the target set and the evaluator then disagree.
  4. a target that cleared reports one cleared and nothing still flagged,
     which distinguishes a working comparison from one that refuses
     everything.
  5. the two key shapes are equal in width, asserted from the code's own
     key builder rather than from a literal here, and a four-field target
     judges nothing against five-field rows.

ON NOTHING TO COMPARE: an empty target set yields zero of zero, which is
reported as such and is not a pass for the route. The case is asserted, so
the arithmetic is defined on an empty set.

Run: ./.venv/bin/python -I tests/test_clearance_cannot_pass_unearned.py
Exit 0 every case holds, 1 any case fails.
"""
from __future__ import annotations

import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

failures: list[str] = []
checked = 0


def check(name: str, cond: bool, detail: str = "") -> None:
    global checked
    checked += 1
    print(f"  {'ok  ' if cond else 'FAIL'}  {name}"
          + (f"   [{detail}]" if detail and not cond else ""))
    if not cond:
        failures.append(f"{name}: {detail}")


def _generator():
    """The series generator, loaded by path.

    The comparison under test is the generator's own function and not a
    copy of it. A copy would exercise itself, and a search of the
    generator's source for a substring binds a name and not a computation,
    so neither would follow a change to the generator's arithmetic.
    `bench/` is not a package, so the module is loaded from its path.
    """
    import importlib.util
    path = ROOT / "bench" / "run_rotamer_case_series.py"
    spec = importlib.util.spec_from_file_location(
        "_series_under_test", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"could not load {path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    for name in ("clearance", "key5"):
        if not hasattr(mod, name):
            raise ImportError(
                f"{path.name} has no `{name}`. The comparison must be a "
                f"function this control can call, or this control is "
                f"testing nothing.")
    return mod


GEN = _generator()
key5 = GEN.key5
_clearance = GEN.clearance


def _j(k) -> str:
    """A key as the generator writes it into the record."""
    return "/".join(str(x) for x in k)


def clearance(targeted, before_outliers, after_rows):
    """The generator's comparison, called unchanged.

    The generator returns the key lists as joined strings, which is what
    goes into the record. The cases below are written against tuples and
    join them the same way through `_j`, so nothing about the arithmetic
    is re-implemented.
    """
    r = _clearance(targeted, before_outliers, after_rows)
    return r


def main() -> int:
    from depverdict.geometry import rotamer

    k = key5("A", 52, "", "", "SER")
    print(f"\n  the evaluator's own key for A/52/SER: "
          f"{rotamer.residue_key('A', '52', 'SER')}")
    check("the evaluator's key and this control's key are the same width",
          len(rotamer.residue_key("A", "52", "SER")) == len(k),
          f"{len(rotamer.residue_key('A', '52', 'SER'))} vs {len(k)}")

    # 1. The negative control: the target is still an outlier.
    r = clearance([k], {k}, {k: {"outlier": True}})
    check("a target still flagged afterwards reports zero cleared",
          r["n_cleared"] == 0, str(r))
    check("and it is named as still flagged",
          r["still_flagged"] == [_j(k)], str(r))

    # 2. the target vanished from the evaluator's output.
    r = clearance([k], {k}, {})
    check("a target absent from the after output is not credited as cleared",
          r["n_cleared"] == 0 and r["n_judged"] == 0, str(r))
    check("and it is counted as not scored afterwards",
          r["not_scored_after"] == [_j(k)], str(r))

    # 3. the target was not an outlier before the edit.
    r = clearance([k], set(), {k: {"outlier": False}})
    check("a target that was not an outlier before is not judged",
          r["n_judged"] == 0 and r["n_cleared"] == 0, str(r))
    check("and it is counted as not an outlier before",
          r["not_outliers_before"] == [_j(k)], str(r))

    # 4. the working case, so the control is not merely refusing everything.
    r = clearance([k], {k}, {k: {"outlier": False}})
    check("a target that cleared reports one cleared and none still flagged",
          r["n_cleared"] == 1 and not r["still_flagged"], str(r))

    # 5. a four-field target against five-field rows judges nothing.
    four = ("A", 52, "", "SER")
    r = clearance([four], {four}, {k: {"outlier": True}})
    check("a four-field target judges NOTHING against five-field rows",
          r["n_judged"] == 0 and r["n_cleared"] == 0, str(r))

    # ON NOTHING TO COMPARE.
    r = clearance([], set(), {})
    check("an empty target set is zero of zero and not a pass",
          r["n_targeted"] == 0 and r["n_cleared"] == 0, str(r))

    # The generator builds its target set with the five-field key. This is
    # read from its source, because calling `clearance` does not show how
    # the generator builds the keys it passes in.
    src = (ROOT / "bench" / "run_rotamer_case_series.py").read_text()
    check("the series builds its target set with the five-field key",
          "_key5(" in src and 'r.get("altloc", "")' in src,
          "the altloc field is absent from the generator's key builder")
    check("and it judges only the targets the evaluator scored",
          "judged = targeted & ob & after_keys" in src,
          "the judged set is not computed in the generator")
    # The generator's own postcondition, exercised rather than read.
    check("the generator asserts the judged set is inside the target set",
          clearance([k], {k}, {k: {"outlier": False}})
          ["denominator_is_the_target_set"] is True,
          "the generator does not report the denominator condition")
    # The comparison every case above exercised is the generator's
    # function, not a copy held in this file.
    check("the shipped comparison is what every case above exercised",
          _clearance is GEN.clearance and clearance.__module__
          == __name__,
          "the control is exercising a copy rather than the generator")

    print(f"\n  {checked - len(failures)} of {checked} check(s) passed")
    if failures:
        print("  FAILURES:")
        for f in failures:
            print(f"    {f}")
        return 1
    print("  WHAT THIS DOES NOT ESTABLISH: that any particular correction "
          "cleared its flag on a real structure. It establishes that the "
          "comparison which reports clearance is capable of reporting a "
          "failure to clear.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
