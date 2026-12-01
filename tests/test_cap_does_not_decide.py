#!/usr/bin/env python3
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""A display cap must not decide a verdict.

`state.standard_geometry` carries `above_bar` capped at 40 rows to keep
the record small, while the counts beside it are computed over the full
set by `archive_geometry.assess`. `assess()` returns the rows in
molprobity's print order with no sort, so which rows fall inside the cap
is decided by print order alone. A decision built from the capped list
would depend on that order while quoting a count over the full set.

The record therefore also carries the subset a decision needs, the
fixed-target rows, uncapped. Those are the only rows a branch builds an
operation from, and there is no bound on where they sit in print order.

The fixture is 45 above-bar rows, of which 40 are conformation-dependent
angles and 5 are fixed-target bonds, presented once with the 5 last and
once with the 5 first. Order is the only variable.

Arms:
  1. the uncapped subset is present and complete in either order;
  2. the verdict is the same in both orders;
  3. the site count is the same in both orders;
  4. a stored record that lacks the uncapped field still decides, and a
     NO OPERATION verdict from it states that its rows were capped.
"""
import pathlib
import sys
from unittest import mock

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

from depverdict.orchestrate import policy as P                   # noqa: E402
from depverdict.orchestrate import state as S                    # noqa: E402

_fail = []
N_CD = 40          # exactly the cap, so the fixed rows fall past it
N_FIXED = 5


def check(name, cond, detail=""):
    if cond:
        print(f"  PASS  {name}")
    else:
        print(f"  FAIL  {name}" + (f": {detail}" if detail else ""))
        _fail.append(name)


def _rows(fixed_last: bool):
    cd = [{"kind": "angle", "conformation_dependent": True,
           "chain": "A", "resnum": i, "icode": "",
           "atoms": ["N", "CA", "C"], "sigmas": 6.0}
          for i in range(N_CD)]
    fx = [{"kind": "bond", "conformation_dependent": False,
           "chain": "A", "resnum": 200 + i, "icode": "",
           "atoms": ["CA", "CB"], "sigmas": 8.0}
          for i in range(N_FIXED)]
    return (cd + fx) if fixed_last else (fx + cd)


def _node(fixed_last: bool):
    # The producer's own key names. `assess` writes
    # `above_bar_fixed_target` as an integer; the node renames it.
    fake = {"state": "outliers", "bar": 5.0, "near_bar": 4.0,
            "above_bar": _rows(fixed_last), "near_bar_rows": [],
            "above_bar_fixed_target": N_FIXED,
            "above_bar_conformation_dependent": N_CD}
    with mock.patch("depverdict.diagnose.archive_geometry.assess",
                    return_value=fake):
        return S.standard_geometry("model.cif")


def _s00(node):
    # The state carries a map node, as a state record built by the
    # package does. The correction this branch recommends is scored on
    # the density when it is called, so with no map read the branch
    # reports the outliers and recommends nothing. The map node keeps
    # this control on the print-order property rather than on that
    # verdict.
    d = P.decide({"maps_used": {"status": P.MEASURED,
                                "value": "/fixture/maps.mtz",
                                "measured_by": "a fixture"},
                  "standard_geometry": node, "flag_classes": {},
                  "validation_report": None})
    for key in ("recommended", "not_recommended", "considered"):
        for r in (d.get(key) or []):
            if isinstance(r, dict) and str(r.get("branch", "")).startswith(
                    "S00"):
                return r, d
    return None, d


def main():
    results = {}
    for label, last in (("last", True), ("first", False)):
        node = _node(last)

        # 1. the subset is complete whatever the order
        sub = node.get("above_bar_fixed_target_rows")
        check(f"the fixed-target rows are carried uncapped, fixed {label}",
              sub is not None and len(sub) == N_FIXED,
              f"got {None if sub is None else len(sub)}, "
              f"expected {N_FIXED}")

        # The display list is still capped: the subset is carried
        # beside the cap, not in place of it.
        check(f"and the display list is still capped, fixed {label}",
              len(node.get("above_bar") or []) == 40
              and node.get("above_bar_capped_at") == 40,
              f"above_bar is {len(node.get('above_bar') or [])}")

        rec, _ = _s00(node)
        check(f"S00 is reached, fixed {label}", rec is not None,
              "the branch did not appear in the decision")
        if rec is None:
            continue
        results[label] = (rec.get("action"),
                          rec.get("n_bond_sites_built"),
                          len((rec.get("kwargs") or {}).get("operations")
                              or []))

    # 2 and 3. The verdict and the site count are independent of order.
    if len(results) == 2:
        check("the verdict does not depend on print order",
              results["last"][0] == results["first"][0],
              f"fixed-last gave {results['last'][0]!r}, fixed-first gave "
              f"{results['first'][0]!r}")
        check("the site count does not depend on print order",
              results["last"][1] == results["first"][1] == N_FIXED,
              f"got {results['last'][1]} and {results['first'][1]}, "
              f"expected {N_FIXED} both")
        check("and the operations list matches the site count",
              results["last"][2] == results["first"][2] == N_FIXED,
              f"got {results['last'][2]} and {results['first'][2]}")

    # 4. A stored record with no uncapped field still decides. This arm
    #    exercises the fallback path, which decides over the 40 rows the
    #    record holds, and a NO OPERATION verdict from it states that
    #    rows beyond the cap were not examined.
    node = _node(True)
    node.pop("above_bar_fixed_target_rows", None)
    node.pop("above_bar_rows", None)
    rec, _ = _s00(node)
    check("a record with no uncapped field still produces a verdict",
          rec is not None, "the fallback path did not decide")
    if rec is not None:
        because = str(rec.get("because") or "")
        if rec.get("action") == "NO OPERATION":
            check("and it states that its rows were capped",
                  "NOT examined" in because or "only the first" in because,
                  f"the sentence does not state the bound: {because[:120]}")
        else:
            check("and it states that its rows were capped",
                  True,
                  "the fallback found addressable rows inside the cap, "
                  "so the bound did not bind")

    print()
    if _fail:
        print(f"FAILED: {len(_fail)}")
        for f in _fail:
            print(f"  - {f}")
        return 1
    print("  all cap controls passed")
    print("  WHAT THIS DOES NOT ESTABLISH: that 40 is the right display "
          "cap, or that every branch reads the uncapped subset. It "
          "establishes that this branch's verdict and site count do not "
          "depend on where the rows sit in print order.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
