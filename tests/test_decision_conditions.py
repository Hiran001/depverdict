# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""The three conditions that decide a torsion correction, exercised here.

`rotamer.decide_copy` decides whether a flagged copy is corrected toward
the accepted consensus. Through `propose()` that decision needs a
coordinate file, a map and the evaluator. Here every branch is exercised
directly from two numbers, so the conditions are covered wherever this
suite runs.

Scope. The control establishes that each condition decides the case it is
written for, and that the order between them is the order the decision
claims. Not assessed: whether the thresholds are the right thresholds, and
whether a correction clears its flag, which only a later validation report
shows.

Run: ./.venv/bin/python -I tests/test_decision_conditions.py
Exit 0 every case holds, 1 a case fails, 2 the module is unavailable.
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


def copy_(sigma, score=0.1):
    return {"chain": "A", "sigma": sigma, "score_pct": score, "altloc": ""}


def cons_(best_sigma, n=5, scored=6):
    return {"best_sigma": best_sigma, "n": n, "scored": scored,
            "target_chis": [62.0, 180.0], "target_from_chain": "B"}


def main() -> int:
    try:
        from depverdict.geometry import rotamer as R
    except ImportError as exc:
        print(f"could not import the decision: {exc}. NOT A PASS.")
        return 2
    weak = 1.2

    # 1. A correction is proposed. The flagged copy is weak and the
    # consensus is better supported, which is the basis for moving it.
    d = R.decide_copy(copy_(0.4), cons_(3.0), weak)
    check("a weak flagged copy with a better-supported consensus is "
          "proposed for correction",
          d["case"] == "proposed", str(d))
    check("and the target is the consensus member's torsions, not an "
          "average",
          d["target_chis"] == [62.0, 180.0], str(d["target_chis"]))
    check("and the reason names both sigma values a reader would check",
          "0.4" in d["why"] and "3.0" in d["why"], d["why"][:120])

    # 2. The flagged copy is at least as well supported. Moving it would
    # not follow the density, whatever the evaluator says about it.
    for cs, fs in ((1.0, 1.0), (1.0, 2.0), (0.2, 5.0)):
        d = R.decide_copy(copy_(fs), cons_(cs), weak)
        check(f"a flagged copy at {fs} sigma against a consensus at {cs} "
              f"is left alone",
              d["case"] == "flagged_copy_at_least_as_well_supported",
              str(d["case"]))
        check(f"and nothing is proposed for it",
              d["target_chis"] is None, str(d["target_chis"]))

    # 3. The flagged copy is supported. It is weaker than the consensus and
    # still at or above the sigma this package treats as placed by the map,
    # so it is model rather than noise and is not moved for a percentile.
    d = R.decide_copy(copy_(weak), cons_(5.0), weak)
    check("a flagged copy exactly at the weak threshold is treated as "
          "placed by the map and is not moved",
          d["case"] == "flagged_copy_is_supported", str(d))
    d = R.decide_copy(copy_(weak + 0.1), cons_(5.0), weak)
    check("and one above it likewise",
          d["case"] == "flagged_copy_is_supported", str(d))
    d = R.decide_copy(copy_(weak - 0.01), cons_(5.0), weak)
    check("while one just below it IS proposed, so the threshold is the "
          "threshold and not a wider band",
          d["case"] == "proposed", str(d))

    # 4. A missing measurement is not a decision.
    for c, cs, what in ((None, 3.0, "the flagged copy"),
                        (0.4, None, "the consensus"),
                        (None, None, "both")):
        d = R.decide_copy(copy_(c), cons_(cs), weak)
        check(f"a missing density value for {what} compares nothing",
              d["case"] == "density_not_read", str(d["case"]))
        check(f"and proposes nothing for {what}",
              d["target_chis"] is None, str(d["target_chis"]))

    # 5. The order between the conditions is part of the decision. A copy
    # that is both at least as well supported and above the weak threshold
    # takes the first of those cases, because that is the stronger
    # statement about the density.
    d = R.decide_copy(copy_(5.0), cons_(2.0), weak)
    check("a copy that satisfies two of the abstentions takes the "
          "density-comparison one, which is the stronger statement",
          d["case"] == "flagged_copy_at_least_as_well_supported", str(d))

    # 6. Every case the decision can return is one the accounting names.
    src = (ROOT / "depverdict" / "geometry" / "rotamer.py").read_text()
    cases = {"proposed", "density_not_read",
             "flagged_copy_at_least_as_well_supported",
             "flagged_copy_is_supported"}
    check("every case this control exercises appears in the module that "
          "accounts for them",
          all(f'"{c}"' in src for c in cases),
          str(sorted(c for c in cases if f'"{c}"' not in src)))
    check("and the decision returns only those four",
          {R.decide_copy(copy_(a), cons_(b), weak)["case"]
           for a, b in ((0.4, 3.0), (2.0, 1.0), (1.3, 5.0), (None, 3.0))}
          <= cases,
          str({R.decide_copy(copy_(a), cons_(b), weak)["case"]
               for a, b in ((0.4, 3.0), (2.0, 1.0), (1.3, 5.0),
                            (None, 3.0))}))

    print(f"\n  {checked - len(failures)} of {checked} check(s) passed")
    if failures:
        print("  FAILURES:")
        for f in failures:
            print(f"    {f}")
        return 1
    print("  WHAT THIS DOES NOT ESTABLISH: that the thresholds are right, "
          "or that a proposed correction clears its flag, which only a "
          "later validation report says. It establishes that each "
          "condition decides the case it is written for and that the order "
          "between them holds.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
