#!/usr/bin/env python3
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""The recorded round of the rotamer operation, read against the decision rule.

One real round of the rotamer operation is recorded in
`bench/rotamer_round.json`, and these controls hold that record to the
decision rule: every flag the evaluator raised carries exactly one case,
every proposal came from an accepted strict majority, every abstention's
stated reason holds against its own numbers, no restraint that was satisfied
before is unsatisfied after, and every targeted flag cleared with no new
outlier. No figure from that file is repeated here, so that this script
reads the record rather than copying it.

When the record is absent the file reports NOT RUN and exits 2. The record
is gitignored, for the reason `.gitignore` gives: it names a structure that
is not released and carries that structure's torsions, so it stays on the
machine that made it. Status 2 is the one this project reserves for a
control that could not reach its input. `tests/test_standalone_controls.py`
reports it as a skip rather than a pass, and
`bench/measure_mutation_coverage.py` records a suite exiting 2 as
constraining nothing. A suite exiting 0 without running would be counted
among those that took part, and the coverage denominator would be
overstated.

The exit status is per file, so these controls have a file of their own. A
file whose other arms need nothing exits 0 wherever it runs and cannot carry
a declaration about an arm that could not run. The arms that do run on a
clone, over the released case series, are in
`tests/test_rotamer_operation.py`.

Run: ./.venv/bin/python -I tests/test_rotamer_round_record.py
"""
from __future__ import annotations

import json
import pathlib

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent

RECORD = ROOT / "bench" / "rotamer_round.json"

fails: list = []
skipped: list = []
n = 0


def check(name: str, cond, detail: str = "") -> None:
    global n
    n += 1
    cond = bool(cond)
    print(f"  {'PASS' if cond else 'FAIL'}  {name}"
          + (f": {detail}" if detail else ""))
    if not cond:
        fails.append(f"{name}{(': ' + detail) if detail else ''}")


def not_exercised(name: str, why: str) -> None:
    """NOT A PASS and not a failure: the state could not be produced here."""
    skipped.append(f"{name}: {why}")
    print(f"  NOT EXERCISED  {name}: {why}")


def record(r: dict) -> None:
    check("every flag the evaluator raised carries exactly one case",
          r["accounting_entries"] == r["flags_considered"]
          and sum(r["decision_cases"].values()) == r["flags_considered"],
          f"{r['accounting_entries']} entry(ies) and "
          f"{sum(r['decision_cases'].values())} case(s) for "
          f"{r['flags_considered']} flag(s)")

    if r.get("state") != "applied":
        not_exercised("the round's corrections cleared their flags",
                      f"the record's state is {r.get('state')!r}, so no "
                      f"correction was applied in it")
        return

    # Every proposal came from an accepted strict majority, checked against
    # the record's own conformation groups.
    bad = []
    for a in r["accounting"]:
        if a["case"] != "proposed":
            continue
        scored = a["copies_scored"]
        maj = [g for g in a["conformations"]
               if g["all_accepted"] and g["n"] * 2 > scored]
        if not maj:
            bad.append(f"{a['chain']}{a['seqid']} has no accepted majority")
            continue
        if a["proposed"][0]["chis"] != maj[0]["target_chis"]:
            bad.append(f"{a['chain']}{a['seqid']} target is not the "
                       f"majority's representative")
    check("every proposal's target is the representative of an accepted "
          "strict majority", not bad, "; ".join(bad) or
          f"{r['decision_cases'].get('proposed', 0)} proposal(s)")

    # Every abstention's stated reason holds against its own numbers.
    wrong = []
    for a in r["accounting"]:
        case = a["case"]
        if case == "no_accepted_majority":
            scored = a["copies_scored"]
            if any(g["all_accepted"] and g["n"] * 2 > scored
                   for g in a["conformations"]):
                wrong.append(f"{a.get('chain')}{a['seqid']} says no "
                             f"accepted majority and has one")
        elif case == "flagged_copy_at_least_as_well_supported":
            maj = [g for g in a["conformations"]
                   if g["all_accepted"]
                   and g["n"] * 2 > a["copies_scored"]]
            if not maj:
                wrong.append(f"{a.get('chain')}{a['seqid']} claims a "
                             f"density comparison with no majority to "
                             f"compare against")
    check("every abstention's stated case holds against its own "
          "conformation groups", not wrong, "; ".join(wrong) or
          f"{sum(v for k, v in r['decision_cases'].items() if k != 'proposed')}"
          f" abstention(s)")

    check("the operations applied match the operations proposed",
          len(r["operations_applied"]) + len(r["operations_declined"])
          == len(r["operations_proposed"]),
          f"{len(r['operations_applied'])} applied, "
          f"{len(r['operations_declined'])} declined, "
          f"{len(r['operations_proposed'])} proposed")

    check("no restraint that was satisfied before is unsatisfied after",
          r["library_outliers_before"] == r["library_outliers_after"],
          f"{r['library_outliers_before']} -> {r['library_outliers_after']}")

    check("every targeted flag cleared in the evaluator's verdict on the "
          "written model",
          not r["targeted_remaining"],
          f"{len(r['targeted_cleared'])} of {len(r['targeted'])} cleared, "
          f"still flagged {r['targeted_remaining']}")

    check("and no new outlier appeared", not r["new_outliers"],
          str(r["new_outliers"]))

    check("the outlier count fell by exactly the number cleared, so "
          "nothing moved that was not asked about",
          r["evaluator_outliers_before"] - r["evaluator_outliers_after"]
          == len(r["targeted_cleared"]),
          f"{r['evaluator_outliers_before']} -> "
          f"{r['evaluator_outliers_after']}, "
          f"{len(r['targeted_cleared'])} cleared")

    check("the inputs were not modified",
          r["inputs_unchanged"].get("intact") is True,
          str(r["inputs_unchanged"])[:70])


def main() -> int:
    if not RECORD.exists():
        # Exit 2 rather than 0. Nothing was read, so nothing was
        # established, and the mutation-coverage scan counts a suite exiting
        # 0 as one that took part. The record is not committed because it
        # names an unreleased structure.
        print(f"NOT RUN: {RECORD.relative_to(ROOT)} is absent, so no round "
              f"was read and nothing was established, which is not a pass. "
              f"The record is gitignored because it names an unreleased "
              f"structure; run bench/measure_rotamer_round.py on a machine "
              f"that holds it. The released-data arm of the same decision "
              f"rule is in tests/test_rotamer_operation.py and does run "
              f"here.")
        return 2

    print("  THE COMMITTED ROUND")
    record(json.loads(RECORD.read_text()))
    print(f"\n  {n - len(fails)} of {n} controls pass"
          + (f", and {len(skipped)} could not be exercised here"
             if skipped else ""))
    for s in skipped:
        print(f"    NOT EXERCISED  {s}")
    if fails:
        print("    FAILED: " + "; ".join(fails))
    print("  WHAT THIS DOES NOT ESTABLISH: that a validation report agrees "
          "with the evaluator run here, or that a corrected torsion is the "
          "true conformation. The report is the authority and the record "
          "names one entry whose flags are not independent across copies. "
          "This reads a record; it does not re-run the pass, so it cannot "
          "detect a change in the code that wrote the record.")
    return 1 if fails else 0


if __name__ == "__main__":
    raise SystemExit(main())
