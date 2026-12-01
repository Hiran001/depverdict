#!/usr/bin/env python3
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""The case series, as one record, with every denominator stated.

Reads every case record under `bench/cases/` and reports what the series
supports. Four denominators are reported separately, so that a finding
count is not read as a rate over the wrong one:

  `cases_enrolled`         packages that entered the set
  `cases_processed`        of those, the ones the checker ran to a verdict
  `cases_adjudicated`      of those, the ones with a completed review and
                           a package unchanged across the run
  `findings_adjudicated`   individual findings judged in those cases

Enrolment and processing are counted separately, and the flow figure is
the number processed. `run_case.py` enrols a package before any file is
selected, so a package whose selection is ambiguous, one holding no
coordinate file and one the checker raised on are all in the set with a
recorded reason. Such a record carries no verdict and no package digest,
so every field derived from them is absent.

A rate is reported only over findings judged in adjudicated cases. A case
without a completed review by a named reviewer is counted, named under
`cases_not_adjudicated`, and enters no rate. A series with no judged
finding yields counts and no rate.

    ./.venv/bin/python -I bench/summarise_cases.py
    ./.venv/bin/python -I bench/summarise_cases.py --selftest

ON NOTHING: with no case directory, or a directory holding no record, this
is SILENT and exits 0. Nothing is written in that state, so an absent
series cannot be read as a measured one. `--selftest` exercises the empty
directory and the enrolment accounting over records it builds itself.
"""
from __future__ import annotations

import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
CASES = ROOT / "bench" / "cases"
OUT = ROOT / "bench" / "case_series.json"

CROSS_FILE = ("consistency.numbers_across_files",
              "consistency.ligand_provenance")
ACTIONABLE = ("BLOCKER", "REQUIRED", "WARNING")


def is_processed(rec: dict) -> tuple[bool, bool]:
    """(processed, state_recorded) for one case record.

    The state is read from the record's `state` field, and `processed`
    is the only value that counts as a completed run. `run_case.py`
    enrols a case before it selects a file and records why it went no
    further, so a record carrying any other state has not been processed
    and is counted as enrolled only.

    A record with no `state` field is read by its verdict, which only a
    completed run produces. `state_recorded` is False in that case, and
    the caller counts and prints the cases whose state was inferred,
    because an inferred state and a recorded one are different evidence.

    `run_case.py` calls this before it overwrites an existing record, so
    the writer and the summariser apply one completion rule: a record
    counted as processed here is one the writer does not replace, which
    keeps its adjudication.

    ON NOTHING: an empty record is not processed and has no state
    recorded, so it is counted as enrolled and contributes to no
    accuracy denominator. `_selftest` arm 4 exercises that branch.
    """
    state = rec.get("state")
    state_recorded = state is not None
    if not state_recorded:
        return bool(rec.get("verdict")), False
    return state == "processed", True


def main() -> int:
    if not CASES.is_dir():
        print(f"  no case directory at {CASES}")
        print("  SILENT, NOT A FAILURE: a series with no cases is a series "
              "nobody has run yet.")
        return 0
    files = sorted(p for p in CASES.glob("*.json") if p.name != OUT.name)
    if not files:
        print(f"  {CASES} holds no case records.")
        print("  SILENT, NOT A FAILURE: nothing has been run.")
        return 0

    cases, adjudicated, judged = [], [], []
    reference, invalid = [], []
    for f in files:
        rec = json.loads(f.read_text())
        adj = rec.get("adjudication") or {}
        per = adj.get("per_finding") or []
        # `is_processed` is the completion rule the case writer also
        # applies.
        state = rec.get("state")
        processed, state_recorded = is_processed(rec)
        row = {
            "case": rec.get("case", f.stem),
            "state": state,
            "state_recorded": state_recorded,
            "processed": processed,
            "not_processed_because": rec.get("not_processed_because"),
            "verdict": (rec.get("verdict") or {}).get("state"),
            "coverage_complete": (rec.get("verdict") or {}).get(
                "coverage_complete"),
            "counts": rec.get("counts", {}),
            # Whether the case ran with its reflection data. The writer
            # records "used", "absent" (the package offered none) or
            # "undetermined" (it offered a file whose role could not be
            # classified, so what the case ran without is not
            # established). A record without the field reads as
            # "not recorded", which is kept as a value of its own.
            "structure_factors_state": (
                (rec.get("inputs_used") or {}).get(
                    "structure_factors_state", "not recorded")
                if rec.get("inputs_used") else "not recorded"),
            "inputs_supplied_but_unresolved": [
                u.get("file") for u in
                (rec.get("inputs_supplied_but_unresolved") or [])],
            "findings": len(rec.get("findings", [])),
            "actionable": sum(1 for x in rec.get("findings", [])
                              if x.get("severity") in ACTIONABLE),
            "cross_file": sum(1 for x in rec.get("findings", [])
                              if x.get("check") in CROSS_FILE
                              and x.get("severity") in ACTIONABLE),
            "cross_file_uncheckable": sum(
                1 for x in rec.get("findings", [])
                if x.get("check") in CROSS_FILE
                and x.get("severity") == "UNCHECKED"),
            "package_unchanged": rec.get("package_unchanged"),
            # A case is valid when it was processed and its record states
            # that the package was unchanged across the run. Any other
            # processed case is void: the result is not known to describe
            # the files it was measured on, so its findings enter no
            # accuracy denominator. It stays in the flow count, so that
            # how often this happens is visible.
            #
            # An unprocessed case is not valid and is not void. It has no
            # digest set to compare, so the absence of
            # `package_unchanged` is not read as a change.
            "valid": (processed
                      and rec.get("package_unchanged") is True),
            # Adjudication is a property of the review: a named reviewer
            # and a completed review, whatever the number of judgements.
            # A package that produced no finding can therefore be
            # adjudicated, and a clean run that a reviewer confirmed
            # clean is the evidence that reporting nothing was correct.
            "review_complete": bool(adj.get("review_complete")),
            "adjudicated": bool(adj.get("adjudicated_by"))
                           and bool(adj.get("review_complete")),
            "findings_judged": len(per),
            "reference_defects": len(adj.get("reference_defects") or []),
        }
        # Every judgement is matched to an emitted finding by its
        # identifier. A judgement naming no emitted finding, a finding
        # judged more than once and a finding emitted without an
        # identifier are each recorded as an accounting problem, because
        # the counts look plausible in every one of those cases.
        emitted = [x.get("finding_id") for x in rec.get("findings", [])
                   if x.get("finding_id")]
        named = [x.get("finding_id") for x in per]
        row["judgements_naming_no_finding"] = sorted(
            n for n in named if n not in set(emitted))
        row["findings_judged_more_than_once"] = sorted(
            {n for n in named if named.count(n) > 1})
        row["findings_emitted_without_an_id"] = (
            len(rec.get("findings", [])) - len(emitted))
        row["findings_not_judged"] = sorted(set(emitted) - set(named))
        problems = (row["judgements_naming_no_finding"]
                    + row["findings_judged_more_than_once"])
        if problems:
            invalid.append(f"{row['case']}: {problems}")
        if row["findings_emitted_without_an_id"]:
            invalid.append(
                f"{row['case']}: {row['findings_emitted_without_an_id']} "
                f"finding(s) carry no identifier, so no judgement about "
                f"them can be validated")
        cases.append(row)
        if row["adjudicated"] and row["valid"]:
            adjudicated.append(row["case"])
            judged += per
            reference += adj.get("reference_defects") or []

    real = sum(1 for x in judged if x.get("judgement") == "real")
    false = sum(1 for x in judged if x.get("judgement") == "false_alarm")
    undecided = sum(1 for x in judged
                    if x.get("judgement") not in ("real", "false_alarm"))
    decided = real + false
    # Reference defects the reviewer recorded and the program did not
    # report. A series that counts only emitted findings cannot
    # distinguish a tool that reports correctly from one that reports
    # nothing.
    missed = [d for d in reference if not d.get("reported_by_depverdict")]
    in_scope = [d for d in reference if d.get("in_scope") is not False]
    missed_in_scope = [d for d in missed if d.get("in_scope") is not False]

    processed = [c for c in cases if c["processed"]]
    not_processed = [c for c in cases if not c["processed"]]
    inferred = [c for c in processed if not c["state_recorded"]]

    out = {
        "cases_enrolled": len(cases),
        "cases_processed": len(processed),
        "cases_enrolled_not_processed": [
            {"case": c["case"],
             "state": c["state"] or "no state recorded",
             "not_processed_because": (
                 c["not_processed_because"]
                 or "the record carries neither a state nor a verdict, so "
                    "why it did not run is not recorded")}
            for c in sorted(not_processed, key=lambda r: r["case"])],
        "cases_processed_with_state_inferred_from_a_verdict": sorted(
            c["case"] for c in inferred),
        # What the processed cases ran on, as a breakdown by state rather
        # than a single count. A case that ran without reflection data
        # and a case given a reflection file that could not be classified
        # are different facts about a package, and only the second
        # concerns the intake.
        "processed_by_structure_factors_state": {
            s: sorted(c["case"] for c in processed
                      if c["structure_factors_state"] == s)
            for s in sorted({c["structure_factors_state"]
                             for c in processed})},
        "cases_with_inputs_supplied_but_unresolved": {
            c["case"]: c["inputs_supplied_but_unresolved"]
            for c in cases if c["inputs_supplied_but_unresolved"]},
        "cases_adjudicated": len(adjudicated),
        "cases_not_adjudicated": sorted(c["case"] for c in cases
                                        if not c["adjudicated"]),
        # Void is a property of a run, so the list is drawn from the
        # processed cases only.
        "cases_void_package_changed": sorted(
            c["case"] for c in processed
            if c["package_unchanged"] is not True),
        "findings_adjudicated": len(judged),
        "judged_real": real,
        "judged_false_alarm": false,
        "judged_undecided": undecided,
        # The rate is over decided alerts, real plus false alarm. With
        # undecided findings in the denominator the false-alarm fraction
        # would fall as the number the reviewer could not settle rises,
        # which is unrelated to the tool. The bounds over every judged
        # finding are reported in the next field.
        "false_alarm_rate_over_decided": (
            round(false / decided, 4) if decided else None),
        "false_alarm_rate_bounds_over_all_judged": (
            [round(false / len(judged), 4),
             round((false + undecided) / len(judged), 4)]
            if judged else None),
        "reference_defects_recorded": len(reference),
        "reference_defects_in_scope": len(in_scope),
        "reference_defects_missed": len(missed),
        "reference_defects_missed_in_scope": len(missed_in_scope),
        "sensitivity_over_in_scope_reference_defects": (
            round((len(in_scope) - len(missed_in_scope)) / len(in_scope), 4)
            if in_scope else None),
        "accounting_problems": invalid,
        "cross_file_actionable_by_case": {c["case"]: c["cross_file"]
                                          for c in cases},
        "cross_file_uncheckable_by_case": {
            c["case"]: c["cross_file_uncheckable"] for c in cases},
        "per_case": cases,
        "what_this_does_not_establish": (
            "A finding count is not a false-positive rate, and the "
            "fraction of emitted alerts judged false is not a "
            "false-positive rate either: that needs a denominator of "
            "independently labelled non-defects, which this series does "
            "not have. Sensitivity here is over the defects a reviewer "
            "recorded, so it bounds what was missed only among problems "
            "somebody looked for. "
            "A rate appears "
            "here only over the findings a person judged, and the cases "
            "with no judgement recorded are named rather than averaged in. "
            "The cases are whatever packages were available, not a sample "
            "of any population, so nothing here is a prevalence."),
    }
    OUT.write_text(json.dumps(out, indent=1))

    print(f"  cases enrolled      {out['cases_enrolled']}")
    print(f"  cases processed     {out['cases_processed']}")
    print(f"  cases adjudicated   {out['cases_adjudicated']}"
          + (f"   NOT adjudicated: "
             f"{', '.join(out['cases_not_adjudicated'])}"
             if out["cases_not_adjudicated"] else ""))
    print(f"  findings adjudicated {out['findings_adjudicated']}")
    # How often a package cannot be processed is itself a result, so the
    # enrolled and unprocessed cases are named beside the flow count
    # rather than folded into it.
    if out["cases_enrolled_not_processed"]:
        print(f"  ENROLLED AND NOT PROCESSED "
              f"{len(out['cases_enrolled_not_processed'])}, contributing "
              f"nothing to any denominator below:")
        for c in out["cases_enrolled_not_processed"]:
            print(f"    {c['case']}: {c['state']}, "
                  f"{c['not_processed_because']}")
    else:
        print("  every enrolled case was processed, so the enrolment and "
              "the flow count are the same number")
    if out["cases_processed_with_state_inferred_from_a_verdict"]:
        inf = ", ".join(
            out["cases_processed_with_state_inferred_from_a_verdict"])
        print(f"  state INFERRED from the presence of a verdict, the "
              f"record carrying no state field: {inf}")
    for s, names in sorted(
            out["processed_by_structure_factors_state"].items()):
        print(f"  reflection data {s}: {len(names)} processed case(s)"
              + (f", {', '.join(names)}" if s != "used" else ""))
    if out["cases_with_inputs_supplied_but_unresolved"]:
        print("  SUPPLIED AND NOT RESOLVED. A file this could not classify "
              "is not the same fact as an absent one, so these cases ran "
              "without an input whose role is unestablished:")
        for case, fs in sorted(
                out["cases_with_inputs_supplied_but_unresolved"].items()):
            print(f"    {case}: {', '.join(fs)}")
    print()
    print(f"  {'case':22}{'state':20}{'verdict':20}{'findings':>9}"
          f"{'actionable':>12}{'cross-file':>12}{'uncheckable':>13}")
    for c in cases:
        print(f"  {c['case'][:21]:22}"
              f"{str(c['state'] or 'not recorded')[:19]:20}"
              f"{str(c['verdict'])[:19]:20}"
              f"{c['findings']:>9}{c['actionable']:>12}"
              f"{c['cross_file']:>12}{c['cross_file_uncheckable']:>13}")
    print()
    if out["cases_void_package_changed"]:
        void = ", ".join(out["cases_void_package_changed"])
        print(f"  VOID, the package changed during the run: {void}")
        print(f"  These {len(out['cases_void_package_changed'])} of "
              f"{out['cases_processed']} processed case(s) stay in the "
              f"flow count and are excluded from every accuracy "
              f"denominator, because the result does not describe the "
              f"files it was measured on.")
    if judged:
        print(f"  judged real {real}, false alarm {false}, undecided "
              f"{undecided}, over {len(judged)} finding(s) in "
              f"{len(adjudicated)} case(s)")
        if decided:
            print(f"  false alarms among DECIDED alerts: {false} of "
                  f"{decided} = "
                  f"{out['false_alarm_rate_over_decided']}")
        lo, hi = out["false_alarm_rate_bounds_over_all_judged"]
        print(f"  over every judged finding the fraction lies in "
              f"[{lo}, {hi}], the width being the {undecided} the "
              f"reviewer could not settle")
    else:
        print("  NO RATE IS REPORTED. No case carries a completed review, "
              "so the series supports counts and nothing about "
              "correctness.")
    if reference:
        print(f"  reference defects {len(reference)} recorded, "
              f"{len(in_scope)} in scope, {len(missed_in_scope)} of those "
              f"not reported by the program")
        if in_scope:
            print(f"  sensitivity over in-scope reference defects: "
                  f"{out['sensitivity_over_in_scope_reference_defects']}")
    else:
        print("  NO SENSITIVITY IS REPORTED. No case carries a "
              "reference-defect ledger, so nothing here bounds what the "
              "program missed, and a tool reporting nothing would score "
              "the same as one reporting everything.")
    print(f"\n  wrote {OUT}")
    print("  " + out["what_this_does_not_establish"])
    # An accounting problem sets the exit status to 1. A judgement
    # naming a finding that was never emitted, or naming one twice, makes
    # every count derived from it unsafe. The record and the figures
    # above are still written, with the problems listed under
    # `accounting_problems`, and the status is what a caller acts on.
    if invalid:
        print("\n  NOT A PASS: the adjudication does not line up with what "
              "was emitted, so no rate here is safe to quote:")
        for x in invalid:
            print(f"    {x}")
        return 1
    return 0


def _selftest() -> int:
    """Exercise the accounting over records this builds, both ways.

    Arm 1 builds three cases that stopped before a verdict and two that
    ran, and requires a flow count of two. Arm 2 builds the same five
    cases with every state set to `processed` and requires five, so the
    flow count is shown to follow the records: a summariser that counted
    every record would report five in both.

    Arm 3 runs over an empty directory and requires exit 0 with no series
    file written, which exercises the declaration that an empty series is
    SILENT rather than a pass.

    Arm 4 checks `is_processed` on five record shapes, and requires a
    completed record with no `state` field to be counted as processed and
    named as inferred.
    """
    import tempfile

    def rec(d, name, **kw):
        body = {"case": name, "findings": [], "counts": {},
                "adjudication": {"adjudicated_by": "", "per_finding": [],
                                 "review_complete": False,
                                 "reference_defects": []}}
        body.update(kw)
        (d / f"{name}.json").write_text(json.dumps(body))

    def run(d, out):
        global CASES, OUT
        keep_cases, keep_out = CASES, OUT
        CASES, OUT = d, out
        try:
            code = main()
        finally:
            CASES, OUT = keep_cases, keep_out
        return code, (json.loads(out.read_text()) if out.exists() else None)

    stops = (("two_models", "ambiguous_selection", "two coordinate files"),
             ("no_model", "no_model", "no coordinate file in the package"),
             ("raised", "execution_failed", "ValueError: planted"))
    bad = []
    with tempfile.TemporaryDirectory() as td:
        root = pathlib.Path(td)

        # Arm 1: three stops and two runs.
        d1 = root / "mixed"
        d1.mkdir()
        for name, state, why in stops:
            rec(d1, name, state=state, not_processed_because=why)
        rec(d1, "held", state="processed", package_unchanged=True,
            verdict={"state": "READY", "coverage_complete": True})
        rec(d1, "moved", state="processed", package_unchanged=False,
            package_files_changed=["model.cif"],
            verdict={"state": "NOT_READY", "coverage_complete": True})
        code, a = run(d1, root / "mixed.json")
        if a is None:
            bad.append("arm 1 wrote no series file")
        else:
            if a["cases_enrolled"] != 5:
                bad.append(f"arm 1 enrolled {a['cases_enrolled']}, not 5")
            if a["cases_processed"] != 2:
                bad.append(f"arm 1 processed {a['cases_processed']}, not 2. "
                           f"A case that stopped before a verdict is being "
                           f"counted in the flow denominator.")
            named = {c["case"] for c in a["cases_enrolled_not_processed"]}
            if named != {n for n, _, _ in stops}:
                bad.append(f"arm 1 names {sorted(named)} as unprocessed, "
                           f"not {sorted(n for n, _, _ in stops)}")
            if any(not c["not_processed_because"]
                   for c in a["cases_enrolled_not_processed"]):
                bad.append("arm 1 lists an unprocessed case with no reason")
            if a["cases_void_package_changed"] != ["moved"]:
                bad.append(f"arm 1 void = {a['cases_void_package_changed']}, "
                           f"not ['moved']. Only a case that ran can be void "
                           f"for its package having moved.")
            if code != 0:
                bad.append(f"arm 1 exit {code}, not 0")

        # Arm 2, the negative control: the same five, all processed.
        d2 = root / "allrun"
        d2.mkdir()
        for name, _, _ in stops:
            rec(d2, name, state="processed", package_unchanged=True,
                verdict={"state": "READY", "coverage_complete": True})
        rec(d2, "held", state="processed", package_unchanged=True,
            verdict={"state": "READY", "coverage_complete": True})
        rec(d2, "moved", state="processed", package_unchanged=True,
            verdict={"state": "READY", "coverage_complete": True})
        _, b = run(d2, root / "allrun.json")
        if b is None:
            bad.append("arm 2 wrote no series file")
        else:
            if b["cases_processed"] != 5:
                bad.append(f"arm 2 processed {b['cases_processed']}, not 5, "
                           f"so the flow count no longer rises when the "
                           f"cases do run and arm 1 proves nothing")
            if b["cases_enrolled_not_processed"]:
                bad.append(f"arm 2 calls "
                           f"{b['cases_enrolled_not_processed']} "
                           f"unprocessed when every state says processed")
            if b["cases_void_package_changed"]:
                bad.append(f"arm 2 void = {b['cases_void_package_changed']} "
                           f"with every package held")

        # Arm 3: nothing to summarise.
        d3 = root / "empty"
        d3.mkdir()
        code, c = run(d3, root / "empty.json")
        if code != 0:
            bad.append(f"an empty series exits {code}, not 0, so a project "
                       f"that has run nothing reads as a failure")
        if c is not None:
            bad.append("an empty series wrote a series file, which a reader "
                       "cannot tell from a measured one")

        # Arm 4: the rule the writer also reads, on the five record
        # shapes in `table`, which decide whether a rerun may replace a
        # record. The writer imports `is_processed` from this module, so
        # this arm constrains the summariser and the writer together.
        table = (
            ({}, False, False, "an empty record"),
            ({"state": "processed"}, True, True, "a recorded completion"),
            ({"state": "ambiguous_selection"}, False, True, "a recorded "
             "stop"),
            ({"verdict": {"state": "READY"}}, True, False, "a legacy "
             "completion with no state field"),
            ({"not_processed_because": "two coordinate files"}, False, False,
             "a legacy stop with no state field and no verdict"),
        )
        for body, want_done, want_recorded, what in table:
            done, recorded = is_processed(body)
            if (done, recorded) != (want_done, want_recorded):
                bad.append(
                    f"arm 4: {what} reads as processed={done}, "
                    f"state_recorded={recorded}, not "
                    f"({want_done}, {want_recorded}). The writer reads this "
                    f"rule before it replaces a record, so a disagreement "
                    f"here is a record a rerun may overwrite.")
        d4 = root / "legacy"
        d4.mkdir()
        rec(d4, "legacy_done", package_unchanged=True,
            verdict={"state": "READY", "coverage_complete": True})
        _, e = run(d4, root / "legacy.json")
        if e is None:
            bad.append("arm 4 wrote no series file")
        elif e["cases_processed"] != 1:
            bad.append(f"arm 4 processed {e['cases_processed']}, not 1, so a "
                       f"completed record written before the state field "
                       f"exists no longer counts as a result")
        elif (e["cases_processed_with_state_inferred_from_a_verdict"]
              != ["legacy_done"]):
            bad.append("arm 4 does not name the case whose state was "
                       "inferred, so the substitution is silent")

    if bad:
        print("NOT A PASS: the enrolment accounting does not hold:")
        for x in bad:
            print(f"    {x}")
        return 1
    print("  ok  4 of 4 arms: a stopped case is enrolled and not processed, "
          "the flow count still rises when the same cases run, an empty "
          "series is SILENT and writes nothing, and the completion rule the "
          "writer also reads holds on 5 record shapes")
    return 0


if __name__ == "__main__":
    if "--selftest" in sys.argv[1:]:
        raise SystemExit(_selftest())
    raise SystemExit(main())
