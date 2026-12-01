# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""The case-series runner reads each round from its own record.

`bench/run_case_series.py` ends a series SATURATED only on a completed
round that changed nothing and recorded no failed operation, or where the
report comparison says the latest round did not improve. Each arm hands
`round_outcome` or `series_outcome` a record of a shape the end-to-end
chain writes and asserts the reading. The record shapes are those of the
chain's own outcomes: a change whose second report could not be
obtained, a stop before a verdict, proposals nothing judged, a loop that
named no stop reason, a refusal before editing, and a completed round
with and without a failed operation.

A static arm asserts that the runner's source names no absolute path, so
the series it runs is chosen by its arguments.

Not established: what the chain writes for a real case. That needs the
chain and the archive, and is what the runner is for.
"""

from __future__ import annotations

import ast
import importlib.util
import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[1]
RUNNER = ROOT / "bench" / "run_case_series.py"


def _runner():
    spec = importlib.util.spec_from_file_location("_case_series", RUNNER)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _rec(**kw) -> dict:
    base = {"verdict": "MODEL_UNCHANGED", "execution": "completed",
            "exit": 0, "coordinates_changed": False, "report_after": None,
            "report_before": "before.xml", "local_stop_reason": "converged",
            "local_loop": {"ran": True, "operations_failed": []}}
    base.update(kw)
    return base


FAILURE = {"iteration": 2, "operation_id": "refine_whole_model",
           "raised": "ValueError", "reason": "a planted failure"}


def test_records_that_are_not_saturation_never_read_saturated() -> None:
    R = _runner()
    cases = {
        "model changed, second report not obtained":
            (_rec(verdict="NOT_JUDGED", exit=3, coordinates_changed=True),
             R.INCOMPLETE),
        "stopped by the caller":
            (_rec(verdict="STOPPED_BEFORE_A_VERDICT", execution="stopped",
                  exit=3, local_stop_reason="caller_stopped"), R.INCOMPLETE),
        "a refused decision":
            (_rec(verdict="STOPPED_BEFORE_A_VERDICT", execution="stopped",
                  exit=3, local_stop_reason="decision_refused"),
             R.INCOMPLETE),
        "proposals nothing judged":
            (_rec(verdict="NOT_JUDGED_LOCALLY", execution="unjudged",
                  exit=3, local_stop_reason="not_judged"), R.INCOMPLETE),
        "no stop reason recorded":
            (_rec(verdict="EXECUTION_FAILED", execution="unknown", exit=2,
                  local_stop_reason=None), R.FAILED),
        "an operation failed and the loop carried on":
            (_rec(local_loop={"ran": True,
                              "operations_failed": [FAILURE]}), R.FAILED),
        "the failure carried at the top level":
            (_rec(operations_failed=[FAILURE]), R.FAILED),
        "the record does not say whether an operation failed":
            (_rec(local_loop={"ran": True}), R.INCOMPLETE),
        "refused before editing":
            (_rec(verdict="BLOCKED_BEFORE_EDITING", execution="not started",
                  exit=1, local_loop={}), R.BLOCKED),
        "the loop stopped on a failure":
            (_rec(verdict="EXECUTION_FAILED", execution="failed", exit=2,
                  local_stop_reason="operation_failed"), R.FAILED),
        "no record at all": (None, R.FAILED),
    }
    wrong = []
    for label, (record, want) in cases.items():
        got, why = R.round_outcome(record, 0 if record else 1)
        if got != want:
            wrong.append(f"{label}: {got} ({why}), expected {want}")
        if got == R.SATURATED:
            wrong.append(f"{label}: read SATURATED")
    assert not wrong, "\n  ".join(wrong)
    print(f"  ok   {len(cases)} records that are not saturation read "
          f"FAILED, BLOCKED or INCOMPLETE")


def test_a_completed_round_that_changed_nothing_is_saturated() -> None:
    R = _runner()
    got, why = R.round_outcome(_rec(), 0)
    assert got == R.SATURATED, (got, why)
    got, _ = R.round_outcome(_rec(exit=3), 3)
    assert got != R.SATURATED, "a non-zero exit read SATURATED"
    print("  ok   a completed MODEL_UNCHANGED round at exit 0 with no failed "
          "operation is SATURATED, and the same at exit 3 is not")


def test_a_judged_change_goes_to_the_comparison() -> None:
    R = _runner()
    rec = _rec(verdict="IMPROVED_ON_THE_ARCHIVE", coordinates_changed=True,
               report_after="after.xml")
    assert R.round_outcome(rec, 0)[0] == R.COMPARE
    rec["local_loop"] = {"ran": True, "operations_failed": [FAILURE]}
    assert R.round_outcome(rec, 0)[0] == R.FAILED, (
        "a judged change from a round in which an operation failed was "
        "sent on to the comparison")
    print("  ok   a judged change is compared, unless an operation failed")


def test_the_comparison_decides_saturation_and_what_is_kept() -> None:
    R = _runner()

    def ser(round_, sat):
        return {"latest_against_previous": {"round": round_, "why": "w"},
                "saturated": sat, "saturation_why": "s"}

    assert R.series_outcome(ser("IMPROVED", False)) == (
        R.COMPARE, "the latest round still improved", True)
    got = R.series_outcome(ser("NOT IMPROVED", True))
    assert got[0] == R.SATURATED and got[2] is False, got
    got = R.series_outcome(ser("NOT COMPARABLE", None))
    assert got[0] == R.NOT_COMPARABLE and got[2] is False, got
    got = R.series_outcome(None)
    assert got[0] == R.NOT_COMPARABLE and got[2] is False, got
    print("  ok   only an IMPROVED round's model is kept, and a comparison "
          "that could not be made is NOT COMPARABLE")


FAKE_MAIN = """import json, os, pathlib, sys
state = pathlib.Path(os.environ["FAKE_STATE"])
plan = json.loads(pathlib.Path(os.environ["FAKE_PLAN"]).read_text())
seen = json.loads(state.read_text()) if state.is_file() else {}
key = "compare" if "--compare-reports" in sys.argv else "round"
n = seen.get(key, 0)
seen[key] = n + 1
seen.setdefault("argv", []).append(sys.argv[1:])
state.write_text(json.dumps(seen))
print(json.dumps(plan[key][n]))
raise SystemExit(plan[key][n].get("exit", 0) if key == "round" else 0)
"""


def _series(tmp, plan, extra=()) -> tuple:
    """Run the runner's main() against a stand-in package that answers
    from `plan`, and return (status, series.json, the argv each call got)."""
    import json
    import os
    R = _runner()
    code = tmp / "code"
    (code / "depverdict").mkdir(parents=True)
    (code / "depverdict" / "__init__.py").write_text("")
    (code / "depverdict" / "__main__.py").write_text(FAKE_MAIN)
    (tmp / "plan.json").write_text(json.dumps(plan))
    model, sf = tmp / "in.cif", tmp / "in.mtz"
    model.write_text("data_in\n")
    sf.write_text("sf\n")
    old = {k: os.environ.get(k) for k in ("FAKE_STATE", "FAKE_PLAN")}
    os.environ["FAKE_STATE"] = str(tmp / "state.json")
    os.environ["FAKE_PLAN"] = str(tmp / "plan.json")
    try:
        # The runner refuses without consent to send; the stand-in
        # package sends nothing.
        rc = R.main(["--label", "stand-in", "--model", str(model),
                     "--sf", str(sf), "--report", str(tmp / "r0.xml"),
                     "--code", str(code), "--out", str(tmp / "out"),
                     "--i-consent-to-send-to-wwpdb", *extra])
    finally:
        for k, v in old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
    series = json.loads((tmp / "out" / "series.json").read_text())
    calls = json.loads((tmp / "state.json").read_text())["argv"]
    return rc, series, calls


def _judged(final, exit_=0, failed=()):
    return _rec(verdict="IMPROVED_ON_THE_ARCHIVE", exit=exit_,
                coordinates_changed=True, report_after=f"{final}.xml",
                final_model=final,
                local_loop={"ran": True, "operations_failed": list(failed)})


def _compared(round_, sat):
    return {"latest_against_previous": {"round": round_, "why": "w"},
            "latest_against_input": {"round": round_}, "saturated": sat,
            "saturation_why": "s"}


def test_a_series_keeps_only_an_improved_rounds_model(tmp_path) -> None:
    """Round 1 improves and its model is carried; round 2 does not and the
    series ends SATURATED with round 1's model as the result."""
    plan = {"round": [_judged("m1.cif"), _judged("m2.cif")],
            "compare": [_compared("IMPROVED", False),
                        _compared("NOT IMPROVED", True)]}
    rc, series, calls = _series(tmp_path, plan)
    assert rc == 0, (rc, series)
    assert series["series_verdict"] == "SATURATED", series
    assert series["final_model"] == "m1.cif", series["final_model"]
    rounds = [c for c in calls if "--end-to-end" in c]
    assert rounds[1][0] == "m1.cif", (
        f"round 2 did not start from round 1's improved model: {rounds[1]}")
    assert [r["comparison"]["model_kept"] for r in series["rounds"]] == \
        [True, False], series["rounds"]
    print("  ok   an improved round's model starts the next round; a round "
          "that did not improve is reported and its model is not kept")


def test_a_failed_operation_ends_the_series_failed(tmp_path) -> None:
    plan = {"round": [_judged("m1.cif", failed=[FAILURE])], "compare": []}
    rc, series, calls = _series(tmp_path, plan)
    assert series["series_verdict"] == "FAILED", series
    assert rc == 1, rc
    assert not [c for c in calls if "--compare-reports" in c], (
        "a round in which an operation failed was compared")
    assert series["final_model"] == str(tmp_path / "in.cif"), series
    print("  ok   a round with a failed operation ends the series FAILED and "
          "its model is not kept")


def test_the_series_record_carries_the_r_free_a_round_did_not_measure(
        tmp_path) -> None:
    """A round whose loop measured no R-free for a model says so in its
    row, so a round that changed nothing for that reason does not read
    as one that measured and found nothing to change."""
    unmeasured = [{"model": "in.cif", "roles": ["compared_with"],
                   "reason": "the zero-cycle refinement did not run",
                   "cause": "no_restraint_dictionary"}]
    rec = _judged("m1.cif")
    rec["local_loop"]["r_free_not_measured"] = unmeasured
    plan = {"round": [rec, _judged("m2.cif")],
            "compare": [_compared("IMPROVED", False),
                        _compared("NOT IMPROVED", True)]}
    rc, series, _ = _series(tmp_path, plan)
    assert [r.get("r_free_not_measured") for r in series["rounds"]] == [
        unmeasured, None], series["rounds"]
    print("  ok   a round's unmeasured R-free reaches the series record; a "
          "record that carries no list reads None")


def test_every_round_is_given_the_ligand_names(tmp_path) -> None:
    """`--ligand-name` is repeatable and reaches every round's chain as
    given, in order, and the series record carries the names."""
    plan = {"round": [_judged("m1.cif"), _judged("m2.cif")],
            "compare": [_compared("IMPROVED", False),
                        _compared("NOT IMPROVED", True)]}
    names = ["A/701=ampicillin", "B/702=penicillin G"]
    rc, series, calls = _series(
        tmp_path, plan,
        extra=[x for n in names for x in ("--ligand-name", n)])
    assert rc == 0, (rc, series)
    rounds = [c for c in calls if "--end-to-end" in c]
    assert len(rounds) == 2, rounds
    for argv in rounds:
        got = [argv[i + 1] for i, x in enumerate(argv)
               if x == "--ligand-name"]
        assert got == names, argv
    assert series["ligand_names"] == names, series
    print("  ok   every round is given the ligand names, in order")


def test_no_ligand_name_passes_nothing(tmp_path) -> None:
    plan = {"round": [_rec()], "compare": []}
    rc, series, calls = _series(tmp_path, plan)
    assert rc == 0 and series["ligand_names"] == [], series
    assert not any("--ligand-name" in c for c in calls), calls


def test_the_runner_names_no_absolute_path() -> None:
    src = RUNNER.read_text()
    bad = [n.value for n in ast.walk(ast.parse(src))
           if isinstance(n, ast.Constant) and isinstance(n.value, str)
           and (n.value.startswith(("/", "~")) or ":\\" in n.value)]
    assert not bad, f"the runner's source carries absolute paths: {bad}"
    print("  ok   the runner names no absolute path; its inputs are "
          "arguments")
