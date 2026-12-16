# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""The improvement claim rests on the held-out endpoints, and only those.

Four of the six metrics the archive judges are scored over residues
the decision loop's own selection chose, because the first validation
report is what the policy reads to pick targets. So a gain in those
four establishes that the intended change reaches the intended
classification, and not that the structure is better. These arms pin
that rule in both directions:

  * a movement confined to the target-selected metrics does not give
    `IMPROVED_ON_THE_ARCHIVE` and does not exit 0;
  * a movement in a held-out endpoint does;
  * and a regression in a target-selected metric is still `WORSE`,
    a property the scoping keeps. A gain on a metric the selection
    chose the targets for is not evidence of benefit. A loss on one
    is still a loss.

They also pin the second axis, which depends on the run and not on a
constant: `DCC_R` is the archive's recalculation of R-work, so a kept
reciprocal-space refinement makes it an optimised quantity and it stops
being an endpoint for that run. `DCC_Rfree` does not, because REFMAC
withholds the free set from the target function.

The caller is exercised as well as the function. One arm runs
`endtoend.chain` with the transfer stubbed, so the applied-operations
argument is supplied by the shipped code path rather than by an arm,
and one runs the command line, so the exit status a caller chains on is
the one measured.

Not assessed: whether a real run improves anything. No arm here
contacts the validation service, and the comparison is exercised on
report attribute dictionaries, the unit the function takes in
production.

ON NOTHING: one arm runs the comparison on two empty reports and
requires `NOT_JUDGED` rather than a pass, with the unreadable metrics
named. Every other arm builds its own input, so NOT APPLICABLE does
not arise for them.
"""

from __future__ import annotations

import io
import json
import pathlib
import sys
import tempfile

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from depverdict import endtoend as E                        # noqa: E402
from depverdict import fetch_report as FR                   # noqa: E402

REPORT_XML = """<?xml version="1.0" ?>
<wwPDB-validation-information>
  <Entry pdbid="test" PDB-resolution="{res}" clashscore="{clash}"
         percent-rota-outliers="{rota}" percent-RSRZ-outliers="{rsrz}"
         percent-rama-outliers="0.00" DCC_R="{r}" DCC_Rfree="{rfree}"
         DataCompleteness="99.0" WilsonBestimate="35.000"/>
</wwPDB-validation-information>
"""


def _report(**over) -> dict:
    """A pair of readable reports, at the precision the service reports."""
    base = {"clashscore": "3.00", "percent-rota-outliers": "2.00",
            "percent-RSRZ-outliers": "5.00",
            "percent-rama-outliers": "0.50",
            "DCC_R": "0.2000", "DCC_Rfree": "0.2500",
            "PDB-resolution": "1.80", "DataCompleteness": "99.0"}
    # A value computed from the reflections, as every report of the
    # service carries, so the pair is established to be on one data
    # set. Without one the data identity is untested and a verdict
    # that would exit 0 is barred.
    base["WilsonBestimate"] = "35.000"
    base.update({k: str(v) for k, v in over.items()})
    return base


# ------------------------------------------- the rule, in both directions
def test_a_targeted_only_gain_is_not_an_improvement() -> None:
    """Every metric that moved is one the selection chose the targets for.

    The first report steered the loop to the flagged residues and the
    second report scores those residues, so the selector and the judge
    are one instrument. The outcome is therefore
    `IMPROVED_ON_TARGETED_METRICS_ONLY` at a non-zero status, and not
    IMPROVED at exit 0.
    """
    before = _report()
    after = _report(clashscore=1.00, **{"percent-RSRZ-outliers": 3.00,
                                        "percent-rota-outliers": 1.00,
                                        "percent-rama-outliers": 0.00})
    c = E.compare_archive(before, after)
    assert c["verdict"] != E.IMPROVED, c["verdict"]
    assert c["verdict"] == E.IMPROVED_TARGETED_ONLY, c["verdict"]
    assert E.EXIT_FOR[c["verdict"]] != 0, E.EXIT_FOR[c["verdict"]]
    assert c["primary_better"] == [], c["primary_better"]
    assert len(c["secondary_better"]) == 4, c["secondary_better"]
    assert "target-selected" in c["why"], c["why"]
    # The movements are still reported in full. Scoping the verdict does
    # not hide the rows, so a reader sees what moved.
    assert len(c["better"]) == 4, c["better"]
    print(f"  ok   four target-selected gains and no held-out movement "
          f"gives {c['verdict']} at exit "
          f"{E.EXIT_FOR[c['verdict']]}, not IMPROVED at 0")


def test_a_held_out_gain_is_an_improvement() -> None:
    """The other half: the scoping is not an exemption.

    Without this arm the rule above is indistinguishable from a
    comparison that can never say IMPROVED at all.
    """
    before = _report()
    after = _report(DCC_Rfree="0.2400")
    c = E.compare_archive(before, after)
    assert c["verdict"] == E.IMPROVED, c["verdict"]
    assert E.EXIT_FOR[c["verdict"]] == 0, E.EXIT_FOR[c["verdict"]]
    assert [m["metric"] for m in c["primary_better"]] == ["DCC_Rfree"], (
        c["primary_better"])
    print("  ok   a held-out R-free gain of 0.0100 gives IMPROVED at "
          "exit 0")


def test_a_targeted_regression_is_still_worse() -> None:
    """A regression is judged over every metric, whatever the scoping.

    A gain on a target-selected metric is not evidence of benefit. A
    loss on one is a real loss whatever chose the target, so WORSE and
    MIXED are read over every judged metric. Scoping both directions
    to the held-out pair would let a model that added clashes and
    rotamer outliers report NO_ARCHIVE_CHANGE at exit 0.
    """
    before = _report()
    after = _report(clashscore=5.00, **{"percent-rota-outliers": 4.00})
    c = E.compare_archive(before, after)
    assert c["verdict"] == E.WORSE, c["verdict"]
    assert E.EXIT_FOR[c["verdict"]] != 0, E.EXIT_FOR[c["verdict"]]
    assert len(c["worse"]) == 2, c["worse"]

    mixed = E.compare_archive(before, _report(clashscore=5.00,
                                              DCC_Rfree="0.2400"))
    assert mixed["verdict"] == E.MIXED, mixed["verdict"]
    print("  ok   a target-selected regression is WORSE, and one with a "
          "held-out gain is MIXED, both at a non-zero status")


def test_every_verdict_declares_an_exit_status() -> None:
    """Every verdict declares its exit status, so none takes the
    fallback status of 1 without saying so."""
    names = {v for k, v in vars(E).items()
             if k.isupper() and isinstance(v, str) and v.isupper()
             and ("ARCHIVE" in v or "JUDGED" in v or "IMPROVED" in v
                  or "PARTIAL" in v or v.startswith("MODEL")
                  or v.startswith("NOT_RUN") or v.startswith("STOPPED")
                  or v.startswith("EXECUTION") or v.startswith("BLOCKED"))}
    missing = sorted(n for n in names if n not in E.EXIT_FOR)
    assert not missing, (
        f"these verdicts have no declared exit status, so a caller "
        f"chaining on it reads the fallback: {missing}")
    assert E.EXIT_FOR[E.IMPROVED_TARGETED_ONLY] != 0
    print(f"  ok   {len(names)} verdict(s) each declare a status, and "
          f"{E.IMPROVED_TARGETED_ONLY} is "
          f"{E.EXIT_FOR[E.IMPROVED_TARGETED_ONLY]}")


# ------------------------------------------ the second axis: what ran
def test_not_stated_is_not_the_same_as_nothing_kept() -> None:
    """An unstated provenance is no evidence that nothing refined."""
    unstated = E.primary_endpoints(None)
    assert "DCC_R" not in unstated["metrics"], unstated
    assert "DCC_Rfree" in unstated["metrics"], unstated
    assert "not stated" in unstated["why"], unstated["why"]

    nothing_kept = E.primary_endpoints([])
    assert set(nothing_kept["metrics"]) == set(E.PRIMARY_METRICS), (
        nothing_kept)
    assert nothing_kept["applied_operations"] == [], nothing_kept
    print("  ok   NOT STATED drops R-work and an empty applied set keeps "
          "both endpoints, which are different answers")


#: The sentence every explanation of the endpoint carries, as written. It
#: is spelled out here rather than read from `endtoend._NOT_BLIND`, so an
#: arm cannot pass because the constant was emptied.
SHARED_FREE_SET = ("recalculates R-free on the same free reflections the "
                   "loop uses to keep or refuse a change")


def test_every_endpoint_reason_says_the_free_set_is_shared() -> None:
    """`DCC_Rfree` is held out of the selection and not of the loop.

    The loop keeps or refuses a cycle on R-free over the deposited free
    reflections, and the archive recalculates R-free on the same ones,
    whatever the run kept. So the reason states it on every branch: the
    applied operations not stated, none kept, a kept refinement, and
    kept operations that leave the global fit alone, where both
    endpoints stand.
    """
    from depverdict.orchestrate import catalogue as C
    refining = [op.id for op in C.OPERATIONS
                if any(q.startswith(E.GLOBAL_FIT_QUANTITY)
                       for q in op.disturbs)]
    quiet = [op.id for op in C.OPERATIONS
             if op.disturbs
             and not any(q.startswith(E.GLOBAL_FIT_QUANTITY)
                         for q in op.disturbs)]
    assert refining and quiet, (
        "the catalogue lacks an operation for one of the branches, so "
        "this arm cannot reach every branch. It is void, not passing.")
    cases = {"not stated": None, "none kept": [],
             "a refinement kept": [refining[0]],
             "only operations that leave the global fit": [quiet[0]]}
    for name, ops in cases.items():
        why = E.primary_endpoints(ops)["why"]
        assert SHARED_FREE_SET in why and "not a blind test" in why, (
            f"{name}: the endpoint reason does not say the free set is "
            f"shared with the loop: {why}")
    print(f"  ok   the endpoint reason says the free set is shared on all "
          f"{len(cases)} branches")


def test_the_curated_end_to_end_limits_say_the_free_set_is_shared() -> None:
    """The curated prose for `--end-to-end` names `DCC_Rfree` as the
    held-out endpoint, so it carries the same sentence as the README and
    the help.

    ON NOTHING: `docs/` is absent from the coverage scan's sandbox, so
    there the arm prints NOT CHECKED and asserts nothing.
    """
    import json
    import pathlib
    prose = (pathlib.Path(__file__).resolve().parent.parent / "docs"
             / "capability_prose.json")
    if not prose.is_file():
        print(f"  NOT CHECKED: {prose.name} is absent here, so the curated "
              f"prose was not read")
        return
    entries = json.loads(prose.read_text())
    held = {k: v for k, v in entries.items()
            if isinstance(v, dict)
            and any(isinstance(t, str) and "held-out endpoint" in t
                    for t in v.values())}
    assert "--end-to-end (+ --i-am-sending-this-to-wwpdb)" in held, (
        "the curated --end-to-end entry no longer names a held-out "
        "endpoint, so this arm has nothing to check. It is void, not "
        "passing.")
    for key, fields in held.items():
        for f, t in fields.items():
            if isinstance(t, str) and "held-out endpoint" in t:
                flat = " ".join(t.split())
                assert SHARED_FREE_SET in flat, (
                    f"{prose.name}, {key}, {f}: names a held-out endpoint "
                    f"without saying the free set is shared with the loop")
    print(f"  ok   curated entries naming a held-out endpoint: "
          f"{len(held)}, and each says the free set is shared")


def test_a_kept_refinement_drops_r_work_from_the_endpoints() -> None:
    """Read from the catalogue's own `disturbs`, not from a list here."""
    from depverdict.orchestrate import catalogue as C
    refining = [op.id for op in C.OPERATIONS
                if any(q.startswith(E.GLOBAL_FIT_QUANTITY)
                       for q in op.disturbs)]
    assert refining, (
        "no catalogue operation declares the global fit, so this arm "
        "cannot establish anything and the axis is unmeasured here")
    got = E.primary_endpoints([refining[0]])
    assert got["metrics"] == ("DCC_Rfree",), got
    assert got["dropped"] == ["DCC_R"], got

    # The set is restricted to operations with a non-empty `disturbs`.
    # `not any(...)` over an empty tuple is True, so without the
    # `op.disturbs and` guard the set would include the 12 operations
    # that declare nothing, and the assertion below would require an
    # undeclared operation to keep both endpoints. `catalogue.py`
    # defines an empty `disturbs` as undeclared and not as a
    # declaration of safety, and `refine.carry` is in that state while
    # writing coordinates.
    quiet = [op.id for op in C.OPERATIONS
             if op.disturbs
             and not any(q.startswith(E.GLOBAL_FIT_QUANTITY)
                         for q in op.disturbs)]
    assert quiet, ("every operation that declares its effects refines, "
                   "so the negative arm is void")
    kept = E.primary_endpoints([quiet[0]])
    assert set(kept["metrics"]) == set(E.PRIMARY_METRICS), kept

    # An operation the catalogue does not carry cannot be shown to
    # leave R-work alone, so it counts with the ones that do not.
    unknown = E.primary_endpoints(["no.such.operation"])
    assert unknown["metrics"] == ("DCC_Rfree",), unknown
    assert unknown["optimised_by"]["unresolved"] == ["no.such.operation"]
    print(f"  ok   {refining[0]} drops DCC_R, {quiet[0]} does not, and an "
          f"unresolvable id is counted with the refinements")


def test_an_r_work_gain_after_a_refinement_is_not_an_improvement() -> None:
    """R-work is what the refinement minimised, so it cannot judge it."""
    from depverdict.orchestrate import catalogue as C
    refining = next(op.id for op in C.OPERATIONS
                    if any(q.startswith(E.GLOBAL_FIT_QUANTITY)
                           for q in op.disturbs))
    before, after = _report(), _report(DCC_R="0.1800")
    judged = E.compare_archive(before, after,
                               applied_operations=[refining])
    assert judged["verdict"] != E.IMPROVED, judged["verdict"]
    assert "DCC_R" in [m["metric"] for m in judged["better"]], (
        "the movement must still be REPORTED, with its direction")
    print(f"  ok   R-work falling 0.2000 to 0.1800 after {refining} is "
          f"{judged['verdict']}, with the movement still reported")


# ------------------------------------- the floor in the report's own units
def test_the_bar_cannot_hide_one_whole_member() -> None:
    """The declared 0.10 points covers three residues on a large model.

    One rotamer outlier is 100/N percentage points, so an absolute
    floor admits more real members the larger the structure and two
    cases judged by it are not comparable. The bar is capped at one
    member of the report's own denominator, and never loosened past
    the declared floor.
    """
    small = E.compare_archive(_report(**{"_rows": 120}),
                              _report(**{"_rows": 120,
                                         "percent-rota-outliers": 2.08}))
    row = next(m for m in small["metrics"]
               if m["metric"] == "percent-rota-outliers")
    assert row["tolerance"] == E.ARCHIVE_TOLERANCE[
        "percent-rota-outliers"], row["tolerance_bar"]

    big = E.compare_archive(_report(**{"_rows": 3000}),
                            _report(**{"_rows": 3000,
                                       "percent-rota-outliers": 2.07}))
    row_big = next(m for m in big["metrics"]
                   if m["metric"] == "percent-rota-outliers")
    assert row_big["tolerance"] < E.ARCHIVE_TOLERANCE[
        "percent-rota-outliers"], row_big["tolerance_bar"]
    assert row_big["direction"] == "WORSE", row_big
    # Under the declared floor alone the same movement reads as noise:
    # two new rotamer outliers in a 3000-residue model are 0.07 points,
    # inside a 0.10 floor.
    blind = E.compare_archive(_report(),
                              _report(**{"percent-rota-outliers": 2.07}))
    assert next(m for m in blind["metrics"]
                if m["metric"] == "percent-rota-outliers"
                )["direction"] == "unchanged"
    print(f"  ok   0.07 points is noise under the declared floor and "
          f"WORSE at a bar of {row_big['tolerance']} derived from 3000 "
          f"modelled subgroups")


def test_a_report_with_no_denominator_names_the_bar_it_used() -> None:
    """The row records which bar was used and why, so the fallback to
    the declared floor is distinguishable from a derived bar."""
    c = E.compare_archive(_report(), _report(clashscore=3.05))
    row = next(m for m in c["metrics"] if m["metric"] == "clashscore")
    bar = row["tolerance_bar"]
    assert row["tolerance"] == E.ARCHIVE_TOLERANCE["clashscore"]
    assert bar["from"] == "the declared absolute floor", bar
    assert "no usable _clashes count" in bar["why"], bar
    # A report that carries the count prices one clash from the
    # report's own two numbers rather than from an atom count.
    priced = E.compare_archive(_report(**{"_clashes": 60}),
                               _report(**{"_clashes": 60,
                                          "clashscore": 3.05}))
    prow = next(m for m in priced["metrics"] if m["metric"] == "clashscore")
    assert prow["tolerance_bar"]["one_member_is"] == 0.05, (
        prow["tolerance_bar"])
    assert prow["tolerance"] < E.ARCHIVE_TOLERANCE["clashscore"]
    print(f"  ok   with no count the declared floor is used and said so; "
          f"with 60 clashes behind 3.00 one clash is 0.05 units and the "
          f"bar is {prow['tolerance']}")


def test_an_empty_comparison_is_not_a_pass() -> None:
    """ON NOTHING. Two reports carrying no metric establish nothing."""
    c = E.compare_archive({}, {})
    assert c["verdict"] == E.NOT_JUDGED, c["verdict"]
    assert E.EXIT_FOR[c["verdict"]] != 0
    assert sorted(c["unreadable"]) == sorted(E.ARCHIVE_METRICS), (
        c["unreadable"])
    print("  ok   an empty comparison is NOT_JUDGED at a non-zero "
          "status, with all six named unreadable")


# ------------------------------------------------- the caller, not the helper
class _Stub:
    """Stand in for the transfer, and record what it was handed."""

    def __init__(self, reports, raise_on=None):
        self.reports = list(reports)
        self.raise_on = raise_on
        self.calls = 0

    def __call__(self, model, out_dir, structure_factors="", maps="",
                 timeout=900, **kw):
        assert kw.get(FR.CONSENT_ARG) is True, (
            "the chain called the transfer without declaring consent")
        self.calls += 1
        od = pathlib.Path(out_dir)
        od.mkdir(parents=True, exist_ok=True)
        xml = od / "report.xml"
        xml.write_text(self.reports.pop(0))
        return {"report_xml": str(xml), "report_pdf": None,
                "sent": {"model": str(model), "file_count": 1},
                "program": "stub", "how": "stub", "returncode": 0,
                "phenix_version": None, "consent": True, "note": "stub"}


CLEAN_CHECK = {"findings": [], "counts": {}, "inputs_intact": True,
               "model": "in.cif", "structure_factors": "", "notes": [],
               "integrity": {"intact": True}}


def _patched(stub, loop, check=CLEAN_CHECK):
    """Replace the three boundaries, leaving the chain itself real."""
    import depverdict.orchestrate.driver as D
    saved = (FR.fetch, E.run_mod.run, D.run)
    FR.fetch = stub
    E.run_mod.run = lambda *a, **k: check
    D.run = lambda *a, **k: loop
    return saved


def _restore(saved):
    import depverdict.orchestrate.driver as D
    FR.fetch, E.run_mod.run, D.run = saved


def _log(path: pathlib.Path, run_id: str, rows) -> str:
    """A decision log in the driver's own shape, written by this arm."""
    with open(path, "w") as fh:
        for op, kept in rows:
            fh.write(json.dumps({"run_id": run_id, "kept": kept,
                                 "decision": {"operation_id": op}}) + "\n")
    return str(path)


def test_the_chain_supplies_the_applied_operations_itself() -> None:
    """The caller arm: the chain reads the applied set from its own log.

    `primary_endpoints` passing its own arms does not show that the
    shipped chain supplies the argument, and the chain is where a
    reported verdict comes from.
    """
    from depverdict.orchestrate import catalogue as C
    refining = next(op.id for op in C.OPERATIONS
                    if any(q.startswith(E.GLOBAL_FIT_QUANTITY)
                           for q in op.disturbs))
    with tempfile.TemporaryDirectory() as td:
        d = pathlib.Path(td)
        model, changed = d / "in.cif", d / "out.cif"
        model.write_text("data_in\n_entry.id IN\n")
        changed.write_text("data_out\n_entry.id OUT\n# edited\n")
        stub = _Stub([
            REPORT_XML.format(res="1.80", clash="5.00", rota="2.00",
                              rsrz="9.00", r="0.2000", rfree="0.2500"),
            REPORT_XML.format(res="1.80", clash="5.00", rota="2.00",
                              rsrz="9.00", r="0.1800", rfree="0.2500")])
        loop = {"stop_reason": "converged", "stop_detail": "",
                "cycles_run": 1, "cycles_accepted": 1,
                "model_changed": True, "model_out": str(changed),
                "run_id": "RUN-A",
                "decision_log": _log(d / "decision_log.jsonl", "RUN-A",
                                     [(refining, True),
                                      ("geometry.bond", False)])}
        saved = _patched(stub, loop)
        try:
            out = E.chain(str(model), str(d / "run"),
                          structure_factors=str(d / "sf.cif"),
                          **{FR.CONSENT_ARG: True})
        finally:
            _restore(saved)

    applied = out["local_loop"]["applied_operations"]
    assert applied["ids"] == [refining], applied
    assert out["archive"]["primary_endpoints"] == ["DCC_Rfree"], (
        out["archive"]["primary_endpoints"])
    # R-work fell and the refinement minimised it, so the chain does not
    # report an improvement on it.
    assert out["verdict"] != E.IMPROVED, out["verdict"]
    assert out["exit"] != 0, out["exit"]
    print(f"  ok   the chain read {refining} from its own decision log "
          f"and judged on DCC_Rfree alone, giving {out['verdict']}")

    # The other direction, which pins the caller rather than the
    # helper. With a non-refining operation kept, R-work is held out
    # and an improvement in it stands. A chain that did not supply the
    # applied set would read as NOT STATED here and drop DCC_R, and the
    # run's only movement, in a held-out endpoint, would not be reported
    # as an improvement.
    quiet = next(op.id for op in C.OPERATIONS
                 if not any(q.startswith(E.GLOBAL_FIT_QUANTITY)
                            for q in op.disturbs))
    with tempfile.TemporaryDirectory() as td:
        d = pathlib.Path(td)
        model, changed = d / "in.cif", d / "out.cif"
        model.write_text("data_in\n_entry.id IN\n")
        changed.write_text("data_out\n_entry.id OUT\n# edited\n")
        stub = _Stub([
            REPORT_XML.format(res="1.80", clash="5.00", rota="2.00",
                              rsrz="9.00", r="0.2000", rfree="0.2500"),
            REPORT_XML.format(res="1.80", clash="5.00", rota="2.00",
                              rsrz="9.00", r="0.1800", rfree="0.2500")])
        loop = {"stop_reason": "converged", "cycles_run": 1,
                "cycles_accepted": 1, "model_changed": True,
                "model_out": str(changed), "run_id": "RUN-G",
                "decision_log": _log(d / "decision_log.jsonl", "RUN-G",
                                     [(quiet, True)])}
        saved = _patched(stub, loop)
        try:
            out2 = E.chain(str(model), str(d / "run"),
                           structure_factors=str(d / "sf.cif"),
                           **{FR.CONSENT_ARG: True})
        finally:
            _restore(saved)
    assert out2["local_loop"]["applied_operations"]["ids"] == [quiet], (
        out2["local_loop"]["applied_operations"])
    assert out2["archive"]["primary_endpoints"] == sorted(
        E.PRIMARY_METRICS), out2["archive"]["primary_endpoints"]
    assert out2["verdict"] == E.IMPROVED, out2["verdict"]
    assert out2["exit"] == 0, out2["exit"]
    print(f"  ok   with {quiet} kept and no refinement, R-work is held "
          f"out and the same movement gives IMPROVED at exit 0")


def test_a_log_that_disagrees_with_the_summary_is_not_stated() -> None:
    """A partial list would read as a complete one."""
    with tempfile.TemporaryDirectory() as td:
        d = pathlib.Path(td)
        empty = _log(d / "log.jsonl", "RUN-B", [("geometry.bond", False)])
        got = E._applied_operations(
            {"decision_log": empty, "run_id": "RUN-B",
             "cycles_accepted": 1})
        assert got["ids"] is None, got
        assert "accepted" in got["why"], got["why"]
        # A log carrying another run's rows is filtered by run_id.
        mixed = _log(d / "log2.jsonl", "RUN-C", [("refine.refmac", True)])
        other = E._applied_operations(
            {"decision_log": mixed, "run_id": "RUN-D",
             "cycles_accepted": 0})
        assert other["ids"] == [], other
    print("  ok   a log that names no operation for an accepted cycle is "
          "NOT STATED, and another run's rows are not read as this "
          "run's")


def test_a_mistyped_input_is_a_refusal_and_not_a_traceback() -> None:
    """A structure-factor path that does not exist is refused inside the
    chain: the outcome is NOT_JUDGED with nothing transferred, and no
    FileNotFoundError reaches the caller.
    """
    with tempfile.TemporaryDirectory() as td:
        d = pathlib.Path(td)
        model = d / "in.cif"
        model.write_text("data_in\n_entry.id IN\n")
        stub = _Stub([REPORT_XML.format(res="1.80", clash="5.00",
                                        rota="2.00", rsrz="9.00",
                                        r="0.2000", rfree="0.2500")])
        import depverdict.orchestrate.driver as D
        saved = (FR.fetch, D.run)
        FR.fetch = stub
        D.run = lambda *a, **k: {}
        try:
            out = E.chain(str(model), str(d / "run"),
                          structure_factors=str(d / "no_such_sf.cif"),
                          **{FR.CONSENT_ARG: True})
        finally:
            FR.fetch, D.run = saved
        assert out["verdict"] == E.NOT_JUDGED, out["verdict"]
        assert out["exit"] != 0, out["exit"]
        assert "could not be read" in out["why"], out["why"]
        assert stub.calls == 0, (
            f"a model was transferred before the input check that "
            f"stopped the chain ({stub.calls} call(s))")
    print("  ok   a mistyped structure-factor path is NOT_JUDGED with "
          "nothing sent, rather than a FileNotFoundError out of the "
          "chain")


def test_an_unreadable_second_report_keeps_the_fetch_count() -> None:
    """Two transfers happened, and the outcome says so.

    The chain returns its result dict rather than raising, so the
    fetch count reaches the caller and a run that sent the model twice
    is not reported as one that did not run.
    """
    for label, body in (("no Entry element",
                         "<?xml version='1.0' ?><nothing/>"),
                        ("malformed XML",
                         "<?xml version='1.0' ?><Entry unclosed=")):
        with tempfile.TemporaryDirectory() as td:
            d = pathlib.Path(td)
            model, changed = d / "in.cif", d / "out.cif"
            model.write_text("data_in\n_entry.id IN\n")
            changed.write_text("data_out\n_entry.id OUT\n# edited\n")
            stub = _Stub([
                REPORT_XML.format(res="1.80", clash="5.00", rota="2.00",
                                  rsrz="9.00", r="0.2000", rfree="0.2500"),
                body])
            loop = {"stop_reason": "converged", "cycles_run": 1,
                    "cycles_accepted": 1, "model_changed": True,
                    "model_out": str(changed), "run_id": "RUN-E"}
            saved = _patched(stub, loop)
            try:
                out = E.chain(str(model), str(d / "run"),
                              structure_factors=str(d / "sf.cif"),
                              **{FR.CONSENT_ARG: True})
            finally:
                _restore(saved)
            assert out["verdict"] == E.NOT_JUDGED, (label, out["verdict"])
            assert out["fetches_performed"] == 2, (label, out)
            assert out["reports_obtained"] == 2, (label, out)
            assert out["exit"] != 0, (label, out["exit"])
            assert "must not be deposited" in out["why"], out["why"]
    print("  ok   an unreadable second report is NOT_JUDGED with both "
          "transfers still counted, for a missing Entry and for "
          "malformed XML")


def test_the_command_line_exits_non_zero_on_a_targeted_only_gain() -> None:
    """The user-facing path. The status is what a caller chains on."""
    from depverdict import cli
    with tempfile.TemporaryDirectory() as td:
        d = pathlib.Path(td)
        model, changed = d / "in.cif", d / "out.cif"
        model.write_text("data_in\n_entry.id IN\n")
        changed.write_text("data_out\n_entry.id OUT\n# edited\n")
        sf = d / "sf.cif"
        sf.write_text("data_sf\n")
        stub = _Stub([
            REPORT_XML.format(res="1.80", clash="5.00", rota="2.00",
                              rsrz="9.00", r="0.2000", rfree="0.2500"),
            REPORT_XML.format(res="1.80", clash="1.00", rota="1.00",
                              rsrz="7.00", r="0.2000", rfree="0.2500")])
        loop = {"stop_reason": "converged", "cycles_run": 1,
                "cycles_accepted": 1, "model_changed": True,
                "model_out": str(changed), "run_id": "RUN-F"}
        saved = _patched(stub, loop)
        buf, real = io.StringIO(), sys.stdout
        sys.stdout = buf
        try:
            status = cli.main([
                str(model), "--end-to-end", "--out-dir", str(d / "run"),
                "--sf", str(sf), "--i-am-sending-this-to-wwpdb"])
        finally:
            sys.stdout = real
            _restore(saved)
        text = buf.getvalue()
    assert status != 0, (status, text[:400])
    assert E.IMPROVED_TARGETED_ONLY in text, text[:400]
    print(f"  ok   the command line reports {E.IMPROVED_TARGETED_ONLY} "
          f"and exits {status} when only target-selected metrics gained")


def test_the_selected_metric_gate_runs_and_can_still_fail() -> None:
    """The gate is run from the suite, so it runs wherever the suite does.

    `scripts/check_selected_metrics.py` derives the target-selected map
    from the policy's own source and holds the declaration in
    `endtoend.py` to it. This arm runs the gate and its self-test,
    which plants a dropped read, a flipped entry and a new read of a
    held-out metric's class and requires each to be caught.
    """
    import subprocess
    gate = (pathlib.Path(__file__).resolve().parents[1]
            / "scripts" / "check_selected_metrics.py")
    assert gate.is_file(), (
        f"{gate} is cited in depverdict/endtoend.py as the control that "
        f"keeps the held-out map honest, and it does not exist")
    for args, want, label in (
            ([], 0, "the declared map against the policy's own reads"),
            (["--selftest"], 0, "the gate's own planted conditions")):
        got = subprocess.run([sys.executable, "-I", str(gate)] + args,
                             capture_output=True, text=True,
                             cwd=str(gate.parents[1]))
        assert got.returncode == want, (
            f"{label}: exit {got.returncode}, wanted {want}\n"
            f"{got.stdout[-2000:]}{got.stderr[-2000:]}")
    # The map the gate checks is the one the verdict reads, not a
    # second copy: PRIMARY_METRICS is derived from the same dict.
    assert set(E.PRIMARY_METRICS) == {
        m for m, v in E.SELECTED_FROM_FIRST_REPORT.items() if not v}
    print(f"  ok   {gate.name} agrees with the declaration and its "
          f"self-test still catches a planted disagreement")

def test_an_undeclared_operation_is_not_read_as_safe() -> None:
    """An empty `disturbs` is undeclared, not "disturbs nothing".

    `_optimises_the_global_fit` counts an operation that is present in
    the catalogue with `disturbs=()` as unresolved, together with an id
    the catalogue does not carry. `catalogue.py` defines an empty field
    as undeclared, and an undeclared operation has not been shown to
    leave the global fit alone. 12 of the 35 catalogue operations are
    in that state, and `refine.carry` is among them while writing
    coordinates. Treating them as safe would let a run that refined
    report an R-work fall it had produced itself as an improvement on
    the archive.

    The other quiet arms pick an operation whose `disturbs` is
    non-empty, so none of them reaches this case.

    Both directions are asserted, because a rule that narrows on
    everything constrains nothing: an undeclared operation narrows the
    endpoints, and a declared one that does not name the global fit
    does not.
    """
    from depverdict.orchestrate import catalogue as C
    undeclared = sorted(op.id for op in C.OPERATIONS if not op.disturbs)
    assert undeclared, (
        "no operation has an empty `disturbs`, so this arm cannot "
        "exercise what it is about. It is void, not passing.")
    writes = [op.id for op in C.OPERATIONS
              if not op.disturbs
              and getattr(op, "kind", "") == "writes_coordinates"]

    for op in undeclared:
        got = E.primary_endpoints([op])
        assert got["metrics"] == ("DCC_Rfree",), (
            f"{op} declares no `disturbs`, so it cannot be shown to "
            f"leave R-work alone, yet the endpoints are {got['metrics']}")
        assert got["dropped"] == ["DCC_R"], (op, got)

    declared_quiet = [op.id for op in C.OPERATIONS
                      if op.disturbs
                      and not any(q.startswith(E.GLOBAL_FIT_QUANTITY)
                                  for q in op.disturbs)]
    if declared_quiet:
        kept = E.primary_endpoints([declared_quiet[0]])
        assert set(kept["metrics"]) == set(E.PRIMARY_METRICS), (
            f"{declared_quiet[0]} declares its effects and does not "
            f"name the global fit, so both endpoints must stand: "
            f"{kept}")
        print(f"  ok   {len(undeclared)} undeclared operation(s) narrow the "
              f"endpoints, {len(writes)} of them writing coordinates, and "
              f"{declared_quiet[0]} does not")
    else:
        print(f"  ok   {len(undeclared)} undeclared operation(s) narrow the "
              f"endpoints. NOT CHECKED: no declared operation leaves the "
              f"global fit alone, so the negative half is void here.")


if __name__ == "__main__":
    test_a_targeted_only_gain_is_not_an_improvement()
    test_a_held_out_gain_is_an_improvement()
    test_a_targeted_regression_is_still_worse()
    test_every_verdict_declares_an_exit_status()
    test_not_stated_is_not_the_same_as_nothing_kept()
    test_every_endpoint_reason_says_the_free_set_is_shared()
    test_the_curated_end_to_end_limits_say_the_free_set_is_shared()
    test_a_kept_refinement_drops_r_work_from_the_endpoints()
    test_an_r_work_gain_after_a_refinement_is_not_an_improvement()
    test_the_bar_cannot_hide_one_whole_member()
    test_a_report_with_no_denominator_names_the_bar_it_used()
    test_an_empty_comparison_is_not_a_pass()
    test_the_chain_supplies_the_applied_operations_itself()
    test_a_log_that_disagrees_with_the_summary_is_not_stated()
    test_a_mistyped_input_is_a_refusal_and_not_a_traceback()
    test_an_unreadable_second_report_keeps_the_fetch_count()
    test_the_command_line_exits_non_zero_on_a_targeted_only_gain()
    test_the_selected_metric_gate_runs_and_can_still_fail()
    test_an_undeclared_operation_is_not_read_as_safe()
    print("the improvement claim rests on the held-out endpoints, in "
          "both directions, and the chain and the command line supply "
          "them")
