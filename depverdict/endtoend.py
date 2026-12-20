# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""The whole chain, judged by the archive at both ends.

Runs the package's surfaces in order and returns one verdict: the
deposition check, the identification of every modelled component, a
wwPDB validation report for the input, the local decision loop and,
where the model changed, a validation report for the output. The
verdict is the comparison of the two reports, and what it can claim
depends on where each judging number comes from.

Identity before the baseline. Every non-polymer component is
identified by `ligand.identify.identify_and_recode`, the identification
`--identify` runs, before the first report is requested. A component
is recoded only where its modelled coordinates are one current
dictionary stereoisomer exactly (`ligand.identify.EXACT_MATCH_RULE`),
and the recoded copy is then the input both reports and the loop
describe. Every reading is recorded under `identification`, whether or
not it led to a recode. Identification never stops the chain: where it
raises, the reason is recorded and the model is used as supplied.

Target-selected metrics. The first report is passed into the decision
loop, and the policy reads its rotamer, RSRZ, clash, Ramachandran,
angle, bond and plane rows to choose which sites to act on. The
residues the archive flagged are therefore the residues the loop is
steered to, and `percent-rota-outliers`, `percent-RSRZ-outliers`,
`percent-rama-outliers` and `clashscore` in the second report score
those same residues. On those four of the six judged metrics the
selector and the judge are one instrument, so a movement in them
shows that the intended change reaches the intended classification
and does not show that the structure is better.

Held-out metrics. `DCC_R` and `DCC_Rfree` are not read by the policy.
They are judged by the archive, are not targeted by the selection,
and are the candidates for carrying the comparison. `compare_archive`
labels every metric with `selected_from_first_report` and derives
`IMPROVED` from the held-out set alone. A run in which only
target-selected metrics moved is `IMPROVED_ON_TARGETED_METRICS_ONLY`
at a non-zero status, which reports what was measured without
claiming overall improvement. `scripts/check_selected_metrics.py`
derives the map from the policy's own source and fails when the two
disagree.

Losses and gains. A regression is judged over all six metrics and a
gain over the held-out set only. A gain on a metric the selection
chose the targets for is technical compatibility rather than benefit,
while a loss on one is a loss whatever chose the target. `WORSE` and
`MIXED` are therefore computed over every judged metric and
`IMPROVED` over the held-out set.

Fitted quantities. `DCC_R` is the service's own recalculation of
R-work, the quantity a reciprocal-space refinement minimises, and the
loop can apply one. What the selection targets and what an applied
operation optimises are two different axes, and `DCC_R` is
independent on the first and not on the second. The comparison
therefore takes the operations the loop applied and kept, reads the
catalogue's `disturbs` field for each, and drops `DCC_R` from the
primary set where any of them names the global fit, which leaves
`DCC_Rfree` as the sole primary endpoint. R-free stays because REFMAC
withholds the free set from the target function. It is not a blind test:
the archive recalculates R-free on the same free reflections the loop
uses to keep or refuse a change, so `DCC_Rfree` is an external
cross-check of that selection. Where the applied
operations are not stated, `DCC_R` is dropped as well: an unstated
provenance is not evidence that nothing optimised it. `DCC_R` is
still reported, with its direction, labelled as a fitted quantity.

One round and two fetches. The second report is never read by
anything that chooses an operation, and the chain is one round rather
than an iteration. A loop that read the archive's verdict to decide
what to change next would make the archive the selector, and its
verdict would then depend on the choices it is judging. The local
loop therefore saturates against local instruments, and the archive
is read at the two ends only. The fetch count is bounded at
`MAX_ARCHIVE_FETCHES`, recorded on the result as `fetch_bound`, and
asserted before a comparison is returned. A third fetch, to confirm a
rollback, is not implemented.

Maps. Neither request carries a map: the service recalculates from
the observations. A supplied map is used locally, by the deposition
check and the decision loop. `maps_policy` declares which map
describes each of the two stages, and the resolved paths and the
reason are recorded on the result as `maps_sent`. `stage_specific`,
the default, pairs the caller's map with the input and the driver's
recomputed map with the promoted coordinates. `common_reference`
pairs one map with both stages and records that it describes the
input conformation.

Outcomes that are not verdicts. Where no comparison could be made,
for example because a report could not be obtained or read or the two
reports are not comparable, the outcome is `NOT_JUDGED` with the
reason named: neither a pass nor a failure. Where the model did not
change there is nothing for a second fetch to judge, and the outcome
says so rather than implying that the archive endorsed an
improvement.

Reading the result. A falling outlier count is not necessarily an
improvement, because a flag can be an accurate description of weak
data. Real-space outliers in contiguous runs whose B factors sit far
above the model median, with no unmodelled difference density, would
be lowered only by modelling order that was not observed. Every
archive metric is therefore reported with its direction, and the ones
that got worse are listed first.
"""

from __future__ import annotations

import pathlib
import xml.etree.ElementTree as ET

from . import fetch_report, run as run_mod

#: The archive is consulted on the input and, where the model changed,
#: on the output: two fetches, not a loop. The module docstring gives
#: the reason.
MAX_ARCHIVE_FETCHES = 2

#: Which map coefficients describe each of the two stages. The two
#: stages are two conformations and a map describes one of them, so
#: the pairing is declared and is recorded on the result as
#: `maps_sent`. Neither request to the service carries a map: the
#: service recalculates from the observations.
#:
#: `stage_specific`, the default. Each stage is paired with the map
#: computed from its own coordinates: the caller's map for the input
#: and, for the promoted model, the map the driver recomputed from it,
#: read from this run's own decision log. Where a map was supplied and
#: no recomputed one can be bound to the promoted coordinates, the
#: input's map is not substituted. The result records that under
#: `second_request_refused_but_not_blocking`, and the second report is
#: still requested.
#:
#: `common_reference`, on request. Both stages are paired with the
#: supplied map as a fixed reference, which holds one input of the
#: comparison constant. It is not the default because that map
#: describes the input conformation, and `maps_sent` says so.
MAPS_STAGE_SPECIFIC = "stage_specific"
MAPS_COMMON_REFERENCE = "common_reference"
MAPS_POLICIES = (MAPS_STAGE_SPECIFIC, MAPS_COMMON_REFERENCE)
DEFAULT_MAPS_POLICY = MAPS_STAGE_SPECIFIC

#: The archive's own quantities, and which direction is an improvement.
#: `-1` means lower is better. These are the judging numbers, and none
#: of them is read between the two fetches.
#:
#: Five of the six are connected to the loop in one of two ways,
#: recorded in the two maps below. Four are read by the target
#: selection (`SELECTED_FROM_FIRST_REPORT`), and `DCC_R` is the
#: service's recalculation of R-work, which a reciprocal-space
#: refinement minimises (`FITTED_BY_REFINEMENT`). What may carry a
#: claim of improvement on a given run is `primary_endpoints`, not
#: this list.
ARCHIVE_METRICS = {
    "clashscore": -1,
    "percent-rota-outliers": -1,
    "percent-RSRZ-outliers": -1,
    "percent-rama-outliers": -1,
    "DCC_Rfree": -1,
    "DCC_R": -1,
}

#: A movement smaller than this is treated as noise. Declared per
#: metric and before any comparison, so the bar is not chosen with a
#: result in view. The service reports clashscore and the percentages
#: to two decimals and the R values to four.
ARCHIVE_TOLERANCE = {
    "clashscore": 0.10,
    "percent-rota-outliers": 0.10,
    "percent-RSRZ-outliers": 0.10,
    "percent-rama-outliers": 0.10,
    "DCC_Rfree": 0.0020,
    "DCC_R": 0.0020,
}

#: Two reports are comparable only if they describe the same
#: experiment. Resolution is the field that must not move: a model
#: refitted at a different resolution is a different measurement, and
#: its metrics are not compared.
COMPARABILITY = {"PDB-resolution": 0.05}

#: The decimals the service reports each comparability field to, so
#: the test above is made at the precision a reader can see.
#:
#: A raw subtraction is not used. `1.85 - 1.80` is
#: `0.050000000000000044` in binary, which is larger than a declared
#: tolerance of `0.05`, so two reports at 1.80 and 1.85 Angstrom would
#: be read as different experiments. The six scored metrics round both
#: values and the difference to the precision declared for them, and
#: this field uses the same rule from the same helper.
COMPARABILITY_DECIMALS = {"PDB-resolution": 2}

#: The closed interval a comparability field must lie in to be a
#: measurement. A resolution at or below zero is not a distance and
#: nothing beyond 100 Angstrom is a diffraction limit. Two impossible
#: values can sit within tolerance of each other, so a field outside
#: this interval does not establish comparability.
COMPARABILITY_DOMAIN = {"PDB-resolution": (0.1, 100.0)}

#: The three comparability states. A field the reports do not carry
#: is an absence: it is not evidence that the two experiments match,
#: and it supports no claim in either direction.
COMPARABLE = "comparable"
NOT_COMPARABLE = "not_comparable"
COMPARABILITY_UNESTABLISHED = "unestablished"

#: The floor in the metric's own natural unit, for the four metrics
#: that are counts normalised by model size. A percentage of outliers
#: moves in steps of `100/N` and a clashscore in steps of its own value
#: per clash, so an absolute floor of 0.10 percentage points is well
#: under one residue on a 269-residue model and up to three residues
#: on a 3000-residue one. An absolute bar alone would hide more real
#: members the larger the structure, and cases of different size would
#: not be comparable with each other.
#:
#: The bar is the declared absolute floor above, reduced where that
#: floor is wide enough to hide a whole member of the report's own
#: denominator. It is therefore never looser than the declared floor,
#: and a movement of one member crosses it on a model of any size. The
#: value here is the number of members the bar must not hide: one.
#:
#: Where the denominator cannot be read, the declared absolute floor
#: stands alone and the metric's row names which bar was used and why.
#: Both rules are declared before any comparison. The R factors are
#: continuous and have no member unit, so they are not listed.
ARCHIVE_TOLERANCE_MEMBERS = {
    "clashscore": 1,
    "percent-rota-outliers": 1,
    "percent-RSRZ-outliers": 1,
    "percent-rama-outliers": 1,
}

#: Which of the report's own counts each member bar is measured in.
#: `_rows` counts `ModelledSubgroup` elements, which is every modelled
#: residue and ligand: an upper bound on the rotamer, Ramachandran and
#: RSRZ denominators, each of which covers a subset of them. An upper
#: bound on the denominator is a lower bound on one member, so the
#: derived cap errs toward counting a movement, and the row states
#: that the denominator is a bound. Clashscore is converted from the
#: report's own two numbers: one clash is worth
#: `clashscore / n_clashes` units, which needs no atom count.
MEMBER_DENOMINATOR = {
    "percent-rota-outliers": "_rows",
    "percent-RSRZ-outliers": "_rows",
    "percent-rama-outliers": "_rows",
    "clashscore": "_clashes",
}

#: The decimals the validation service reports each figure to. The
#: comparison is made at this precision, the one a reader sees.
#: `0.2520 - 0.2500` is `0.0020000000000000018` in binary, which
#: exceeds an inclusive tolerance of `0.0020` by `1.7e-18`.
ARCHIVE_DECIMALS = {
    "clashscore": 2,
    "percent-rota-outliers": 2,
    "percent-RSRZ-outliers": 2,
    "percent-rama-outliers": 2,
    "DCC_Rfree": 4,
    "DCC_R": 4,
}

#: The closed interval each judged metric must lie in to be a
#: measurement: `(lo, hi)`, inclusive, where `None` for `hi` means
#: unbounded above.
#:
#: An R factor is a ratio of structure-factor sums, so it cannot be
#: negative and cannot exceed 1. A percentage of outliers lies in 0 to
#: 100. A clashscore is clashes per 1000 atoms and cannot be negative,
#: and no upper bound is declared for it. A value outside its
#: interval, such as a final `DCC_Rfree` of `-0.01`, satisfies the
#: arithmetic and would otherwise be given the direction "better".
#:
#: This is a control on malformed input. How often the validation
#: service emits a value outside these bounds is not measured.
ARCHIVE_DOMAIN = {
    "clashscore": (0.0, None),
    "percent-rota-outliers": (0.0, 100.0),
    "percent-RSRZ-outliers": (0.0, 100.0),
    "percent-rama-outliers": (0.0, 100.0),
    "DCC_Rfree": (0.0, 1.0),
    "DCC_R": (0.0, 1.0),
}

#: A claim of overall improvement rests on the fit to the data, not on
#: geometry alone. Both must be readable from both reports or the
#: verdict is PARTIAL, whatever the other metrics did.
REQUIRED_FOR_A_VERDICT = ("DCC_R", "DCC_Rfree")

#: What each metric describes, so the report can separate them rather
#: than summing unlike things into one direction.
METRIC_CLASS = {
    "clashscore": "geometry",
    "percent-rota-outliers": "geometry",
    "percent-rama-outliers": "geometry",
    "percent-RSRZ-outliers": "local fit",
    "DCC_R": "global fit",
    "DCC_Rfree": "global fit",
}

#: Which judged metrics the selection targets.
#:
#: The first report is passed into the decision loop. The policy
#: iterates the flag classes in `for cls in ("rsrz", "rotamer",
#: "clash", "ramachandran")` and its route context carries those four
#: plus "bond", "angle" and "plane" under the key `"flag_classes"`,
#: both in `depverdict/orchestrate/policy.py`. A movement in a metric
#: marked True below is therefore scored over the residues the
#: selection chose. It shows that the intended change reaches the
#: intended classification and does not show that the structure is
#: better.
#:
#: Four of the six judged metrics are targeted. `DCC_R` and
#: `DCC_Rfree` are not read by the policy, so only those two can carry
#: the comparison, and they are also the two this module requires
#: before issuing a verdict.
#:
#: `scripts/check_selected_metrics.py` checks this map against the
#: policy. It parses the policy, collects the flag classes it reads in
#: every shape it reads them, maps them onto these names by rule
#: rather than by a literal of its own, and exits non-zero when the
#: derived set differs from the one below. Its `--selftest` plants a
#: dropped read, a flipped entry and a new read of a held-out metric's
#: class, and requires each to be caught.
SELECTED_FROM_FIRST_REPORT = {
    "percent-rota-outliers": True,
    "percent-RSRZ-outliers": True,
    "clashscore": True,
    # Read by the policy in its class iteration and in its route
    # context.
    "percent-rama-outliers": True,
    "DCC_R": False,
    "DCC_Rfree": False,
}

#: The metrics a claim of overall improvement may rest on: the ones
#: the selection does not target. Read by `primary_endpoints`, which
#: narrows them further for the run in hand, and by `compare_archive`,
#: which issues `IMPROVED` from these alone.
PRIMARY_METRICS = tuple(
    sorted(k for k, v in SELECTED_FROM_FIRST_REPORT.items() if not v))

#: What an applied operation optimises. This is a separate axis from
#: what the selection targets, and it depends on what ran rather than
#: on the metric alone. `DCC_R` is the validation service's
#: recalculation of R-work, and R-work is the quantity a
#: reciprocal-space refinement minimises, so a kept refinement cycle
#: makes `DCC_R` an optimised quantity whether or not the selection
#: read it. `DCC_Rfree` is not optimised: REFMAC withholds the free
#: set from the target function. The loop does use R-free on those same
#: free reflections to keep or refuse a change, so the archive's
#: recalculation is an external cross-check and not a blind test.
FITTED_BY_REFINEMENT = ("DCC_R",)

#: The prefix a catalogue operation uses in its own `disturbs` field
#: for the global fit. Matched as a prefix, so that
#: `global_fit.recalculated.r_free` and any sibling quantity both
#: count.
GLOBAL_FIT_QUANTITY = "global_fit.recalculated"

#: At least this many of the judged metrics must be readable from both
#: reports before a verdict is anything other than PARTIAL.
MIN_JUDGED = 4

#: Reported alongside the judged metrics and never judged on. A change
#: here describes the comparison rather than the model.
ARCHIVE_CONTEXT = ("PDB-resolution", "DataCompleteness", "CCP4version",
                   "density-fitnessVersion", "num-H-reduce")

NOT_JUDGED = "NOT_JUDGED"
#: The package carries no structure factors, so the loop cannot judge
#: anything and nothing was sent. Distinct from a stop that happens
#: after a transfer: the difference is whether unreleased coordinates
#: left the machine.
NOT_RUN_NO_DATA = "NOT_RUN_NO_DATA"
#: The deposition check refused before anything was edited.
BLOCKED = "BLOCKED_BEFORE_EDITING"
#: Some judged metric could not be read from both reports.
PARTIAL = "PARTIAL_COMPARISON"
#: The archive measured no difference. This is not a claim about the
#: model, which may have changed without moving these metrics.
NO_ARCHIVE_CHANGE = "NO_ARCHIVE_CHANGE"

UNCHANGED = "MODEL_UNCHANGED"
#: The loop could not complete. This is not an abstention: nothing was
#: established about the model, and the run is not counted as a
#: completed no-change case.
EXECUTION_FAILED = "EXECUTION_FAILED"
#: Proposals were made and nothing judged them.
UNJUDGED = "NOT_JUDGED_LOCALLY"
#: A caller or a budget stopped the loop before it reached a stop
#: condition of its own.
STOPPED = "STOPPED_BEFORE_A_VERDICT"
#: A local loop that reached a stop of its own with the model changed. No
#: archive judged the change, so this names the state, not a verdict.
CHANGED_NOT_ADJUDICATED = "MODEL_CHANGED_NOT_ADJUDICATED"

#: Blocking findings that are readiness items for the depositor and do
#: not make an edit elsewhere unsafe, so the chain reports them and does
#: not stop on them: of `format.occupancy`, only the zero-occupancy finding
#: (`checks.occupancy.is_zero_occupancy_finding`); a negative occupancy or
#: one above 1 still stops the chain. Atoms at occupancy zero add nothing
#: to the calculated
#: structure factors, so they bear on no edit's evidence; the decision
#: loop holds them fixed (every refinement restrains them and writes them
#: back where they were, and a write that moves one, changes its occupancy
#: or removes it is rolled back), and whether to remove them or model them
#: is the depositor's decision. Every other BLOCKER still stops the chain.
READINESS_BLOCKERS = ("format.occupancy",)


def _is_readiness_item(f: dict) -> bool:
    from .checks import occupancy as _occ
    return (f.get("check") in READINESS_BLOCKERS
            and _occ.is_zero_occupancy_finding(f))


#: How each registered stop reason is reported. A reason absent here
#: is treated as a failure rather than as an abstention, because an
#: unrecognised stop is not evidence that nothing needed doing.
STOP_MEANS = {
    "converged": UNCHANGED,
    "rejected": UNCHANGED,
    "oscillating": UNCHANGED,
    "declined_on_evidence": UNCHANGED,
    "operation_failed": EXECUTION_FAILED,
    # A tool the run needs is absent or fails on a known-good input: the
    # run could not complete, and nothing about the structure is concluded.
    "environment_failed": EXECUTION_FAILED,
    "maps_stale": EXECUTION_FAILED,
    "not_judged": UNJUDGED,
    "caller_stopped": STOPPED,
    # The end of the package's own policy: every route it proposes has
    # run. That is a completed run, and whether the model changed is
    # then the archive's question. A failure on the way is carried by
    # `operations_failed`, which `_with_status` reads separately.
    "routes_exhausted": UNCHANGED,
    "budget": STOPPED,
    # Stopped, not failed: nothing failed to execute and nothing was
    # established about the model. `phases_exhausted` fires when the
    # deciding caller offers an operation that no remaining phase
    # owns, which is a property of the phase table rather than of the
    # structure. `tests/test_orchestrate_phases.py` asserts that no
    # route can reach it. Mapping it to UNCHANGED would claim the model
    # needed nothing, which this stop does not establish.
    "phases_exhausted": STOPPED,
    # Stopped, for the same reason. A refused decision applied
    # nothing, so nothing failed to execute, and a run that ends on
    # one has not measured whether the model needed anything.
    "decision_refused": STOPPED,
}

IMPROVED = "IMPROVED_ON_THE_ARCHIVE"
MIXED = "MIXED_ON_THE_ARCHIVE"
WORSE = "WORSE_ON_THE_ARCHIVE"
#: Every metric that moved is one the selection chose the targets
#: for, so the instrument that picked the work also graded it. That
#: shows that the intended change reaches the intended classification.
#: It does not show that the structure is better, which is the claim
#: `IMPROVED` makes.
IMPROVED_TARGETED_ONLY = "IMPROVED_ON_TARGETED_METRICS_ONLY"

#: The process status each outcome takes. An operational failure does
#: not exit 0, so a caller chaining on the exit code does not record
#: it as a completed run.
EXIT_FOR = {
    EXECUTION_FAILED: 2,
    UNJUDGED: 3,
    STOPPED: 3,
    NOT_JUDGED: 3,
    # Nothing ran and nothing was sent, so this is an incomplete run
    # rather than a failure or a clean result.
    NOT_RUN_NO_DATA: 3,
    BLOCKED: 1,
    WORSE: 1,
    MIXED: 1,
    PARTIAL: 3,
    # Non-zero, because nothing was established about overall
    # improvement and a caller chaining on the exit status should not
    # record a clean result. It sits with the outcomes that establish
    # nothing rather than with the ones that report a bad result.
    IMPROVED_TARGETED_ONLY: 3,
    UNCHANGED: 0,
    # A local run that reached a stop of its own with the model changed:
    # the stop's status, a completed run, as `loop_status` returns it. It
    # names the state, and no archive judged the change.
    CHANGED_NOT_ADJUDICATED: 0,
    NO_ARCHIVE_CHANGE: 0,
    IMPROVED: 0,
}


#: The process status each execution state takes. Read by
#: `_with_status`, which both the end-to-end chain and `loop_status`
#: report through, so one table decides the exit status of a loop run on
#: either route. `completed_with_failures` is a run that reached its end
#: and carried on past an operation that raised: incomplete, `3`, and not
#: a failure to run, `2`.
EXIT_FOR_EXECUTION = {"failed": 2, "unknown": 2, "stopped": 3,
                      "unjudged": 3, "completed_with_failures": 3}


def loop_fields(summary: dict) -> dict:
    """The fields of a driver run's summary its status is read from.

    One selection for both routes. The end-to-end chain carries these in
    `local_loop` and `loop_status` reads them for `--improve`, so the two
    cannot read different fields of one run.

    A site declined and a route closed are not failures, and they are
    carried beside `operations_failed` so that a reader of `local_loop`
    can tell the three apart without the run record. So are the kept
    cycles judged without the bar on R-free against the run's input, and
    the nucleic acid the standard-geometry count does not gate. Each list
    is present on every run, empty where there was nothing to list.
    """
    summary = summary or {}
    return {"ran": True,
            "stop_reason": summary.get("stop_reason"),
            "stop_detail": summary.get("stop_detail"),
            "cycles_run": summary.get("cycles_run", 0),
            "cycles_accepted": summary.get("cycles_accepted", 0),
            "model_changed": bool(summary.get("model_changed")),
            "operations_failed": list(
                summary.get("operations_failed") or []),
            "sites_declined": list(summary.get("sites_declined") or []),
            "routes_closed": list(summary.get("routes_closed") or []),
            "r_free_bar_not_applied_on_kept_cycles": list(
                summary.get("r_free_bar_not_applied_on_kept_cycles")
                or []),
            # The bar on R-free against the run's input the loop applied,
            # as the run record carries it.
            "r_free_max_rise": summary.get("r_free_max_rise"),
            # The test set the loop read the reflection file with, as the
            # run record carries it.
            "free_set": summary.get("free_set"),
            "standard_geometry_not_gated": summary.get(
                "standard_geometry_not_gated")}


def loop_status(summary: dict) -> dict:
    """Execution state and exit status of a local loop run alone.

    `--improve` runs the loop with no archive at either end, so the
    outcome its status is taken from is what its stop reason means
    (`STOP_MEANS`, with an unregistered reason read as a failure),
    returned as `stop_means`. That is the chain's verdict only where the
    model did not change; for a changed model it is the stop's meaning
    and not a judgement of the model. The execution state and the exit
    status come from `_with_status`, the function the end-to-end chain
    reports through, so the same stop reason and the same list of failed
    operations give the same exit status on both routes.

    Where the model changed and the stop reason means `UNCHANGED`, the
    returned `stop_means` is `CHANGED_NOT_ADJUDICATED` and `model_changed`
    says so: a status that read MODEL_UNCHANGED for a changed model would
    be read as a verdict on it. The exit status is the stop's, as before.
    """
    loop = loop_fields(summary)
    means = STOP_MEANS.get(loop["stop_reason"], EXECUTION_FAILED)
    st = _with_status({"local_loop": loop, "verdict": means})
    shown = (CHANGED_NOT_ADJUDICATED
             if loop["model_changed"] and means == UNCHANGED else means)
    return {"stop_means": shown, "model_changed": loop["model_changed"],
            **{k: st.get(k) for k in ("execution", "execution_why", "exit",
                                      "exit_why", "local_stop_reason")}}


def _unchanged_why(loop: dict) -> str:
    """Why a run that changed nothing is reported as it is.

    "None was attempted" is said only of a run in which no cycle ran. A
    run that carried on past an operation that raised is not a completed
    no-change run, and the sentence says so.
    """
    n = int((loop or {}).get("cycles_run") or 0)
    failed = (loop or {}).get("operations_failed") or []
    head = ("the loop ran to a registered stop condition and changed "
            "nothing")
    head += (f", and {len(failed)} operation(s) raised on the way, so this "
             f"is NOT a completed no-change run and must not be counted "
             f"as one" if failed else ", which is a completed run")
    tail = ("none was attempted." if n == 0 else
            f"{n} cycle(s) ran and none was kept.")
    return (f"{head}. The archive's verdict on the input stands as the "
            f"only one, and it is NOT evidence that an improvement was "
            f"achieved: {tail}")


def _digest(path) -> str:
    """SHA-256 of a file's bytes, for binding a model to a verdict.

    A verdict is about a specific set of coordinates, and a file name
    does not identify them: a field that resolves to the wrong path
    would yield a verdict about a different model. The digest travels
    with the verdict so a reader can confirm which bytes were judged.
    """
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _with_status(out: dict) -> dict:
    """Carry execution, coordinate change, adjudication and reports as
    separate fields, with the process status the verdict takes.

    "Did it run", "did the model change", "did anything judge it" and
    "were reports obtained" are four questions with four answers. Kept
    apart, a failed run cannot be read as a completed no-change run.
    """
    loop = out.get("local_loop", {}) or {}
    v = out.get("verdict")

    # Execution is derived from the local stop reason, not from the
    # verdict. Once one edit has been accepted, a later
    # `operation_failed`, `maps_stale`, `budget` or `not_judged` still
    # leaves an archive comparison to report, and an improvement on
    # the archive can be a true observation about the last saved
    # coordinates while the protocol did not finish. The driver
    # reaches `maps_stale` after accepting coordinates whenever the
    # maps cannot be recomputed, so this is an ordinary event.
    #
    # The comparison is kept in `verdict`. Whether the run completed
    # is answered by `execution`.
    _stop = loop.get("stop_reason")
    _meaning = STOP_MEANS.get(_stop) if _stop else None
    if not loop.get("ran"):
        out["execution"] = "not started"
    elif _stop is None:
        # The loop ran and named no stop reason, so whether it
        # completed is unknown.
        out["execution"] = "unknown"
        out["execution_why"] = (
            "the loop ran and recorded no stop reason, so whether it "
            "completed is unestablished")
    elif _meaning is None:
        out["execution"] = "failed"
        out["execution_why"] = (
            f"the loop stopped on {_stop!r}, which is not a registered "
            f"stop condition, so it is treated as a failure")
    elif _meaning == EXECUTION_FAILED:
        out["execution"] = "failed"
        out["execution_why"] = (
            f"the loop stopped on {_stop!r} after "
            f"{loop.get('cycles_accepted', 0)} accepted edit(s), so the "
            f"run did not complete whatever the archive then reported")
    elif _meaning in (STOPPED, UNJUDGED):
        out["execution"] = "stopped" if _meaning == STOPPED else "unjudged"
        out["execution_why"] = (
            f"the loop stopped on {_stop!r}, which carries its own "
            f"registered interpretation")
    else:
        out["execution"] = "completed"
    # A run that changed nothing while an R-free it needed went
    # unmeasured did not establish that nothing was worth changing:
    # the routes that need the measurement could not be judged.
    _unmeasured = loop.get("r_free_not_measured") or []
    if (out["execution"] == "completed" and not loop.get("model_changed")
            and _unmeasured):
        out["execution"] = "unjudged"
        out["execution_why"] = (
            "the model is unchanged, but R-free was not measured for "
            + ", ".join(str(u.get("model")) for u in _unmeasured
                        if isinstance(u, dict))
            + ", so the routes that need it could not be judged; "
            "supplying what the record names (for example a "
            "restraint dictionary) lets them run")
    # A run that carried on past an operation that raised did not
    # complete cleanly, whatever it then stopped on: the stop reason
    # describes the last route, and the failure an earlier one.
    _failed = list(loop.get("operations_failed") or [])
    if _failed:
        _named = "; ".join(
            f"cycle {f.get('iteration')} {f.get('operation_id')} raised "
            f"{f.get('raised')}"
            + (f" ({str(f.get('reason'))[:200]})" if f.get("reason") else "")
            for f in _failed[:5]) + (
            f"; and {len(_failed) - 5} more" if len(_failed) > 5 else "")
        if out["execution"] == "completed":
            out["execution"] = "completed_with_failures"
            out["execution_why"] = (
                f"the loop stopped on {_stop!r} and had carried on past "
                f"{len(_failed)} operation(s) that raised, so the run is "
                f"not a completed run: {_named}")
        else:
            out["execution_why"] = (
                (out.get("execution_why") or "")
                + f". {len(_failed)} operation(s) also raised on the way: "
                + _named)
    out["local_stop_reason"] = _stop
    out["coordinates_changed"] = bool(loop.get("model_changed"))
    out["adjudicated"] = (
        "the archive" if out.get("archive")
        else "locally only" if loop.get("cycles_accepted")
        else "nothing judged a change" if v == UNJUDGED
        else "no change to adjudicate")
    out["reports_obtained"] = out.get("fetches_performed", 0)
    # The status combines the verdict and the execution state, so that
    # a caller chained to it does not proceed on exit 0 when the run
    # did not complete. An improvement on the archive with
    # `execution: failed` is a real observation and an incomplete
    # experiment at the same time, and the exit code answers the
    # second question.
    #
    # `max` is not used, because the statuses are kinds and not
    # severities: `2` is could-not-run and `3` is incomplete. A failure
    # dominates. Otherwise the execution status applies where the
    # verdict alone would have exited 0.
    _by_verdict = EXIT_FOR.get(v, 1)
    _by_execution = EXIT_FOR_EXECUTION.get(out["execution"], 0)
    if _by_execution == 2:
        out["exit"] = 2
    elif _by_verdict == 0 and _by_execution:
        out["exit"] = _by_execution
    else:
        out["exit"] = _by_verdict
    if _by_execution and _by_execution != _by_verdict:
        out["exit_why"] = (
            f"the comparison verdict {v} maps to {_by_verdict}, and the "
            f"run's execution status {out['execution']!r} maps to "
            f"{_by_execution}. The worse of the two is reported, so a "
            f"caller chained to the status cannot proceed on an "
            f"improvement that an incomplete run produced.")
    out["what_these_fields_are"] = (
        "execution, coordinates_changed, adjudicated and "
        "reports_obtained answer four different questions. A run can "
        "complete without changing anything, change something nothing "
        "judged, or fail before either.")
    return out


class ChainRefused(RuntimeError):
    """The chain was not run, and the reason is in the message."""


def _identify_before_the_baseline(model: str, out_dir, named: dict,
                                  withhold: str = "",
                                  read_elsewhere: dict | None = None) -> dict:
    """Every component identified, recoded only on an exact match.

    Delegates to `ligand.identify.identify_and_recode`. Never raises: a
    failure is returned as `ran: False` with the reason, and the chain
    proceeds on `model` as given. `named` maps `chain/seqid` to the code
    the user states. `read_elsewhere` maps `chain/seqid` to the reason a
    component is left to another step, such as a name the user gave it
    that was not applied; such a component is not searched or recoded.
    """
    from .ligand import identify as _ident
    try:
        got = _ident.identify_and_recode(
            str(model), str(out_dir), supplied=named or None,
            withhold=withhold, read_elsewhere=read_elsewhere or None)
    except Exception as exc:                                  # noqa: BLE001
        return {"ran": False, "model": str(model),
                "working_model": str(model), "written": None,
                "identity_named_by_the_user": dict(named or {}),
                "why": (f"identification raised, so no component was "
                        f"read or recoded and the model is used as "
                        f"supplied: {type(exc).__name__}: {exc}")}
    got["identity_named_by_the_user"] = dict(named or {})
    if withhold:
        got["not_written_because"] = withhold
    return got


def _recode_by_name_before_the_baseline(model: str, out_dir, names: dict,
                                        withhold: str = "") -> dict:
    """Every named component resolved, recoded only on an exact match.

    Delegates to `ligand.by_name.run` under its exact rule and its
    hand-owed rule (`by_name.HAND_OWED_RULE`): a component that is the
    named one but for an inverted hand at declared centres is recoded, and
    the loop's hand correction rebuilds those centres. Never raises:
    a failure is returned as `ran: False` with the reason, and the chain
    proceeds on `model` as given.
    """
    from .ligand import by_name as _bn
    try:
        got = _bn.run(str(model), dict(names or {}), str(out_dir),
                      exact_only=True, withhold=withhold, hand_owed=True)
    except Exception as exc:                                  # noqa: BLE001
        return {"ran": False, "model": str(model),
                "working_model": str(model), "written": None,
                "components": [], "recoded": [],
                "names": dict(names or {}),
                "why": (f"resolution by name raised, so no name was applied "
                        f"and the model is used as supplied: "
                        f"{type(exc).__name__}: {exc}")}
    if withhold:
        got["not_written_because"] = withhold
    return got


#: The deposition-check findings that say a component's code does not
#: describe its modelled atoms. Only these can be cleared by naming the
#: component; any other blocker at a named component stops the chain.
LIGAND_CODE_CHECKS = ("ligand.atom_names", "ligand.component_known",
                      "ligand.placeholder_code")


def _blockers_at_named_components(findings: list, model: str,
                                  names: dict) -> dict:
    """Whether every BLOCKER is a ligand-code finding about a named
    component (`LIGAND_CODE_CHECKS`).

    A ligand finding names its instance by the key the inventory prints
    (`inventory.Instance.key`, "A/AMP301") at the start of its summary.
    The keys of the components named by name are read from the model's
    own inventory, so the match is exact and no key is parsed. Returns
    `{"all": bool, "at_named": [...], "elsewhere": [...]}`, each finding
    as "check: summary".
    """
    import gemmi
    from .ligand import by_name as _bn
    from .ligand import inventory as _inv
    wanted = set()
    for k in names or {}:
        try:
            wanted.add(_bn.where_key(k))
        except ValueError:
            continue
    st = gemmi.read_structure(str(model))
    keys = [i.key for i in _inv.inventory(st)
            if f"{i.chain}/{i.seqid}" in wanted]
    at, elsewhere = [], []
    for f in findings or []:
        if str(f.get("severity", "")).upper() != "BLOCKER":
            continue
        line = f"{f.get('check')}: {f.get('summary')}"
        if (str(f.get("check", "")) in LIGAND_CODE_CHECKS
                and any(str(f.get("summary", "")).startswith(k + ":")
                        for k in keys)):
            at.append(line)
        else:
            elsewhere.append(line)
    return {"all": bool(at) and not elsewhere, "at_named": at,
            "elsewhere": elsewhere}


def _by_name_step(got: dict) -> str:
    """The one-line step for the names, from their record."""
    if not got.get("ran"):
        return ("identify by name: COULD NOT RUN, the model is used as "
                "supplied: " + str(got.get("why"))[:240])
    rows = got.get("components") or []
    asked = [r for r in rows if r.get("for_the_depositor")]
    counts: dict = {}
    for r in rows:
        counts[r.get("outcome")] = counts.get(r.get("outcome"), 0) + 1
    return (f"identify by name: {len(rows)} named ("
            + ", ".join(f"{v} {k}" for k, v in sorted(counts.items()))
            + f"), {len(got.get('recoded') or [])} recoded before the "
              f"baseline"
            + "".join(f", {r['where']} {r['from']} -> {r['to']}"
                      + (f" (hand owed at {', '.join(r['hand_owed'])})"
                         if r.get("hand_owed") else "")
                      for r in got.get("recoded") or [])
            + (f"; {len(asked)} put to the depositor" if asked else ""))


def _identification_step(ident: dict) -> str:
    """The one-line step for the identification, from its record."""
    if not ident.get("ran"):
        return ("identify: COULD NOT RUN, the model is used as supplied: "
                + str(ident.get("why"))[:240])
    rows = ident.get("components") or []
    warranted = [r for r in rows if r.get("recode_warranted_to")]
    mismatch = [r for r in rows if r.get("for_the_depositor")]
    line = (f"identify: {len(rows)} component(s) read, "
            f"{len(ident.get('recoded') or [])} recoded before the baseline"
            + "".join(f", {r['where']} {r['from']} -> {r['to']}"
                      for r in ident.get("recoded") or []))
    if len(warranted) > len(ident.get("recoded") or []):
        line += (f"; {len(warranted) - len(ident.get('recoded') or [])} "
                 f"warranted and not written")
    if mismatch:
        line += (f"; {len(mismatch)} named identit(ies) the model does not "
                 f"match, put to the depositor")
    return line


def _entry(xml_path: str) -> dict:
    """Every Entry attribute, so a field with no consumer is still visible.

    Reads the whole attribute dict rather than a chosen list, so a
    quantity no caller has asked for yet is available beside the ones
    in use. `DCC_R`, the service's own recalculation, is read this way
    next to the header value. `_rows` and `_clashes` are added: the
    counts of `ModelledSubgroup` and `clash` elements.
    """
    root = ET.parse(xml_path).getroot()
    e = root.find(".//Entry")
    if e is None:
        raise ChainRefused(
            f"{xml_path} carries no Entry element, so it is not a wwPDB "
            f"validation report and nothing can be read from it")
    out = dict(e.attrib)
    out["_rows"] = str(len(root.findall(".//ModelledSubgroup")))
    out["_clashes"] = str(len(root.findall(".//clash")))
    return out


def _num(v):
    """A finite float, or None.

    `NaN` satisfies no comparison, and `inf` would compare as the
    largest possible change. Neither is a measurement, so both return
    None and the metric is reported as unreadable.
    """
    import math
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(f):
        return None
    return f


def _declared_delta(a: float, b: float, dp):
    """`(a, b, b - a)` at the precision the field is reported to.

    The one place the arithmetic of a movement is done, so the scored
    metrics and the comparability test cannot diverge. Both values and
    the difference are rounded, because rounding only the inputs leaves
    `0.2520 - 0.2500` at `0.0020000000000000018`, which exceeds an
    inclusive tolerance of `0.0020` by `1.7e-18`. The same binary
    residue puts `1.85 - 1.80` above a declared 0.05 Angstrom.

    ON NOTHING: `dp` of `None` means no precision is declared for the
    field, and the raw difference is returned unrounded.
    `tests/test_archive_comparison_boundaries.py` requires a declared
    precision for every judged metric and every comparability field,
    so no field reaches this branch by omission.
    """
    if dp is None:
        return a, b, b - a
    a, b = round(a, dp), round(b, dp)
    return a, b, round(b - a, dp)


def _outside_its_domain(key: str, value, domains: dict):
    """The reason `value` is not a measurement of `key`, or `None`.

    A value can be finite, parse cleanly and still be impossible: an R
    factor below 0 or above 1, a percentage outside 0 to 100. Such a
    value satisfies every comparison. `_num` catches `NaN` and `inf`;
    this catches the finite impossibilities.

    ON NOTHING: a key with no declared domain returns a string saying
    so rather than `None`, because "nothing to check" and "checked and
    inside" are different states. A caller therefore lists the field
    as unreadable with that reason. A `value` of `None` is an absence
    and returns `None`.
    """
    if value is None:
        return None
    dom = domains.get(key)
    if dom is None:
        return f"no domain is declared for {key}, so it is unconstrained"
    lo, hi = dom
    if lo is not None and value < lo:
        return (f"{value:g} is below the declared minimum {lo:g}, so it "
                f"is not a possible value of {key}")
    if hi is not None and value > hi:
        return (f"{value:g} is above the declared maximum {hi:g}, so it "
                f"is not a possible value of {key}")
    return None


def _comparability(before: dict, after: dict) -> dict:
    """Whether the two reports describe the same experiment: three states.

    `COMPARABLE` and `NOT_COMPARABLE` are measurements.
    `COMPARABILITY_UNESTABLISHED` is an absence: a report that does not
    carry `PDB-resolution` says nothing about whether the resolution
    moved, so the two reports have not been shown to be a pair.

    Each field is checked against its declared domain and then
    compared at its declared precision, from `_declared_delta`. A value
    outside its domain cannot establish comparability, even where it
    sits within tolerance of the other report's value.

    The data identity is then read from `report_issues.same_data`, the
    definition the issue comparison reads, so the two comparisons give
    one answer on whether the reports were computed against one set of
    reflections. A value computed from the reflections that differs
    makes the pair `NOT_COMPARABLE`, and a pair on which no such value
    was read from both is `COMPARABILITY_UNESTABLISHED`. The result is
    returned as `data_identity`.

    ON NOTHING: two empty reports give `COMPARABILITY_UNESTABLISHED`
    with every declared field listed as missing from both, and the data
    identity as untested, which is not a pass. An empty `COMPARABILITY`
    table gives the same state, because nothing was compared.
    """
    from .diagnose import report_issues as _ri
    fields, unestablished, incomparable = {}, [], []
    for key, tol in sorted(COMPARABILITY.items()):
        dp = COMPARABILITY_DECIMALS.get(key)
        a_raw, b_raw = _num(before.get(key)), _num(after.get(key))
        row = {"field": key, "before": a_raw, "after": b_raw,
               "tolerance": tol, "decimals": dp,
               "domain": COMPARABILITY_DOMAIN.get(key)}
        absent = [n for n, v in (("the first report", a_raw),
                                 ("the second report", b_raw))
                  if v is None]
        bad = [w for w in (_outside_its_domain(key, a_raw,
                                               COMPARABILITY_DOMAIN),
                           _outside_its_domain(key, b_raw,
                                               COMPARABILITY_DOMAIN))
               if w]
        if absent:
            row["state"] = COMPARABILITY_UNESTABLISHED
            row["why"] = (
                f"{key} could not be read from {' and '.join(absent)}, "
                f"so whether the two reports describe the same "
                f"experiment is unestablished. An absent field is not "
                f"evidence that it did not move")
            unestablished.append(row)
        elif bad:
            row["state"] = COMPARABILITY_UNESTABLISHED
            row["why"] = ("; ".join(bad) + ", so comparability cannot be "
                          "established from it")
            unestablished.append(row)
        else:
            a, b, delta = _declared_delta(a_raw, b_raw, dp)
            row.update({"before": a, "after": b, "delta": delta,
                        "tolerance_at_declared_precision":
                            round(tol, dp) if dp is not None else tol})
            if abs(delta) > row["tolerance_at_declared_precision"]:
                row["state"] = NOT_COMPARABLE
                row["why"] = (
                    f"{key} moved {delta:g} at {dp} decimal place(s), "
                    f"past the declared tolerance of "
                    f"{row['tolerance_at_declared_precision']:g}, so the "
                    f"two reports are measurements of different "
                    f"experiments")
                incomparable.append(row)
            else:
                row["state"] = COMPARABLE
                row["why"] = (
                    f"{key} moved {delta:g} at {dp} decimal place(s), "
                    f"within the declared tolerance of "
                    f"{row['tolerance_at_declared_precision']:g}")
        fields[key] = row

    # The same reflections, from the one definition both comparisons
    # read. A member that differs is a measurement of another data set.
    data = _ri.same_data(before, after)
    for k, (vb, va) in data["differ"].items():
        incomparable.append({
            "field": k, "before": vb, "after": va,
            "state": NOT_COMPARABLE,
            "why": (f"{k} {vb} against {va}: the two reports were "
                    f"computed against different reflection data")})
    if data["state"] == _ri.DATA_UNESTABLISHED:
        unestablished.append({
            "field": "data identity", "before": None, "after": None,
            "state": COMPARABILITY_UNESTABLISHED, "why": data["why"]})

    if incomparable:
        state = NOT_COMPARABLE
    elif unestablished:
        state = COMPARABILITY_UNESTABLISHED
    elif not fields:
        # With no declared field nothing was compared, so the state is
        # unestablished rather than comparable.
        state = COMPARABILITY_UNESTABLISHED
    else:
        state = COMPARABLE
    return {
        "state": state,
        "fields": fields,
        "declared": sorted(COMPARABILITY),
        "incomparable": incomparable,
        "unestablished": unestablished,
        "compared_at_declared_precision": True,
        "why": ("; ".join(r["why"] for r in incomparable) if incomparable
                else "; ".join(r["why"] for r in unestablished)
                if unestablished
                else "; ".join(fields[k]["why"] for k in sorted(fields))
                if fields
                else "no comparability field is declared, so nothing "
                     "about the two experiments was tested"),
        "data_identity": data,
        "what_this_does_not_establish": (
            "that the two reports share the same observations or "
            "free-set membership. It tests the declared field(s) and the "
            "values the reports compute from the reflections, and equal "
            "values are consistent with one data set without proving "
            "it."),
    }


#: The three states of a supplied report's binding to the input model.
#: Header R values agree: consistent with the coordinates, which
#: they do not identify. `coordinates_verified` stays False.
BASELINE_BOUND = "compatible"
BASELINE_NOT_BOUND = "not_bound"
BASELINE_UNESTABLISHED = "unestablished"

#: Each R value a report states, the attribute of `gemmi`'s refinement
#: record holding the model's own value, and the mmCIF item it is read
#: from. The service copies the report's values from the model.
BASELINE_R = (("PDB-R", "r_work", "_refine.ls_R_factor_R_work"),
              ("PDB-Rfree", "r_free", "_refine.ls_R_factor_R_free"))


def baseline_binding(entry: dict, model: str) -> dict:
    """Whether a report the caller supplies was computed from `model`.

    The service copies `PDB-R` and `PDB-Rfree` from the model's own
    refinement record, `_refine.ls_R_factor_R_work` and
    `_refine.ls_R_factor_R_free` in mmCIF or REMARK 3 in PDB format, so
    a report computed from these coordinates states the R values the
    model states. Each pair is compared at the decimals the report
    prints. Three states:

      `compatible`     at least one pair was read from both, and every
                       pair read agrees; the coordinates are not
                       thereby verified (`coordinates_verified` False)
      `not_bound`      a pair read from both disagrees, so the report
                       was computed from other coordinates
      `unestablished`  no pair was read from both

    Agreement is consistent with these coordinates and does not
    identify them: a model edited without its refinement record being
    rewritten still states the R values of the model before the edit.

    ON NOTHING: a model with no refinement record, a model carrying
    several with none marked as X-ray, a model that cannot be read and a
    report stating no R value are each `unestablished`, with the reason,
    which is not a pass.
    """
    import math
    ref, model_why = None, ""
    try:
        import gemmi
        refs = list(gemmi.read_structure(str(model)).meta.refinement)
        xray = [r for r in refs if "X-RAY" in (r.id or "").upper()]
        use = xray if len(xray) == 1 else refs if len(refs) == 1 else []
        if use:
            ref = use[0]
        elif refs:
            model_why = (f"the model carries {len(refs)} refinement "
                         f"records and which one the report read is not "
                         f"determined")
        else:
            model_why = "the model carries no refinement record"
    except Exception as exc:                                  # noqa: BLE001
        model_why = (f"the model could not be read for its refinement "
                     f"record: {type(exc).__name__}: {exc}")
    rows, differ = [], []
    for field, attr, item in BASELINE_R:
        raw = entry.get(field)
        rep = _num(raw)
        mod = getattr(ref, attr, None) if ref is not None else None
        if mod is not None and not math.isfinite(mod):
            mod = None
        row = {"report_field": field, "model_item": item,
               "report": raw, "model": mod}
        if rep is None or mod is None:
            row["state"] = "not read"
            row["why"] = "; ".join(
                w for w in (
                    f"the report states no {field}" if rep is None else "",
                    (model_why or f"the model states no {item}")
                    if mod is None else "") if w)
        else:
            s = str(raw).strip()
            dp = len(s.split(".", 1)[1]) if "." in s else 0
            row["decimals"] = dp
            row["state"] = ("agrees" if round(mod, dp) == round(rep, dp)
                            else "differs")
            if row["state"] == "differs":
                differ.append(row)
        rows.append(row)
    read = [r for r in rows if r["state"] != "not read"]
    if differ:
        state = BASELINE_NOT_BOUND
        why = ("; ".join(f"the report states {r['report_field']} "
                         f"{r['report']} and the model states "
                         f"{r['model_item']} {r['model']:g}"
                         for r in differ)
               + ", so the report was computed from other coordinates")
    elif read:
        state = BASELINE_BOUND
        why = ("; ".join(f"{r['report_field']} {r['report']} agrees with "
                         f"the model's {r['model_item']} at "
                         f"{r['decimals']} decimal place(s)" for r in read))
    else:
        state = BASELINE_UNESTABLISHED
        why = ("no R value was read from both the report and the model ("
               + "; ".join(r["why"] for r in rows) + ")")
    return {"state": state, "pairs": rows, "why": why,
            # Equal header values cannot verify which coordinates a
            # report was computed from; only a report requested for
            # these files, with their digests, does.
            "coordinates_verified": False,
            "what_this_does_not_establish": (
                "that the report was computed from these coordinates. "
                "Equal R values are consistent with them, and a model "
                "whose refinement record was not rewritten after an edit "
                "states the values of the model before it.")}


def _tolerance_for(key: str, before: dict, declared: float, dp):
    """The declared floor, capped so it cannot hide one whole member.

    Four of the six judged metrics are counts normalised by model
    size, and the declared floor is in absolute units. One rotamer
    outlier is `100/N` percentage points, so a 0.10-point floor sits
    well below one residue on a 269-residue model and covers three
    residues on a 3000-residue one. An uncapped floor would admit more
    real members the larger the structure, and two cases judged by it
    would not be comparable with each other.

    The rule, declared in `ARCHIVE_TOLERANCE_MEMBERS` before any
    comparison: the bar is the declared absolute floor, reduced to one
    reported step below one member wherever the floor is wide enough
    to hide one, and clamped at zero. It is never looser than the
    declared floor, and a movement of one member crosses it at any
    model size.

    Returns `(bar, provenance)`. The provenance travels on the
    metric's row and names which bar was applied to the case.

    ON NOTHING: where the denominator is absent, zero or unreadable,
    the declared absolute floor is returned and the reason is named in
    the provenance.
    """
    out = {"declared_absolute": declared,
           "member_unit": ARCHIVE_TOLERANCE_MEMBERS.get(key),
           "used": declared,
           "from": "the declared absolute floor"}
    n = ARCHIVE_TOLERANCE_MEMBERS.get(key)
    if n is None:
        out["why"] = ("this metric is continuous, so it has no member "
                      "unit and the declared absolute floor is its "
                      "only bar")
        return declared, out

    field = MEMBER_DENOMINATOR[key]
    count = _num(before.get(field))
    out["denominator_field"] = field
    out["denominator"] = count
    if count is None or count < 1:
        out["why"] = (
            f"the first report carries no usable {field} count, so one "
            f"member cannot be measured here and the declared absolute "
            f"floor stands alone")
        return declared, out

    if field == "_clashes":
        # One clash is priced from the report's own two numbers. A
        # clashscore is clashes per 1000 atoms and the report carries
        # no atom count, so the quantum is the score divided by the
        # clashes behind it.
        value = _num(before.get(key))
        out["clashscore_in_the_first_report"] = value
        if value is None or value <= 0:
            out["why"] = (
                "clashscore is zero or unreadable in the first report, "
                "so one clash cannot be priced from it and the declared "
                "absolute floor stands alone")
            return declared, out
        quantum = value / count
        out["denominator_is"] = "clashes counted in the first report"
    else:
        quantum = 100.0 / count
        out["denominator_is"] = (
            "ModelledSubgroup elements in the first report, which is "
            "every modelled residue and ligand and therefore an UPPER "
            "bound on this metric's own denominator. The cap is a lower "
            "bound on one member of it, which errs toward counting a "
            "movement rather than toward hiding one")
    out["one_member_is"] = round(quantum, 6)

    # The declared member count `n` enters the arithmetic here, so a
    # change to the declaration changes the bar.
    if dp is None:
        cap = n * quantum
    else:
        step = 10.0 ** (-dp)
        cap = max(0.0, round(round(n * quantum, dp) - step, dp))
    out["cap_so_one_member_cannot_hide"] = cap
    if cap < declared:
        out["used"] = cap
        out["from"] = (
            f"one member of this report's own denominator ({field}="
            f"{count:g})")
        out["why"] = (
            f"the declared floor of {declared:g} is wide enough to hide "
            f"{declared / quantum:.1f} member(s) of {count:g}, so the "
            f"bar is reduced to {cap:g}, one reported step below "
            f"{n} member(s)")
        return cap, out
    out["why"] = (
        f"the declared floor of {declared:g} is already narrower than "
        f"one member ({quantum:.4g}), so nothing real can sit inside it "
        f"and it stands")
    return declared, out


def _optimises_the_global_fit(operation_ids) -> dict:
    """Which of these catalogue operations declare the global fit.

    Read from the catalogue's `disturbs` field rather than from a list
    here, so an operation that starts or stops refining against the
    data changes this answer.

    An id the catalogue does not carry is reported as unresolved and
    counted with the ones that do optimise: an operation that cannot
    be looked up has not been shown to leave R-work alone. An
    operation whose `disturbs` is empty is unresolved as well. The
    catalogue treats an empty field as undeclared rather than as
    "disturbs nothing", and operations in that state include
    `refine.carry`, which writes coordinates.

    ON NOTHING: an empty id list returns empty lists, which is a
    measurement ("this run kept no operation"). `None` is the absence,
    and `primary_endpoints` handles it.
    """
    try:
        from .orchestrate import catalogue as _cat
        disturbs = {op.id: op.disturbs for op in _cat.OPERATIONS}
    except Exception as exc:                       # pragma: no cover
        return {"named": sorted(set(operation_ids)), "unresolved": [],
                "catalogue_read": False,
                "why": (f"the operation catalogue could not be read "
                        f"({type(exc).__name__}: {exc}), so no operation "
                        f"could be shown to leave the global fit alone")}
    named, unresolved = [], []
    for op in sorted(set(operation_ids)):
        d = disturbs.get(op)
        # The test is for a falsy value, not for `None` alone. An
        # operation in the catalogue whose `disturbs` is empty is
        # undeclared, which is a different state from declaring that
        # it disturbs nothing.
        if not d:
            unresolved.append(op)
        elif any(q.startswith(GLOBAL_FIT_QUANTITY) for q in d):
            named.append(op)
    return {"named": named, "unresolved": unresolved,
            "catalogue_read": True,
            "why": (f"{len(named)} of {len(set(operation_ids))} applied "
                    f"operation(s) declare {GLOBAL_FIT_QUANTITY} in the "
                    f"catalogue's own `disturbs` field"
                    + (f"; {len(unresolved)} could not be resolved and "
                       f"are counted with them" if unresolved else ""))}


#: What the archive's recalculated R-free is, stated wherever an endpoint
#: is explained.
_NOT_BLIND = ("The archive recalculates R-free on the same free reflections "
              "the loop uses to keep or refuse a change, so DCC_Rfree is an "
              "external cross-check and not a blind test.")


def primary_endpoints(applied_operations=None) -> dict:
    """Which held-out metrics may carry a claim of improvement on this run.

    Two axes decide it, and only the first is a constant.
    `SELECTED_FROM_FIRST_REPORT` says what the selection targets and is
    a property of the policy's source. What an applied operation
    optimises depends on what ran: `DCC_R` is the service's
    recalculation of R-work, which a reciprocal-space refinement
    minimises, so a kept refinement makes it an optimised quantity
    whether or not the selection read it.

    `applied_operations` is the catalogue ids the run applied and
    kept. `None` means not stated, which is different from none kept.
    An unstated provenance is no evidence that nothing optimised the
    metric, so `DCC_R` is dropped in that case too, and the reason
    says which of the two cases applied.

    ON NOTHING: an empty list means the run kept no operation, so
    nothing optimised either endpoint and both are primary. That is a
    measurement. `None` is the absence and returns the narrowed set.
    """
    held_out = tuple(PRIMARY_METRICS)
    if applied_operations is None:
        kept = tuple(m for m in held_out if m not in FITTED_BY_REFINEMENT)
        return {"metrics": kept,
                "held_out_of_the_selection": held_out,
                "dropped": [m for m in held_out if m not in kept],
                "applied_operations": None,
                "optimised_by": None,
                "why": (
                    "the operations this run applied were not stated, so "
                    "nothing establishes that no refinement ran. DCC_R is "
                    "the archive's recalculation of R-work, which a "
                    "reciprocal-space refinement minimises, so it is not "
                    "treated as held out here. DCC_Rfree is: REFMAC "
                    "withholds the free set from the target function. "
                    + _NOT_BLIND)}
    seen = _optimises_the_global_fit(applied_operations)
    fitted = bool(seen["named"] or seen["unresolved"])
    kept = tuple(m for m in held_out
                 if not (fitted and m in FITTED_BY_REFINEMENT))
    return {"metrics": kept,
            "held_out_of_the_selection": held_out,
            "dropped": [m for m in held_out if m not in kept],
            "applied_operations": sorted(set(applied_operations)),
            "optimised_by": seen,
            "why": (
                ("an applied operation refines against the data, so DCC_R "
                 "is a fitted quantity on this run and cannot carry the "
                 "comparison. DCC_Rfree can: REFMAC withholds the free "
                 "set from the target function. " + _NOT_BLIND + " "
                 + seen["why"])
                if fitted else
                ("no applied operation declares the global fit, so both "
                 "held-out metrics are outside what this run optimised. "
                 + _NOT_BLIND + " " + seen["why"]))}


def _applied_operations(loop: dict) -> dict:
    """The catalogue ids this run applied and kept, read from its own log.

    Returns `{"ids": [...] or None, "why": ...}`. `None` means not
    stated, which `primary_endpoints` treats as "a refinement may have
    run" rather than as "none did".

    The log can carry rows from earlier runs in the same directory, so
    rows are filtered by this run's own `run_id`. A row that cannot be
    read, or a kept row whose operation cannot be named, makes the
    whole set unstated: a partial list would read as a complete one
    and would keep R-work as an endpoint on a run that refined.

    ON NOTHING: a loop that kept no cycle returns an empty list, which
    is a measurement. A missing or unreadable log returns `None`.
    """
    import json as _json
    loop = loop or {}
    path = loop.get("decision_log")
    run_id = loop.get("run_id")
    if not path:
        return {"ids": None,
                "why": "the loop reported no decision log to read"}
    try:
        text = pathlib.Path(path).read_text()
    except OSError as exc:
        return {"ids": None,
                "why": f"the decision log could not be read: {exc}"}
    ids, unreadable = [], 0
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            row = _json.loads(line)
        except ValueError:
            unreadable += 1
            continue
        if run_id and row.get("run_id") != run_id:
            continue
        if not row.get("kept"):
            continue
        op = (row.get("decision") or {}).get("operation_id")
        if op:
            ids.append(op)
        else:
            unreadable += 1
    if unreadable:
        return {"ids": None,
                "why": (f"{unreadable} row(s) of the decision log could "
                        f"not be read, so the applied set is not "
                        f"established")}
    if not ids and loop.get("cycles_accepted"):
        # The log and the summary disagree. An empty list would read
        # as "no operation was kept" and would keep R-work as an
        # endpoint on a run that kept one, so the set is unstated.
        return {"ids": None,
                "why": (f"the loop reports "
                        f"{loop.get('cycles_accepted')} accepted "
                        f"cycle(s) and the decision log names none for "
                        f"this run, so the applied set is not "
                        f"established")}
    return {"ids": ids, "why": "read from this run's own decision log"}


def _promoted_maps(loop: dict, final_model: str) -> dict:
    """The map coefficients recomputed from the promoted coordinates.

    Read from this run's own decision log, the source
    `_applied_operations` reads: the driver's summary does not carry
    the final map path and every cycle row does. The last kept row is
    the one that wrote the promoted model, and its `maps_out.path` is
    the map the driver recomputed from those coordinates.

    The map is bound to the coordinates as well as to the run. The
    row's own `model_out` must be the promoted file. Otherwise the map
    cannot be shown to belong to the model being judged and is
    reported as unresolved, because a map bound to the wrong
    coordinates cannot be told from the right one by its path.

    ON NOTHING: a loop that kept no cycle, a log that cannot be read,
    a row naming no map, and a map that is not on disk all return
    `{"path": None}` with the reason named. That is an absence, and
    the caller does not substitute the input's map for it.
    """
    import json as _json
    loop = loop or {}
    path = loop.get("decision_log")
    run_id = loop.get("run_id")
    if not path:
        return {"path": None,
                "why": "the loop reported no decision log to read"}
    try:
        text = pathlib.Path(path).read_text()
    except OSError as exc:
        return {"path": None,
                "why": f"the decision log could not be read: {exc}"}
    last = None
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            row = _json.loads(line)
        except ValueError:
            continue
        if run_id and row.get("run_id") != run_id:
            continue
        if row.get("kept"):
            last = row
    if last is None:
        return {"path": None,
                "why": ("this run's decision log names no kept cycle, so "
                        "no map was recomputed from promoted "
                        "coordinates")}
    wrote = last.get("model_out")
    if not wrote or str(pathlib.Path(wrote)) != str(
            pathlib.Path(final_model)):
        return {"path": None,
                "why": (f"the last kept cycle wrote {wrote!r} and the "
                        f"promoted model is {final_model!r}, so a map "
                        f"from that cycle cannot be bound to the "
                        f"coordinates being judged")}
    mo = last.get("maps_out") or {}
    got = mo.get("path")
    if not got:
        return {"path": None,
                "why": (f"the last kept cycle recomputed no map: "
                        f"{mo.get('not_recomputed_because')}")}
    if not pathlib.Path(got).is_file():
        return {"path": None,
                "why": (f"the map the last kept cycle recomputed, {got}, "
                        f"is not on disk")}
    return {"path": str(got), "bound_to": str(final_model),
            "why": ("recomputed by the driver from the promoted "
                    "coordinates and read from this run's own decision "
                    "log")}


def _second_request_maps(maps: str, policy: str, loop: dict,
                         final_model: str) -> dict:
    """The map that describes the second stage, under the declared policy.

    Returns the resolved path (`None` for no map), whether no map could
    be bound to the promoted coordinates (`refuse`), and the reason.
    `chain` records the result as `maps_sent`. Neither request to the
    service carries a map, so `refuse` is recorded and does not stop
    the second request. The caller's own map describes the input.

    ON NOTHING: with no map supplied the question does not arise. That
    is reported rather than left blank, which separates "no map was
    involved" from "a map was chosen".
    """
    out = {"policy": policy, "before": maps or None, "path": None,
           "refuse": False, "recomputed": None}
    if not maps:
        out["why"] = (
            "no map coefficients were supplied, so neither request "
            "carries any and the stage question does not arise. The "
            "service recalculates from the observations.")
        return out
    if policy == MAPS_COMMON_REFERENCE:
        out["path"] = maps
        out["why"] = (
            f"a COMMON REFERENCE MAP was declared, so both requests "
            f"carry {maps}. That map was computed from the INPUT "
            f"conformation, so any field the service derives from it "
            f"scores the promoted model against the input's map rather "
            f"than against its own.")
        return out
    found = _promoted_maps(loop, final_model)
    out["recomputed"] = found
    if found["path"]:
        out["path"] = found["path"]
        out["why"] = (
            f"stage-specific coefficients: the first request carried "
            f"{maps}, computed from the input, and the second carries "
            f"{found['path']}, {found['why']}")
        return out
    out["refuse"] = True
    out["why"] = (
        f"stage-specific coefficients were declared and no map could be "
        f"bound to the promoted coordinates ({found['why']}). The "
        f"input's map describes the conformation the loop left, so "
        f"sending it would make any map-derived field in the second "
        f"report a measurement of the wrong model. Two declared routes "
        f"reach a second report instead: run without supplying a map, "
        f"so both requests carry the observations alone and the "
        f"consent preview matches what is sent; or declare "
        f"maps_policy={MAPS_COMMON_REFERENCE!r} to hold one reference "
        f"map fixed across both requests, which is recorded as such. "
        f"The promoted model, its digest and the first report are kept "
        f"either way.")
    return out


def compare_archive(before: dict, after: dict,
                    applied_operations=None, baseline=None) -> dict:
    """What the archive says changed, with the metrics that got worse first.

    Returns the per-metric movement and a verdict computed from it.
    Every branch of the verdict is derived from values this run
    produced, so a different pair of reports gives a different
    verdict.

    Improvement is judged on the held-out endpoints alone. Four of the
    six judged metrics score the residues the selection chose, so a
    gain in them shows that the intended change reaches the intended
    classification and does not show that the structure is better.
    `IMPROVED` therefore requires a gain in a metric from
    `primary_endpoints`, and a run where only target-selected metrics
    gained is `IMPROVED_ON_TARGETED_METRICS_ONLY` at a non-zero status,
    with the movements reported in full.

    A loss is judged over all six. A loss on a target-selected metric
    is a loss whatever chose the target, so `WORSE` and `MIXED` read
    every judged metric.

    `applied_operations` is the catalogue ids the run applied and kept.
    It decides whether `DCC_R` is still held out, because R-work is
    what a reciprocal-space refinement minimises. `None` means not
    stated, which is handled as "a refinement may have run".

    `baseline` is the first report's binding to the input model, from
    `baseline_binding`, where the caller supplied that report. `None`
    means the report was obtained for the input by the run itself. A
    first report computed from other coordinates is `NOT_JUDGED`, and
    one whose binding is unestablished bars a verdict that would exit 0.

    ON NOTHING: a pair with no readable metric is `NOT_JUDGED`, which
    is not a pass, and the unreadable names are listed.
    """
    # Comparability is tested first and has three states. Two reports
    # describing different experiments are not compared: their metrics
    # are measurements of different things. A pair whose comparability
    # is not established is the third state: the declared field is
    # compared at its declared precision, and an absent or impossible
    # value supports no claim in either direction.
    comparability = _comparability(before, after)
    incomparable = comparability["incomparable"]
    _refused = _nothing = None
    if comparability["state"] == NOT_COMPARABLE:
        _refused = ("the two reports do not describe the same "
                    "experiment, so their metrics are not "
                    "comparable: "
                    + "; ".join(f"{i['field']} {i['before']} -> "
                                f"{i['after']}"
                                for i in incomparable))
        _nothing = ("nothing was compared: the two reports describe "
                    "different experiments")
    elif (baseline is not None
          and baseline.get("state") == BASELINE_NOT_BOUND):
        _refused = ("the first report was not computed from the input "
                    "model, so it is not a baseline for this run: "
                    + baseline["why"])
        _nothing = ("nothing was compared: the first report describes "
                    "other coordinates")
    if _refused:
        return {"verdict": NOT_JUDGED,
                "why": _refused,
                "metrics": [], "worse": [], "better": [],
                "unreadable": sorted(ARCHIVE_METRICS),
                # The same keys as the scored return, so a consumer
                # reading one on an incomparable pair finds it empty
                # rather than absent: nothing was compared, so nothing
                # was out of domain and nothing was downgraded.
                "out_of_domain": [],
                "why_unreadable": {k: _nothing
                                   for k in sorted(ARCHIVE_METRICS)},
                "downgraded": None,
                "incomparable": incomparable,
                "comparability": comparability,
                "baseline": baseline,
                "context": {k: {"before": before.get(k),
                                "after": after.get(k)}
                            for k in ARCHIVE_CONTEXT
                            if k in before or k in after}}

    # The held-out endpoints for this run depend on what the loop
    # applied as well as on what the selection targets. They are
    # computed before the rows so that every row carries both axes:
    # "not targeted by the selection" alone does not say whether the
    # metric was optimised by what ran.
    endpoints = primary_endpoints(applied_operations)
    primary = tuple(endpoints["metrics"])

    moved, unreadable, within, out_of_domain = [], [], [], []
    why_unreadable = {}
    for key, better in ARCHIVE_METRICS.items():
        a, b = _num(before.get(key)), _num(after.get(key))
        if a is None or b is None:
            unreadable.append(key)
            why_unreadable[key] = (
                "absent from " + " and ".join(
                    n for n, v in (("the first report", a),
                                   ("the second report", b))
                    if v is None) + ", or not a finite number")
            continue
        # An impossible value is not a measurement. It is finite and
        # it parses, so it would satisfy every comparison: a final
        # `DCC_Rfree` of -0.01 would be given the direction "better".
        # It is dropped here with its own reason, which separates a
        # value the service did not send from one it sent and no model
        # can hold.
        bad = [w for w in (_outside_its_domain(key, a, ARCHIVE_DOMAIN),
                           _outside_its_domain(key, b, ARCHIVE_DOMAIN))
               if w]
        if bad:
            unreadable.append(key)
            why_unreadable[key] = "; ".join(bad)
            out_of_domain.append({"metric": key, "before": a, "after": b,
                                  "domain": ARCHIVE_DOMAIN.get(key),
                                  "why": "; ".join(bad)})
            continue
        # Compared at the precision the service reports. Rounding both
        # the values and the difference keeps a movement exactly on an
        # inclusive bound inside it, which binary subtraction does not.
        dp = ARCHIVE_DECIMALS.get(key)
        a, b, delta = _declared_delta(a, b, dp)
        declared = ARCHIVE_TOLERANCE.get(key, 0.0)
        if dp is not None:
            declared = round(declared, dp)
        # The bar is expressed in this report's own units. An absolute
        # floor in percentage points hides three residues on a large
        # model and none on a small one, so `_tolerance_for` caps it at
        # one member and the row below carries which bar was applied.
        tol, bar = _tolerance_for(key, before, declared, dp)
        if abs(delta) <= tol:
            # A movement inside the tolerance has no direction. It is
            # reported with its delta and carries no verdict.
            direction = "unchanged"
            within.append(key)
        elif (delta < 0) == (better < 0):
            direction = "better"
        else:
            direction = "WORSE"
        moved.append({"metric": key, "before": a, "after": b,
                      "delta": delta, "direction": direction,
                      "class": METRIC_CLASS.get(key, "unclassified"),
                      # Stated on the row, so a target-selected
                      # movement can be told from an independent one.
                      "selected_from_first_report":
                          SELECTED_FROM_FIRST_REPORT.get(key),
                      "endpoint":
                          "secondary, target-selected"
                          if SELECTED_FROM_FIRST_REPORT.get(key)
                          else "primary, not targeted by the selection",
                      # The second axis, which depends on the run: a
                      # metric the selection ignores can still be the
                      # quantity an applied operation minimised.
                      "endpoint_for_this_run":
                          "held out, and may carry the comparison"
                          if key in primary
                          else "target-selected, so a gain here is "
                               "technical compatibility"
                          if SELECTED_FROM_FIRST_REPORT.get(key)
                          else "optimised by what this run applied, so "
                               "not held out on this run",
                      "decimals": dp,
                      "tolerance": tol,
                      # Which bar was applied and why, so two cases
                      # judged at different bars can be told apart.
                      "tolerance_declared_absolute": declared,
                      "tolerance_bar": bar,
                      "inside_tolerance": abs(delta) <= tol})

    # Worse first, so that a loss is the first thing a reader sees.
    order = {"WORSE": 0, "unchanged": 1, "better": 2}
    moved.sort(key=lambda m: (order[m["direction"]], m["metric"]))

    worse = [m for m in moved if m["direction"] == "WORSE"]
    better = [m for m in moved if m["direction"] == "better"]

    primary_better = [m for m in better if m["metric"] in primary]
    primary_worse = [m for m in worse if m["metric"] in primary]
    secondary_better = [m for m in better if m["metric"] not in primary]
    secondary_worse = [m for m in worse if m["metric"] not in primary]

    if not moved:
        verdict, why = NOT_JUDGED, (
            "no archive metric could be read from both reports, so "
            "nothing was compared and nothing is established")
    elif [k for k in REQUIRED_FOR_A_VERDICT
          if k not in {m["metric"] for m in moved}]:
        _absent = [k for k in REQUIRED_FOR_A_VERDICT
                   if k not in {m["metric"] for m in moved}]
        # Geometry alone does not carry a verdict about the model.
        # Where a global R factor cannot be read from both reports,
        # the remaining movements are reported by class and the
        # verdict is PARTIAL.
        verdict, why = PARTIAL, (
            f"the fit to the data could not be read from both reports "
            f"("
            + "; ".join(f"{k}: {why_unreadable.get(k, 'absent')}"
                        for k in _absent)
            + f"), so no verdict about "
            f"overall improvement is available. "
            f"{len(moved)} of {len(ARCHIVE_METRICS)} metrics were "
            f"comparable and their movements are reported below, by "
            f"class.")
    elif len(moved) < MIN_JUDGED:
        # A partial comparison is its own state. Fewer than
        # MIN_JUDGED readable metrics do not support IMPROVED, and the
        # message states how many of the six were read.
        verdict, why = PARTIAL, (
            f"only {len(moved)} of {len(ARCHIVE_METRICS)} judged "
            f"metrics could be read from both reports, below the "
            f"{MIN_JUDGED} this comparison requires, so no verdict "
            f"about improvement is available. Unreadable: "
            f"{', '.join(sorted(unreadable))}")
    elif worse and better:
        verdict, why = MIXED, (
            f"{len(worse)} archive metric(s) got worse and "
            f"{len(better)} got better, so the change is a trade and "
            f"not an improvement")
    elif worse:
        verdict, why = WORSE, (
            f"{len(worse)} archive metric(s) got worse and none got "
            f"better")
    elif not primary:
        # A guard. It fires only if the held-out set is emptied by
        # the constants or by what the run optimised, which leaves no
        # endpoint for a claim of improvement to be about. Reported as
        # PARTIAL rather than as NO_ARCHIVE_CHANGE, which exits 0.
        verdict, why = PARTIAL, (
            f"no held-out endpoint remains for this run, so no claim of "
            f"overall improvement has a subject. {endpoints['why']} "
            f"{len(better)} metric(s) got better and all of them are "
            f"target-selected or optimised by what ran.")
    elif primary_better:
        verdict, why = IMPROVED, (
            f"{len(primary_better)} held-out metric(s) got better "
            f"({', '.join(m['metric'] for m in primary_better)}), "
            f"{len(secondary_better)} target-selected metric(s) also "
            f"got better, {len(moved) - len(better)} unchanged, and "
            f"none got worse. The held-out endpoints for this run are "
            f"{', '.join(primary)}: {endpoints['why']}")
    elif better:
        # Every metric that moved is one the selection chose the
        # targets for, so the instrument that picked the work also
        # graded it. Such a run is kept out of IMPROVED and exits
        # non-zero, which is the purpose of PRIMARY_METRICS.
        verdict, why = IMPROVED_TARGETED_ONLY, (
            f"{len(better)} archive metric(s) got better and not one of "
            f"them is held out: each is target-selected, or optimised "
            f"by an operation this run applied "
            f"({', '.join(m['metric'] for m in secondary_better)}), "
            f"while the held-out endpoint(s) "
            f"{', '.join(primary)} did not move past tolerance. That "
            f"establishes that the intended change reaches the "
            f"intended classification, NOT that the structure is "
            f"better: the first report steered the selection to those "
            f"residues and the second report scores them. "
            f"{endpoints['why']}")
    else:
        # Not a claim about the model, which is known by digest to
        # have changed before this is reached. The statement is that
        # the archive measured no difference.
        verdict, why = NO_ARCHIVE_CHANGE, (
            f"every judged metric is unchanged or inside its declared "
            f"tolerance, so the archive measured no difference. "
            f"{len(within)} metric(s) moved by less than their "
            f"tolerance and are reported with raw deltas. This is NOT "
            f"a statement that the model is unchanged.")

    # A clean verdict needs an established pair and two readable
    # reports. Two conditions bar it, and each is an absence rather
    # than a result:
    #
    #   - a declared comparability field is absent or impossible, so
    #     the reports have not been shown to be measurements of the
    #     same experiment;
    #   - a value in either report lies outside its declared domain, so
    #     that report carries a figure the service cannot have measured
    #     and the rest of it is not established to be sound.
    #
    # The test is keyed on the exit status rather than on a list of
    # verdict names, so every verdict that exits 0 is covered. A
    # verdict that already reports a loss or an incomplete comparison
    # is left as it is.
    _bars = []
    if comparability["state"] == COMPARABILITY_UNESTABLISHED:
        _bars.append(
            f"the two reports have not been shown to describe the same "
            f"experiment ({comparability['why']}), and an absent "
            f"comparability field is not evidence that the experiment "
            f"did not change")
    if out_of_domain:
        _bars.append(
            "a value outside its declared domain was read from one of "
            "the reports, so that report carries a figure no model can "
            "hold and the others in it are not established to be sound: "
            + "; ".join(d["why"] for d in out_of_domain))
    if (baseline is not None
            and baseline.get("state") == BASELINE_UNESTABLISHED):
        _bars.append(
            f"the first report was supplied by the caller and has not "
            f"been shown to describe the input model ({baseline['why']}), "
            f"so a movement against it is not established to be a "
            f"movement of this model")
    if _bars and EXIT_FOR.get(verdict, 1) == 0:
        _downgrade = {
            "from": verdict, "to": PARTIAL, "bars": list(_bars),
            "why": ("the verdict would have exited 0, which a caller "
                    "chained to the status reads as a clean result")}
        comparability["downgraded"] = _downgrade
        verdict, why = PARTIAL, (
            f"the verdict would have been {verdict}, and no claim of "
            f"improvement rests on this pair: " + " ".join(_bars)
            + f" The movements are reported below. {why}")
    else:
        _downgrade = None

    return {"verdict": verdict, "why": why, "metrics": moved,
            "comparability": comparability,
            "baseline": baseline,
            # An impossible value is listed separately from an absent
            # one. Both are unreadable; only one of them was sent.
            "out_of_domain": out_of_domain,
            "why_unreadable": why_unreadable,
            "downgraded": _downgrade,
            # Every movement, on both kinds of endpoint. The split
            # below is what the verdict reads.
            "worse": worse, "better": better,
            "primary_endpoints": list(primary),
            "why_these_endpoints": endpoints["why"],
            "endpoints": endpoints,
            "primary_worse": primary_worse,
            "primary_better": primary_better,
            "secondary_worse": secondary_worse,
            "secondary_better": secondary_better,
            "how_the_verdict_was_derived": (
                "IMPROVED requires a gain in a held-out endpoint. A gain "
                "only in target-selected metrics is "
                "IMPROVED_ON_TARGETED_METRICS_ONLY, which exits non-zero. "
                "A loss is read over every judged metric, because a gain "
                "on a target-selected metric is not evidence of benefit "
                "while a loss on one is still a loss."),
            "judged": len(moved), "declared": len(ARCHIVE_METRICS),
            "by_class": {c: [m["metric"] for m in moved
                             if METRIC_CLASS.get(m["metric"]) == c
                             and m["direction"] != "unchanged"]
                         for c in sorted(set(METRIC_CLASS.values()))},
            "required_present": [k for k in REQUIRED_FOR_A_VERDICT
                                 if k in {m["metric"] for m in moved}],
            "inside_tolerance": sorted(within),
            "incomparable": [],
            "unreadable": sorted(unreadable),
            "context": {k: {"before": before.get(k), "after": after.get(k)}
                        for k in ARCHIVE_CONTEXT
                        if k in before or k in after}}


def chain(model: str,
          out_dir: str,
          structure_factors: str = "",
          maps: str = "",
          notes: list | None = None,
          max_cycles: int | None = None,
          timeout: int = 900,
          maps_policy: str = DEFAULT_MAPS_POLICY,
          observation: str | None = None,
          libin: str | None = None,
          structural_ions: str | None = None,
          refinement_script: str | None = None,
          compare_to: str | None = None,
          report_before: str = "",
          ligand_identity: dict | None = None,
          ligand_name: dict | None = None,
          r_free_max_rise: float | None = None,
          free_set: str | None = None,
          **kwargs) -> dict:
    """Check, improve locally to saturation, and let the archive judge.

    Order: run the deposition check, fetch the archive's report on the
    input, run the local decision loop until a registered stop
    condition fires and, where the model changed, fetch the archive's
    report on the output. The returned verdict is the archive's
    comparison. Where the check finds a blocker, or no structure
    factors are supplied, the chain stops before any transfer.

    `libin` is the restraint dictionary for any component the monomer
    library does not define, and `structural_ions` names the modelled
    ions that belong to the structure. Both go to the local loop
    unchanged, so a refinement the loop proposes is restrained by the
    same dictionary on this route as on the loop's own.

    Before the first report is requested, every modelled component is
    identified and recoded only on an exact stereoisomer match
    (`ligand.identify.identify_and_recode`); the result is recorded
    under `identification`. `ligand_identity` maps `chain/seqid` to a
    CCD code the user states a component is: that component is compared
    with the named code instead of being searched, recoded to it only
    where the model is that stereoisomer exactly, and otherwise left as
    modelled with the mismatch recorded and put to the depositor by the
    run's hand question. Where `report_before` is given, the report
    describes the model as supplied, so a warranted recode is recorded
    and not written.

    `ligand_name` maps `chain/seqid` to the name a component is known by.
    Before identification, each name is resolved against the local
    dictionary's released components (`ligand.by_name.run`) and the
    component is recoded only under `ligand.by_name.EXACT_RULE`, one
    component fits and the model is that stereoisomer exactly, or under
    `ligand.by_name.HAND_OWED_RULE`, where it is that component but for
    an inverted hand at declared centres, which the loop's
    `ligand.rebuild_hand` then rebuilds. A recoded component is then named
    by that code for the identification and the loop. A name that is not applied is recorded under
    `identification.by_name` with the question for the depositor, and its
    component is not searched by the identification, so no code the name
    contradicts is written for it. A component named both by code and by
    name is refused before anything runs, keys compared as the model
    numbers them.

    A component written under a wrong code is a BLOCKER on the model as
    supplied (its atom names are not that code's). Where every blocker is
    a ligand finding about a component named by name, the names are
    resolved before the chain stops, and the deposition check runs again
    on the recoded copy (`deposition_check_after_the_name`). The chain
    continues on that copy only where it carries no blocker; otherwise it
    stops as on any blocker, with the name record.

    Requires the same consent as a single fetch, because it performs
    one or two of them. Raises `fetch_report.UploadRefused` otherwise,
    before anything runs.

    `maps_policy` declares which map coefficients describe each of the
    two stages, and the resolved pairing is recorded on the result as
    `maps_sent`. Neither request carries a map. `MAPS_POLICIES` lists
    the settings.

    `r_free_max_rise` is the local loop's bar on R-free against the run's
    input (`driver.run`); `None` is the default. A value outside the
    allowed range is refused with `ChainRefused` before anything runs or
    is sent. The bar applied is recorded under
    `local_loop["r_free_max_rise"]`.

    `free_set` is the local loop's choice of test set where
    `structure_factors` is a structure-factor mmCIF whose status column
    and free-flag column name different test sets (`driver.run`). Such a
    file without a choice, or with 'flag' where the free-flag column
    names no test set of its own, is refused with `ChainRefused` before
    anything runs or is sent, as is a value other than None, 'status' or
    'flag'. The choice is recorded under `local_loop["free_set"]`.
    """
    # Consent is the literal `True` and nothing else. `bool("no")`,
    # `bool("false")` and `bool("0")` are all True, so a truthiness
    # test would read the string "false" from a configuration file as
    # permission to transfer unpublished coordinates.
    consent = kwargs.pop(fetch_report.CONSENT_ARG, False) is True
    if kwargs:
        raise TypeError(f"unexpected argument(s): {sorted(kwargs)}")
    # The map policy is validated before anything runs, so a run never
    # records a policy the caller did not choose.
    if maps_policy not in MAPS_POLICIES:
        raise ChainRefused(
            f"maps_policy={maps_policy!r} is not one of "
            f"{list(MAPS_POLICIES)}, so which map coefficients each "
            f"request would carry is undeclared. Nothing has run and "
            f"nothing has been sent.")
    # The loop's bar on R-free against the run's input is validated
    # before anything runs, so an unusable value sends nothing.
    from .refine import cycle as _cycle_bar
    try:
        _cycle_bar.resolve_r_free_max_rise(r_free_max_rise)
    except ValueError as exc:
        raise ChainRefused(f"{exc}. Nothing has run and nothing has been "
                           f"sent.") from exc
    from .refine import refmac as _refmac_fs
    try:
        _refmac_fs.resolve_free_set(free_set)
    except ValueError as exc:
        raise ChainRefused(f"{exc}. Nothing has run and nothing has been "
                           f"sent.") from exc

    # A component is named one way. Two statements about one component
    # are refused before anything runs, rather than one chosen silently.
    # The keys are compared as the model numbers them, so "A/0301" and
    # "A/301" are one component.
    from .ligand import by_name as _bn_keys

    def _as_numbered(k):
        try:
            return _bn_keys.where_key(k)
        except ValueError:
            return str(k).strip()
    _twice = sorted({_as_numbered(k) for k in (ligand_identity or {})}
                    & {_as_numbered(k) for k in (ligand_name or {})})
    if _twice:
        raise ChainRefused(
            f"{', '.join(_twice)} is named both by code (ligand_identity) "
            f"and by name (ligand_name). Give one. Nothing has run and "
            f"nothing has been sent.")

    # A reflection file whose status column and free-flag column name
    # different test sets is refused here, before anything is sent,
    # unless the caller chose one of them. The loop would refuse it only
    # after the first transfer.
    if structure_factors:
        from .orchestrate import driver as _drv_fs
        try:
            _drv_fs.free_set_for_the_run(structure_factors, free_set,
                                         model)
        except _drv_fs.DriverError as exc:
            raise ChainRefused(f"{exc} Nothing has been sent.") from exc

    # Nothing is written before the consent check. A refused call
    # leaves no output directory behind, and on an unwritable path it
    # is still reported as a refusal rather than as a failure.
    plan = fetch_report.what_would_be_sent(model, structure_factors, maps)
    # A baseline report the caller already holds needs no transfer, so it
    # needs no consent. It is checked to be a readable report first.
    if report_before:
        _rb = pathlib.Path(report_before)
        if not _rb.is_file():
            raise ChainRefused(
                f"report_before={report_before!r} is not a file, so there "
                f"is no baseline. Nothing has run and nothing has been "
                f"sent.")
        try:
            _rb_entry = _entry(str(_rb))
        except ET.ParseError as exc:
            raise ChainRefused(
                f"{report_before} does not parse as a validation report "
                f"({exc}). Nothing has run and nothing has been "
                f"sent.") from exc
        # The report is bound to the input by the R values it states,
        # which the service copies from the model's refinement record. A
        # report stating other values was computed from other
        # coordinates, and its flags would steer the loop to residues of
        # a model that is not this one.
        _rb_bound = baseline_binding(_rb_entry, model)
        if _rb_bound["state"] == BASELINE_NOT_BOUND:
            raise ChainRefused(
                f"{report_before} was not computed from {model}: "
                f"{_rb_bound['why']}. Nothing has run and nothing has "
                f"been sent.")
    if not consent and not report_before:
        raise fetch_report.UploadRefused(
            f"the end-to-end chain fetches a validation report for the "
            f"input and, where the model changes, for the output. That "
            f"is up to {MAX_ARCHIVE_FETCHES} transfers of "
            f"{plan['file_count']} file(s) to the wwPDB validation "
            f"service. Nothing has been sent and nothing has run. To "
            f"permit it pass {fetch_report.CONSENT_ARG}=True "
            f"(CLI: --{fetch_report.CONSENT_ARG.replace('_', '-')}). "
            f"To run the chain WITHOUT any transfer, use --improve, "
            f"which stops at the local judge and says so."
            + (" --improve reads no --ligand-name or --ligand-identity. "
               "For a component named here, run --identify with the same "
               "--ligand-name or --ligand-identity and an --out-dir first "
               "(server: identify_components with out_dir), which writes "
               "the model recoded to the component the name or code "
               "resolves to, and then --improve on the model it wrote. "
               "The stated identity is not carried "
               "into that run, so where the modelled stereoisomer is "
               "itself a component of the dictionary the hand is put to "
               "the depositor rather than rebuilt."
               if (ligand_name or ligand_identity) else ""))

    od = pathlib.Path(out_dir).resolve()
    od.mkdir(parents=True, exist_ok=True)

    out: dict = {"fetches_performed": 0,
                 "fetch_bound": MAX_ARCHIVE_FETCHES,
                 "steps": []}

    # ------------------------------------ 1. the local checks, first
    # No transfer happens before the checks that can stop the chain. A
    # model carrying a blocker, or a package with no structure factors,
    # is not sent to the wwPDB validation service, and neither of the
    # two permitted fetches is spent on it. A baseline report for a
    # blocked model is available through `--fetch-report`, which
    # carries its own consent.
    try:
        checked = run_mod.run(model, structure_factors, notes or [],
                              maps=maps,
                              restraint_dictionaries=(
                                  [str(libin)] if libin else None))
    except OSError as exc:
        # An input that cannot be read is reported as a result. The
        # safety guard raises FileNotFoundError for an input that does
        # not exist, and the command line and the server catch
        # UploadRefused and ChainRefused only, so the error is turned
        # here into a statement that nothing was checked and nothing
        # was sent. OSError covers the whole family, including a path
        # that exists and cannot be read.
        return _with_status({
            **out,
            "verdict": NOT_JUDGED,
            "why": (f"an input could not be read, so nothing was "
                    f"checked, nothing was edited and nothing was sent: "
                    f"{exc}"),
            "steps": out["steps"] + ["deposition_check: COULD NOT RUN"]})
    # The check's output is read under the producer's own names.
    # `run()` returns `findings` keyed on `severity` and no verdict;
    # `report.verdict()` computes the verdict from them.
    from . import report as _rep
    _findings = checked.get("findings", [])
    _counts = checked.get("counts", {}) or {}
    # `report.verdict()` returns a dict, not a pair.
    _v = _rep.verdict(checked)
    # The dict carries `state`, `model_state` and `ready`, and has no
    # `verdict` or `exit` key. The assertion below makes a rename of
    # `state` fail loudly instead of yielding None.
    assert "state" in _v, (
        f"report.verdict() no longer returns `state`; it returns "
        f"{sorted(_v)}. The chain cannot report a file verdict it "
        f"cannot read.")
    _file_verdict = _v["state"]
    _file_ready = bool(_v.get("ready"))
    _model_state = _v.get("model_state")
    out["deposition_check"] = {
        "verdict": _file_verdict,
        "ready": _file_ready,
        "model_state": _model_state,
        "coverage_complete": _v.get("coverage_complete"),
        "checks_that_could_not_run": _v.get("checks_that_could_not_run"),
        "counts": dict(_counts),
        # Two different things, counted separately.
        #
        # A `BLOCKER` is a defect in the file or the model: editing
        # coordinates past one produces a model that should not be
        # deposited.
        #
        # A `REQUIRED` is a mandatory annotation that is missing, such
        # as a source organism. It is a request for an input the
        # depositor supplies at deposition and does not bear on
        # whether an edit is safe, so it is reported and does not stop
        # the chain.
        "blockers": _counts.get("BLOCKER", 0),
        # Of those, the ones that make editing unsafe, which stop the
        # chain, and the readiness items, which are reported to the
        # depositor and do not (`READINESS_BLOCKERS`).
        "blockers_that_stop_editing": sum(
            1 for f in _findings
            if str(f.get("severity", "")).upper() == "BLOCKER"
            and not _is_readiness_item(f)),
        "readiness_items_for_the_depositor": [
            {"check": f.get("check"), "summary": f.get("summary"),
             "remedy": f.get("fix"),
             "held_fixed_by_the_decision_loop": True}
            for f in _findings if _is_readiness_item(f)],
        # The findings that make editing unsafe, each named by its check,
        # so a stopped run says what stopped it.
        "blocking_findings": [
            {"check": f.get("check"), "summary": f.get("summary"),
             "remedy": f.get("fix")}
            for f in _findings
            if str(f.get("severity", "")).upper() == "BLOCKER"
            and not _is_readiness_item(f)],
        "annotations_still_owed": _counts.get("REQUIRED", 0),
        "unchecked": _counts.get("UNCHECKED", 0),
        "findings": len(_findings),
        "inputs_intact": checked.get("inputs_intact"),
    }
    # The chain stops where the inputs are not intact and where the
    # check reports a blocker. A model edited past either is not one
    # to deposit, so no verdict is issued about it.
    if not checked.get("inputs_intact", True):
        out["verdict"] = NOT_JUDGED
        out["why"] = ("the inputs were not intact, so nothing was "
                      "edited and no verdict about a change exists")
        out["steps"].append("deposition_check: INTEGRITY_FAILED, stopped")
        return _with_status(out)
    # A component written under a wrong code carries atom names that are
    # not that code's, which is a BLOCKER on the model as supplied, and a
    # name the caller gave for it is what resolves it. Where every
    # blocker is a ligand finding about a component named by name, the
    # names are resolved first, under the exact rule, and the deposition
    # check is run again on the recoded copy. The chain continues only
    # where that copy carries no blocker; both checks are recorded.
    _by_name = None
    _cleared_by_the_names = False
    _at = None
    if _counts.get("BLOCKER", 0) and ligand_name:
        _at = _blockers_at_named_components(_findings, model, ligand_name)
        out["deposition_check"]["blockers_at_named_components"] = _at
        if _at["all"]:
            out["steps"].append(
                f"deposition_check: {_file_verdict}, "
                f"{len(_at['at_named'])} blocker(s), each at a component "
                f"named by name; the names are resolved before stopping")
            _by_name = _recode_by_name_before_the_baseline(
                model, od / "named", ligand_name,
                withhold=("the baseline report was supplied for the model "
                          "as given, and a recoded working model would not "
                          "be the model it describes" if report_before
                          else ""))
            out["steps"].append(_by_name_step(_by_name))
            if _by_name.get("written"):
                try:
                    _again = run_mod.run(
                        _by_name["written"], structure_factors, notes or [],
                        maps=maps, restraint_dictionaries=(
                            [str(libin)] if libin else None))
                except OSError as exc:
                    _again = {"findings": [], "inputs_intact": False,
                              "counts": {}, "why": str(exc)}
                _c2 = _again.get("counts", {}) or {}
                _v2 = _rep.verdict(_again) if _again.get("findings") \
                    else {"state": "COULD_NOT_RUN"}
                out["deposition_check_after_the_name"] = {
                    "model": str(_by_name["written"]),
                    "verdict": _v2.get("state"),
                    "ready": bool(_v2.get("ready")),
                    "blockers": _c2.get("BLOCKER", 0),
                    "annotations_still_owed": _c2.get("REQUIRED", 0),
                    "findings": len(_again.get("findings") or []),
                    "inputs_intact": _again.get("inputs_intact"),
                    "blocking": [f"{f.get('check')}: {f.get('summary')}"
                                 for f in _again.get("findings") or []
                                 if str(f.get("severity", "")).upper()
                                 == "BLOCKER"]}
                _after = out["deposition_check_after_the_name"]
                out["steps"].append(
                    f"deposition_check on the recoded copy: "
                    f"{_after['verdict']}, {_after['blockers']} blocker(s)")
                _cleared_by_the_names = bool(
                    _after["inputs_intact"] is not False
                    and _after["findings"] and not _after["blockers"])
    _readiness = out["deposition_check"]["readiness_items_for_the_depositor"]
    if _readiness and not out["deposition_check"]["blockers_that_stop_"
                                                  "editing"]:
        out["steps"].append(
            f"deposition_check: {len(_readiness)} readiness item(s) for the "
            f"depositor ({', '.join(sorted({r['check'] for r in _readiness}))}"
            f"), reported and NOT a reason to stop editing; the atoms "
            f"concerned are held fixed by the decision loop")
    _blocking_checks = sorted({
        str(b.get("check")) for b in
        out["deposition_check"]["blocking_findings"]})
    if out["deposition_check"]["blockers_that_stop_editing"]:
        if not _cleared_by_the_names:
            out["verdict"] = BLOCKED
            out["why"] = (
                f"the deposition check returned {_file_verdict} with "
                f"{out['deposition_check']['blockers_that_stop_editing']} "
                f"blocking finding(s) that make editing unsafe "
                f"({', '.join(_blocking_checks)}: "
                + "; ".join(str(b.get("summary"))[:200] for b in
                            out["deposition_check"]["blocking_findings"][:3])
                + f"), so the chain stopped before editing anything. "
                f"Resolve those first: a model edited past a blocker is not "
                f"a model to deposit."
                + (" The names given were resolved and did not clear them; "
                   "the record is under identification.by_name."
                   if _by_name is not None else
                   f" The names given were not resolved, because "
                   f"{len(_at['elsewhere'])} blocker(s) are not about a "
                   f"component named by name."
                   if _at is not None else ""))
            if _by_name is not None:
                out["identification"] = {
                    "ran": False, "by_name": _by_name,
                    "why": "the chain stopped on a blocker before "
                           "identification"}
            out["steps"].append(
                f"deposition_check: {_file_verdict}, stopped on "
                f"{out['deposition_check']['blockers_that_stop_editing']} "
                f"blocker(s): {', '.join(_blocking_checks)}")
            return _with_status(out)
        out["deposition_check"]["cleared_by_the_names"] = (
            f"every blocker was at a component named by name, and the "
            f"recoded copy {_by_name['written']} carries none; the chain "
            f"continues on that copy")
    _owed = out["deposition_check"]["annotations_still_owed"]
    out["steps"].append(
        f"deposition_check: {out['deposition_check']['verdict']}"
        + (" on the model as supplied, cleared on the copy recoded by "
           "name" if _cleared_by_the_names else "")
        + (f", {_owed} mandatory annotation(s) still owed by the "
           f"depositor and NOT a reason to stop editing" if _owed
           else ""))

    # Without structure factors the loop cannot judge anything, so the
    # chain stops here before any transfer: a baseline would have
    # nothing to be compared with.
    if not structure_factors:
        out["verdict"] = NOT_RUN_NO_DATA
        out["why"] = ("the decision loop judges on quantities recomputed "
                      "from the data. Without structure factors nothing "
                      "could be judged, so nothing was attempted and "
                      "nothing was sent.")
        out["local_loop"] = {"ran": False, "why": out["why"]}
        out["steps"].append("local_loop: not run, no structure factors")
        return _with_status(out)

    # ------------------------------------- 1b. what the service accepts
    # The service takes mmCIF only, for both the model and the data, so
    # a PDB model and an MTZ are converted for the first request. The
    # reflections are needed: a report obtained without them carries
    # no data-related metrics, so `DCC_R` and `DCC_Rfree`, the two
    # measures held out of the target selection to carry the
    # comparison, would be empty.
    _send_notes = []
    try:
        _prep = fetch_report.prepare_inputs(
            model, structure_factors, out_dir=str(od / "transmitted_as"))
        _send_model = _prep["model"]
        _send_sf = _prep["structure_factors"]
        _send_notes = list(_prep["notes"])
    except Exception as _pexc:                               # noqa: BLE001
        # Where the conversion fails, the files are passed as supplied
        # and the reason is held in `_send_notes`.
        _send_model, _send_sf = model, structure_factors
        _send_notes = [
            f"the inputs could not be converted for the validation "
            f"service, so what follows was attempted with the files as "
            f"supplied: {type(_pexc).__name__}: {_pexc}"]

    # The loop edits mmCIF. A model supplied in PDB format is converted
    # for the request above, and the loop is given that converted file,
    # because every geometry write edits `_atom_site` rows.
    _loop_model = _send_model if str(_send_model) != str(model) else model
    out["converted_for_this_run"] = {
        "model": str(_send_model), "structure_factors": str(_send_sf),
        "model_was_converted": str(_send_model) != str(model),
        "the_loop_edits": str(_loop_model),
        "notes": list(_send_notes)}
    # The model every cycle is compared with is converted by the route
    # the model took, so an earlier input in PDB format is measured as
    # the mmCIF the loop's own model is.
    _loop_compare_to = compare_to or None
    if compare_to:
        try:
            _cprep = fetch_report.prepare_inputs(
                compare_to, None, out_dir=str(od / "compare_to_as_mmcif"))
            _loop_compare_to = _cprep["model"] or compare_to
            for _n in _cprep.get("notes") or []:
                out["steps"].append("convert compare_to: " + str(_n)[:200])
        except Exception as _cexc:                         # noqa: BLE001
            out["steps"].append(
                ("convert compare_to: not converted, passed as supplied: "
                 f"{type(_cexc).__name__}: {_cexc}")[:300])
        out["converted_for_this_run"]["compare_to"] = str(_loop_compare_to)
        out["converted_for_this_run"]["compare_to_was_converted"] = (
            str(_loop_compare_to) != str(compare_to))
    for _n in _send_notes:
        out["steps"].append("convert: " + str(_n)[:200])

    # ----------------------------------------- 1c. what each component is
    # Identification runs on the model the loop will edit, before the
    # baseline request, so the first report, the loop and the second
    # report all describe one file. A recode is written only on an
    # exact stereoisomer match, and the recoded copy replaces the input
    # from here on. A baseline the caller supplied describes the model
    # as supplied, so on that route a warranted recode is recorded and
    # not written. Identification never stops the chain.
    _named = {str(k).strip(): str(v).strip().upper()
              for k, v in (ligand_identity or {}).items()
              if str(k).strip() and str(v).strip()}
    # A component named by the name it is known by is resolved first and
    # recoded only on an exact stereoisomer match, so that the
    # identification below and the loop read it under that code. Where
    # the names were resolved before the deposition check let the chain
    # through, that resolution is the one used.
    if ligand_name:
        if _by_name is None:
            _by_name = _recode_by_name_before_the_baseline(
                _loop_model, od / "named", ligand_name,
                withhold=("the baseline report was supplied for the model "
                          "as given, and a recoded working model would not "
                          "be the model it describes" if report_before
                          else ""))
            out["steps"].append(_by_name_step(_by_name))
        if _by_name.get("written"):
            _loop_model = _send_model = _by_name["written"]
            out["converted_for_this_run"]["the_loop_edits"] = str(_loop_model)
            out["converted_for_this_run"][
                "recoded_by_name_before_the_baseline"] = [
                f"{r['where']} {r['from']} -> {r['to']}"
                for r in _by_name["recoded"]]
        for r in _by_name.get("recoded") or []:
            _named[r["where"]] = r["to"]
    # A named component the name did not recode is left to the name and
    # its question, and is not searched: a search could recode it to a
    # code the depositor's name contradicts.
    _left_to_the_name = {
        r["where"]: (f"named {r.get('name')!r}; read by name, outcome "
                     f"{r.get('outcome')}, not recoded")
        for r in ((_by_name or {}).get("components") or [])
        if r.get("where") not in _named}
    out["identification"] = _identify_before_the_baseline(
        _loop_model, od / "identified", _named,
        withhold=("the baseline report was supplied for the model as "
                  "given, and a recoded working model would not be the "
                  "model it describes" if report_before else ""),
        read_elsewhere=_left_to_the_name)
    if out["identification"].get("written"):
        _loop_model = _send_model = out["identification"]["written"]
        out["converted_for_this_run"]["the_loop_edits"] = str(_loop_model)
        out["converted_for_this_run"]["recoded_before_the_baseline"] = [
            f"{r['where']} {r['from']} -> {r['to']}"
            for r in out["identification"]["recoded"]]
    if _by_name is not None:
        out["identification"]["by_name"] = _by_name
    out["steps"].append(_identification_step(out["identification"]))

    # --------------------------------------------- 2. the archive, before
    try:
        # The request carries the model and the structure factors and
        # no map. The service recalculates from the observations, and
        # the report fetcher exits non-zero without a report when it
        # is given a third file.
        #
        # The map is used locally. The decision policy consults it
        # before moving an atom, and without it the loop proposes
        # nothing: on one package, same structure and same data, 1
        # cycle was accepted with a map and 0 without.
        before = ({"report_xml": str(pathlib.Path(report_before).resolve())}
                  if report_before else fetch_report.fetch(
            _send_model, str(od / "report_before"),
            structure_factors=_send_sf, maps=None,
            timeout=timeout,
            **{fetch_report.CONSENT_ARG: True}))
    except fetch_report.FetchError as exc:
        # Returned through `_with_status` with the steps so far, so
        # the result carries the exit status, the four separate fields
        # and the deposition check that already ran.
        return _with_status({
            **out,
            "verdict": NOT_JUDGED,
            "why": (f"the archive's verdict on the INPUT could not be "
                    f"obtained, so there is no baseline to judge any "
                    f"change against and the chain did not run: "
                    f"{exc}"),
            "steps": out["steps"] + ["fetch_before: COULD NOT RUN"]})
    if report_before:
        out["baseline"] = {"source": "supplied by the caller",
                           "path": before["report_xml"],
                           "bound_to_input": _rb_bound}
        out["steps"].append("fetch_before: NOT PERFORMED, the baseline "
                            "report was supplied")
    else:
        out["fetches_performed"] += 1
        out["baseline"] = {"source": "fetched by this run",
                           "path": before["report_xml"]}
        out["steps"].append("fetch_before: ok")
    out["report_before"] = before["report_xml"]
    # The digest of the file the loop starts from, which is the converted
    # model where the input was converted and the recoded copy where a
    # component was recoded.
    out["model_in_digest"] = _digest(_loop_model)
    out["model_as_supplied_digest"] = _digest(model)
    try:
        e_before = _entry(before["report_xml"])
    except (ChainRefused, ET.ParseError) as exc:
        # A report that cannot be read leaves the run unjudged, and
        # the transfer still happened. The result is returned rather
        # than an exception raised, so the fetch count reaches the
        # caller.
        return _with_status({
            **out,
            "verdict": NOT_JUDGED,
            "why": (f"the archive's report on the INPUT could not be "
                    f"read, so there is no baseline and nothing was "
                    f"judged. The transfer did happen: "
                    f"{out['fetches_performed']} of "
                    f"{MAX_ARCHIVE_FETCHES} permitted fetch(es). "
                    f"{type(exc).__name__}: {exc}"),
            "steps": out["steps"] + ["fetch_before: report unreadable"]})

    # ------------------------------- 3. the local loop, to saturation
    if True:
        from .orchestrate import driver as _drv, policy as _pol

        # The package's own policy, through the chooser that declares
        # its end, so a run that reaches the end of the policy stops on
        # `routes_exhausted` and records why the policy proposed nothing.
        _choose = _pol.chooser()

        # The observation is passed to the loop. Without it an
        # internal map recomputation is refused where the observation
        # is ambiguous, and the loop stops at `maps_stale` holding a
        # changed model it cannot judge.
        #
        # A model to compare with whose R-free cannot be measured does not
        # stop the loop: every cycle's comparison with it is NOT COMPARED,
        # and the loop's `r_free_not_measured` says why.
        try:
            loop = _drv.run(_loop_model, _choose, str(od / "improve"),
                            reflections=structure_factors,
                            maps=maps or None,
                            report=before["report_xml"],
                            observation=observation,
                            max_cycles=max_cycles,
                            libin=libin or None,
                            structural_ions=structural_ions or None,
                            refinement_script=refinement_script or None,
                            compare_to=_loop_compare_to,
                            ligand_identity=_named or None,
                            r_free_max_rise=r_free_max_rise,
                            free_set=free_set)
        except _drv.DriverError as _dexc:
            # The loop refused before its first cycle (a PDB-format model
            # the converter could not read, an output directory holding
            # an input), or stopped without writing its summary. Either is
            # the round's result and is returned as its record, with the
            # transfer count, rather than raised: before the first cycle
            # nothing was edited, and after one whether the run completed
            # is unknown.
            _started = (od / "improve" / "decision_log.jsonl").is_file()
            return _with_status({
                **out,
                "verdict": NOT_JUDGED,
                "local_loop": {"ran": _started,
                               "why_not": f"{type(_dexc).__name__}: {_dexc}"},
                "why": (f"the local loop "
                        + ("stopped without a summary, so whether it "
                           "completed is unknown" if _started else
                           "could not be performed, so nothing was edited "
                           "and nothing was judged")
                        + f": {_dexc}"),
                "steps": out["steps"] + [
                    ("local_loop: " + ("stopped without a summary: "
                                       if _started else "not performed: ")
                     + str(_dexc))[:300]]})
        # The driver reports the promoted model as `model_out`. Where
        # it is absent the file the loop was given stands in, which is
        # the converted or recoded model where there is one, and the
        # digest comparison below then declines to request a second
        # report for a file the archive has already judged.
        _out_model = loop.get("model_out") or _loop_model
        out["local_loop"] = {
            # The fields the status is read from, selected once for both
            # routes, `operations_failed` among them.
            **loop_fields(loop),
            "final_model": _out_model,
            # The log and the run it belongs to. The operations a run
            # applied decide which endpoints are still held out, and
            # `_applied_operations` reads them from this log. Without
            # these two fields the applied set is unstated and the
            # endpoints are narrowed.
            "run_id": loop.get("run_id"),
            "decision_log": loop.get("decision_log"),
            # The readable log and the questions the run leaves for the
            # depositor, each a choice with its rendered text, so a
            # caller reading this record meets them without opening the
            # log. None where the loop's summary carries no list.
            "readable_log": loop.get("readable_log"),
            "questions_for_the_depositor": loop.get(
                "questions_for_the_depositor"),
            # The R-free owed and not measured, with the reason and any
            # component REFMAC names as having no restraint dictionary.
            # None where the loop's summary carries no list.
            "r_free_not_measured": loop.get("r_free_not_measured"),
            "compared_with": loop.get("compared_with"),
            "judged_by": (
                "MolProbity and a recalculated R-free. A cycle is kept "
                "only where no criterion THE OPERATION DOES NOT "
                "OPTIMISE got worse, so a refinement cycle is not "
                "graded on the R-free it minimises, which is the "
                "driver's own rule and is narrower than saying nothing "
                "optimises the judge. NOT the archive either: the "
                "archive is read only at the two ends"),
        }
        out["steps"].append(
            f"local_loop: {loop.get('stop_reason')} after "
            f"{loop.get('cycles_run', 0)} cycle(s), "
            f"{loop.get('cycles_accepted', 0)} accepted"
            + (f", {len(loop.get('operations_failed') or [])} raised"
               if loop.get("operations_failed") else ""))
        # The same list at the top of the record, where a caller reading
        # the verdict reads it.
        out["questions_for_the_depositor"] = \
            out["local_loop"]["questions_for_the_depositor"]

    final_model = (out.get("local_loop", {}).get("final_model")
                   or _loop_model)
    changed = bool(out.get("local_loop", {}).get("model_changed"))
    out["final_model"] = final_model

    # ----------------------------------------------- 4. the archive, after
    if not changed:
        # The reason nothing changed decides the outcome. A failed
        # operation, proposals nothing judged, a caller-imposed stop
        # and an abstention on evidence are different outcomes, and
        # `STOP_MEANS` maps each so that a failure is not counted as a
        # completed no-change run.
        _stop = (out.get("local_loop", {}) or {}).get("stop_reason")
        _ran = (out.get("local_loop", {}) or {}).get("ran", False)
        out["verdict"] = (STOP_MEANS.get(_stop, EXECUTION_FAILED)
                          if _ran else STOPPED)
        _WHY = {
            UNCHANGED: _unchanged_why(out.get("local_loop") or {}),
            EXECUTION_FAILED: ("the loop did not complete, so nothing is "
                               "established about this model. This is "
                               "NOT a no-change run and must not be "
                               "counted as one."),
            UNJUDGED: ("the loop proposed changes and nothing judged "
                       "them, so no cycle could be kept or rolled back "
                       "and nothing is established about the result."),
            STOPPED: ("the loop was stopped before reaching a stop "
                      "condition of its own, so what it would have done "
                      "is unknown."),
        }
        out["why"] = _WHY.get(out["verdict"], _WHY[EXECUTION_FAILED]) + (
            f" Stop reason: {_stop!r}." if _stop else
            " The loop did not run.")
        out["archive_before_only"] = {
            k: e_before.get(k) for k in ARCHIVE_METRICS if k in e_before}
        out["steps"].append(
            f"fetch_after: not needed, {out['verdict']}")
        return _with_status(out)

    # The promoted model is bound by digest. Where the loop reports a
    # change and the bytes are the input's, the field resolved to the
    # wrong file, and a verdict computed from it would describe a model
    # that was not edited. No second report is requested in that case.
    if not pathlib.Path(final_model).is_file():
        out["verdict"] = NOT_JUDGED
        out["why"] = (
            f"the loop reported a changed model at {final_model} and no "
            f"such file exists, so nothing can be judged")
        out["steps"].append("fetch_after: no promoted model on disk")
        return _with_status(out)
    out["model_out_digest"] = _digest(final_model)
    if out["model_out_digest"] == out.get("model_in_digest"):
        out["verdict"] = NOT_JUDGED
        out["why"] = (
            f"the loop reported a changed model but the promoted file "
            f"is byte-identical to the input "
            f"({out['model_out_digest'][:16]}), so the chain would have "
            f"asked the archive to judge the model it already judged. "
            f"No second report was requested.")
        out["steps"].append("fetch_after: refused, promoted model is "
                            "the input")
        # Returned through `_with_status`, so the result carries the
        # exit status and the four separate fields.
        return _with_status(out)

    # Which map describes the promoted coordinates is resolved under
    # the declared policy and recorded, with both paths, as
    # `maps_sent`. Under the default a map computed from the input
    # conformation is not paired with coordinates it does not
    # describe.
    _maps = _second_request_maps(maps, maps_policy,
                                 out.get("local_loop", {}), final_model)
    # What the requests carried: the model and the structure factors,
    # no map. The maps the local decisions used are `maps_local`.
    out["maps_sent"] = {"first_request": None, "second_request": None,
                        "carried_a_map": False,
                        "why": "the validation service is given the "
                               "model and the structure factors only; "
                               "the maps used locally are maps_local"}
    out["maps_local"] = {
        "policy": _maps["policy"],
        "first_request": _maps["before"],
        "second_request": _maps["path"],
        "same_map_to_both": bool(_maps["path"])
                            and _maps["path"] == _maps["before"],
        "recomputed_from_the_promoted_model": _maps["recomputed"],
        "why": _maps["why"],
        "what_this_does_not_establish": (
            "which fields the validation service derives from a "
            "supplied map rather than from the observations. This "
            "records which map describes the coordinates of each "
            "request; no request carries it."),
    }
    # Neither request carries a map, because the service is given the
    # model and the structure factors only. Sending a map and using
    # one are separate questions: a map that cannot be bound to the
    # promoted coordinates does not stop the second request, which is
    # the independent judgement of a change that was made and
    # accepted.
    #
    # The policy is still resolved and recorded above, because which
    # map describes the promoted coordinates is provenance and bears
    # on every local decision.
    if _maps["refuse"]:
        out["maps_local"]["second_request_refused_but_not_blocking"] = {
            "why": _maps["why"],
            "what_this_changes": (
                "nothing about the request, which carries no map. The "
                "note is kept because a map that does not describe the "
                "promoted coordinates is a fact about this run, and "
                "any LOCAL decision resting on one would be unsound"),
        }
        out["steps"].append(
            "maps: no map belongs to the promoted coordinates, which "
            "does not affect a request that carries none")

    if not consent:
        # No transfer was permitted, so none is made. This is reached only
        # on a run given its baseline report as a file; the change was
        # judged by the local instruments alone.
        out["verdict"] = NOT_JUDGED
        out["why"] = (
            f"the model changed and no second report was requested, "
            f"because this run was given its baseline as a file and was "
            f"not permitted to transfer anything. The change was judged "
            f"locally only. The model is at {final_model}.")
        out["steps"].append(
            "fetch_after: NOT PERFORMED, no transfer was permitted")
        return _with_status(out)
    try:
        after = fetch_report.fetch(
            final_model, str(od / "report_after"),
            # No map, as for the baseline request above. The reflections
            # are the converted copy the first request carried, since the
            # service takes mmCIF only.
            structure_factors=_send_sf, maps=None,
            timeout=timeout,
            **{fetch_report.CONSENT_ARG: True})
    except fetch_report.FetchError as exc:
        out["verdict"] = NOT_JUDGED
        out["why"] = (
            f"the model CHANGED and the archive's verdict on the output "
            f"could not be obtained, so the change was never judged by "
            f"anything outside this package. The model is at "
            f"{final_model} and must not be deposited on this run's "
            f"evidence: {exc}")
        out["steps"].append("fetch_after: COULD NOT RUN")
        return _with_status(out)
    out["fetches_performed"] += 1
    out["report_after"] = after["report_xml"]
    # The file the request sent is compared with the promoted model.
    _sent = after.get("sent", {}).get("model")
    if _sent and _digest(_sent) != out["model_out_digest"]:
        out["verdict"] = NOT_JUDGED
        out["why"] = (
            f"the second report was requested for {_sent}, whose bytes "
            f"do not match the promoted model, so its verdict is about "
            f"a different file")
        out["steps"].append("fetch_after: digest mismatch at the request")
        return _with_status(out)
    out["steps"].append("fetch_after: ok")
    try:
        e_after = _entry(after["report_xml"])
    except (ChainRefused, ET.ParseError) as exc:
        # Two transfers happened and the result was not judged. The
        # result is returned rather than an exception raised, so
        # `fetches_performed` reaches the caller.
        return _with_status({
            **out,
            "verdict": NOT_JUDGED,
            "why": (f"the model CHANGED, the archive's report on the "
                    f"output was obtained and could not be read, so the "
                    f"change was never judged by anything outside this "
                    f"package. {out['fetches_performed']} of "
                    f"{MAX_ARCHIVE_FETCHES} permitted fetch(es) were "
                    f"performed. The model is at {final_model} and must "
                    f"not be deposited on this run's evidence. "
                    f"{type(exc).__name__}: {exc}"),
            "steps": out["steps"] + ["compare: report unreadable"]})

    # --------------------------------------------------- 5. the verdict
    # What the loop applied decides which endpoints are still held
    # out. R-work is the quantity a reciprocal-space refinement
    # minimises, so `DCC_R` is not treated as independent of a loop
    # that refined.
    _applied = _applied_operations(out.get("local_loop", {}))
    out["local_loop"]["applied_operations"] = _applied
    cmp_ = compare_archive(e_before, e_after,
                           applied_operations=_applied["ids"],
                           baseline=(out.get("baseline") or {}).get(
                               "bound_to_input"))
    out["archive"] = cmp_
    # Issue by issue against the input's report: which flags the second
    # report no longer raises, which it still raises and which are new.
    try:
        from .diagnose import report_issues as _ri
        out["issues"] = _ri.compare(out["report_before"], out["report_after"])
        _t = out["issues"].get("totals") or {}
        out["steps"].append(
            f"issues: {out['issues']['round']}, cleared "
            f"{_t.get('cleared')}, remaining {_t.get('remaining')}, new "
            f"{_t.get('new')}")
    except Exception as exc:                                  # noqa: BLE001
        out["issues"] = {"round": "NOT COMPARED",
                         "why": (f"the comparison could not run: "
                                 f"{type(exc).__name__}: {exc}")}
        out["steps"].append("issues: NOT COMPARED")
    out["verdict"] = cmp_["verdict"]
    out["why"] = cmp_["why"]
    out["what_this_does_not_establish"] = (
        "that the deposition will be accepted, and that a metric which "
        "improved improved for the reason an operation intended. The "
        "archive's metrics moved; attributing each movement to a "
        "specific operation needs the decision log, which names what "
        "each cycle touched. A flag that fell may also have been an "
        "accurate description of weak data, in which case lowering it "
        "is not a gain: the triage outcome for each flag says which.")
    assert out["fetches_performed"] <= MAX_ARCHIVE_FETCHES, (
        "the chain exceeded its own fetch bound, which would mean the "
        "archive was being consulted as a selector")
    return _with_status(out)
