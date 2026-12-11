# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""Human-readable output.

A finding a depositor cannot act on is noise, so every line carries what is
wrong, the evidence for it, and what to do. Severity ordering puts the things
that block a deposition first.
"""
from __future__ import annotations
import json

BAR = "=" * 78
SEV_ORDER = ["BLOCKER", "REQUIRED", "UPSTREAM", "WARNING", "UNCHECKED",
             "INFO"]
SEV_HEAD = {
    "BLOCKER":  "BLOCKERS - OneDep will reject these, or the science is wrong",
    "REQUIRED": "REQUIRED - mandatory annotations that are missing",
    "WARNING":  "WARNINGS - likely problems, or inconsistencies worth explaining",
    "UPSTREAM": "UPSTREAM - about the MODEL or the DATA, not the file. No "
                "edit to the file addresses these; the remedy, if there is "
                "one, is upstream of deposition",
    "UNCHECKED": "NOT CHECKED - these did not run, and their silence is not a pass",
    "INFO":     "CHECKED - no action needed",
}


#: Every readiness state and its rendering, in one place. The rule returns
#: a key of this mapping and the text renderer reads its value, and
#: `verdict` raises on a state the mapping does not carry, so a state with
#: no rendering is caught where it is added and not at report time.
#:
#: The set is an object so that a control can read it. Enumerating the
#: states by searching the source for an assignment would miss one produced
#: by a conditional expression.
#:
#: INCOMPLETE renders with a suffix when there are also warnings, which
#: `text` appends: the state is one state and its rendering depends on the
#: counts, so the suffix belongs with the renderer and not here.
STATES = {
    "INTEGRITY_FAILED": "WITHHELD, an input changed during this run",
    "ALREADY_DEPOSITED": ("ALREADY DEPOSITED, carrying findings this "
                          "package rates BLOCKER or REQUIRED; these are "
                          "this package's checks, not a rule the archive "
                          "applied to this entry"),
    "NOT_READY": "NOT READY",
    "INCOMPLETE": "INCOMPLETE",
    "READY_WITH_POINTS": "READY, with points to review",
    "READY": "READY",
}


#: The words a reader sees for each model state. Separate from STATES
#: because they answer a different question: a model state is never printed
#: as a readiness verdict.
MODEL_STATES = {
    "POINTS_UPSTREAM": ("the MODEL has points to review that editing the "
                        "file will not address; the file is a separate "
                        "question above"),
    "NO_OBJECTION": ("no objection from the model checks that ran, which is "
                     "not a statement about anything they do not examine"),
    "UNASSESSED": ("the MODEL was NOT assessed: no check that examines it "
                   "ran, and that is not a clean bill"),
}


#: The exit status for each state, so that the status a caller chains an
#: action to is the same decision the report prints. The CLI reads this
#: mapping and does not recompute the status from the counts, so a state
#: added to the rule changes the printed verdict and the status together.
#:
#:   0  READY or READY_WITH_POINTS: nothing that has to be fixed, and
#:      coverage was complete
#:   1  a BLOCKER or a REQUIRED
#:   2  the program could not grade the run, an input having changed under it
#:   3  INCOMPLETE: what ran found nothing and some checks could not run
#:
#: `--strict` is applied by the caller on top of this: it asks for a point to
#: review to be a refusal, which is policy and not a property of the model.
EXIT_FOR_STATE = {
    "INTEGRITY_FAILED": 2,
    "ALREADY_DEPOSITED": 1,
    "NOT_READY": 1,
    "INCOMPLETE": 3,
    "READY_WITH_POINTS": 0,
    "READY": 0,
}


#: Checks that examine the model rather than the file, so that an absence
#: of UPSTREAM findings can be distinguished from an absence of looking.
#: Every check listed here has to be able to emit UPSTREAM. Otherwise a
#: structure could read NO_OBJECTION on the strength of a check that cannot
#: object, so the control asserts both directions.
MODEL_AWARE_CHECKS = frozenset({
    "data.resolution_supported",
})


def verdict(result: dict) -> dict:
    """The readiness verdict and the coverage behind it, as data.

    The verdict lives here and not inside the text renderer, so a caller
    reading JSON gets the same statement a reader of the report gets. A
    structured consumer that had to parse a sentence, or infer readiness
    from the counts, would be reimplementing this and could reach a
    different answer.
    """
    c = result.get("counts", {}) or {}
    findings = result.get("findings", []) or []
    # The positive finding, not any finding under that name. The check
    # emits exactly one finding when the entry is archived, at INFO, so a
    # raised exception recorded under the same name does not mark a new
    # deposition as already archived.
    archived = any(f.get("check") == "format.archival_entry"
                   and f.get("severity") == "INFO"
                   and "already in the PDB archive" in f.get("summary", "")
                   for f in findings)
    unchecked = sorted({f["check"] for f in findings
                        if f.get("severity") == "UNCHECKED"})
    try:
        from .checks.registry import _REGISTRY
        n_registered = len(_REGISTRY)
    except Exception:                                   # noqa: BLE001
        n_registered = 0
    # An integrity failure is not a finding, and it outranks the findings.
    # When an input changed during the run, the findings describe a file
    # that no longer exists in the form they describe, so no readiness
    # state is derived from the counts. This package's claim about its
    # inputs is that it does not change them and verifies that afterwards.
    intact = result.get("inputs_intact")
    if intact is False:
        state = "INTEGRITY_FAILED"
    elif c.get("BLOCKER") or c.get("REQUIRED"):
        state = "ALREADY_DEPOSITED" if archived else "NOT_READY"
    elif unchecked:
        state = "INCOMPLETE"
    elif c.get("WARNING"):
        state = "READY_WITH_POINTS"
    else:
        state = "READY"
    if state not in STATES:
        # A state with no rendering is reported here and not as a KeyError
        # in the renderer. The message names the state and the mapping it
        # is missing from.
        raise KeyError(
            f"the readiness state {state!r} is not in report.STATES, so it "
            f"has no rendering and the text report would raise on it. Add "
            f"it to STATES with the words a reader should see.")
    # The model verdict. The default is UNASSESSED: most checks say nothing
    # about the model, so an absence of UPSTREAM findings is not a clean
    # bill. A better state is given only when a model-aware check ran and
    # measured, which is what `model_checks_that_ran` lists.
    upstream = [f for f in findings if f.get("severity") == "UPSTREAM"]
    looked = sorted({f["check"] for f in findings
                     if f.get("check") in MODEL_AWARE_CHECKS
                     and f.get("measured") is not False})
    if upstream:
        model_state = "POINTS_UPSTREAM"
    elif looked:
        model_state = "NO_OBJECTION"
    else:
        model_state = "UNASSESSED"
    if model_state not in MODEL_STATES:
        raise KeyError(
            f"the model state {model_state!r} is not in "
            f"report.MODEL_STATES, so it has no words a reader would see. "
            f"Add it with the sentence it should print.")
    return {
        "state": state,
        "ready": state == "READY",
        "model_state": model_state,
        "model_state_says": MODEL_STATES[model_state],
        "model_findings": len(upstream),
        "model_checks_that_ran": looked,
        "what_the_model_state_means": (
            "A SECOND QUESTION, and not the one `state` answers. `state` is "
            "about the FILE: whether it can be deposited and whether its "
            "annotations are complete. `model_state` is about the MODEL "
            "and the DATA. POINTS_UPSTREAM means at least one check found "
            "something whose remedy, if there is one, lies upstream of "
            "deposition, so editing the file will not address it. It does "
            "NOT mean the model is unfinished: what each finding "
            "establishes is stated in the finding. NO_OBJECTION means the "
            "checks named in `model_checks_that_ran` looked and found "
            "nothing, which is not a statement about anything they do not "
            "examine. UNASSESSED means NO check looked, and it is the "
            "default: an absence of findings from checks that never ran is "
            "not a clean bill."),
        "inputs_intact": intact,
        "what_integrity_failed_means": (
            "An input changed while this run was reading it, so the findings "
            "describe a file that is no longer the file on disk. No verdict "
            "is offered. Re-run on a settled copy."
            if intact is False else None),
        "points_to_review": bool(c.get("WARNING")),
        "checks_registered": n_registered,
        "checks_that_could_not_run": len(unchecked),
        "checks_that_could_not_run_named": unchecked,
        "coverage_complete": not unchecked,
        # Which findings rest on a statistical comparison, separated from
        # the deterministic majority. A deterministic finding is read from
        # the file, while a comparison against a map's empty space can be
        # wrong at a rate, so a caller deciding what to act on first can
        # see which kind each finding is.
        "findings_from_a_statistical_comparison": sorted(
            {f.get("check", "") for f in findings if f.get("basis")}),
        "blockers_from_a_statistical_comparison": sorted(
            {f.get("check", "") for f in findings
             if f.get("basis") and f.get("severity") == "BLOCKER"}),
        "what_ready_does_not_mean": (
            "READY means every check that could run found nothing above "
            "INFO. It is not a statement about the checks that did not "
            "run, and it is not a prediction of the archive's decision."),
        "what_a_statistical_finding_is": (
            "A finding carrying a `basis` was decided by a comparison with "
            "a measured distribution rather than by reading the file. It "
            "can be wrong at a rate, and the rate is a property of the "
            "data it was measured on. Treat it as a review finding whose "
            "evidence is in the message, not as a fact about the file."),
    }


def text(result: dict, verbose: bool = False) -> str:
    L = [BAR, "DEPOSITION READINESS REPORT", BAR, ""]
    L.append(f"model              {result['model']}")
    if result.get("structure_factors"):
        fmt = result.get("structure_factors_format") or ""
        L.append(f"structure factors  {result['structure_factors']}"
                 + (f"  (read as {fmt})" if fmt else ""))
    # A reflection file that was supplied and could not be read is stated
    # here, beside the inputs, and not left to be inferred from a family of
    # UNCHECKED lines further down.
    for u in result.get("structure_factors_unreadable", []):
        L.append(f"reflections NOT READ  {u['path']}")
        for e in u.get("errors", []):
            L.append(f"                   {e}")
        L.append("                   the data checks did NOT see this file")
    for n in result.get("notes", []):
        L.append(f"notes              {n}")
    for u in result.get("notes_unreadable", []):
        L.append(f"notes NOT READ     {u['path']}  ({u['error']})")
        L.append("                   the cross-file checks did NOT see this "
                 "file")
    # A model that had to be normalised before it could be parsed is not
    # the model on disk. That is stated here, beside the inputs, so that a
    # clean report is not read as a statement about the depositor's file
    # as it stands.
    for n in result.get("input_notes", []):
        L.append("MODEL NORMALISED TO READ")
        for line in _wrap(n, 72):
            L.append(f"                   {line}")
    for n in result.get("reference_notes", []):
        L.append("REFERENCE DATA     WARNING")
        for line in _wrap(n, 72):
            L.append(f"                   {line}")
    L.append("")

    c = result.get("counts", {})
    # One implementation of the rule. The state comes from `verdict()`,
    # which also serves the JSON transport, and this function renders it.
    v = globals()["verdict"](result)
    unchecked = v["checks_that_could_not_run_named"]
    # One mapping, read here and not retyped, so a state added to the rule
    # has its rendering in the same place.
    verdict = STATES[v["state"]]
    if v["state"] == "INCOMPLETE" and c.get("WARNING"):
        verdict = "INCOMPLETE, and points to review"
    # The denominator is the number of checks that exist, read from the
    # registry. Counting only the checks that emitted a finding would
    # understate it, because a check that ran and found nothing emits
    # nothing.
    try:
        from .checks.registry import _REGISTRY
        n_registered = len(_REGISTRY)
    except Exception:
        n_registered = 0
    if unchecked:
        total = n_registered or (len(unchecked) + len(
            {f["check"] for f in result["findings"]
             if f["severity"] != "UNCHECKED"}))
        verdict += (f"  ({len(unchecked)} of {total} checks COULD NOT RUN)")
    L += [f"VERDICT: {verdict}",
          f"  MODEL:   {MODEL_STATES[v['model_state']]}",
          "  " + "  ".join(f"{s}: {c.get(s, 0)}" for s in SEV_ORDER), ""]
    if unchecked:
        # One reason per check. Each check that could not run is listed
        # with its own reason, because two checks can be missing for
        # different causes: map coefficients for one, a reference sequence
        # for another.
        reasons = {}
        for f in result["findings"]:
            if f["severity"] != "UNCHECKED":
                continue
            name = f.get("check") or f.get("id") or ""
            reasons.setdefault(name, f["summary"].split(": ", 1)[-1])
        L += ["  THESE CHECKS DID NOT RUN, so this report says nothing "
              "about what they cover:"]
        for name in unchecked:
            why = reasons.get(name)
            if why:
                L += [f"    {name}", f"        {why}"]
            else:
                # Named without a reason, and not grouped under another
                # check's reason. A check listed here whose own finding
                # carried no summary is a gap in the report, and the line
                # says so.
                L += [f"    {name}",
                      "        no reason was recorded for this one"]
        L += [""]

    by_sev: dict[str, list] = {}
    for f in result["findings"]:
        by_sev.setdefault(f["severity"], []).append(f)

    for sev in SEV_ORDER:
        rows = by_sev.get(sev, [])
        if not rows or (sev == "INFO" and not verbose):
            continue
        # The summary block above already names every check that did not run
        # and says why. Repeating one identical row per check adds nothing.
        if sev == "UNCHECKED" and not verbose:
            continue
        L += ["", BAR, SEV_HEAD[sev], BAR]
        for f in rows:
            L.append(f"\n  [{f['check']}]")
            L.append(f"  {f['summary']}")
            if f.get("evidence"):
                for line in _wrap(f["evidence"], 72):
                    L.append(f"      {line}")
            if f.get("fix"):
                L.append("  -> " + "\n     ".join(_wrap(f["fix"], 70)))

    if not verbose and by_sev.get("INFO"):
        # Distinct checks, over the denominator the coverage line above
        # reads from the registry. A check may emit more than one INFO
        # finding, so findings are not counted. Checks that emitted nothing,
        # or only a non-INFO finding, are in the denominator and not in
        # this count.
        n_passed = len({f["check"] for f in by_sev["INFO"]})
        L += ["", f"({n_passed} of {n_registered} checks reported nothing to "
                  f"act on; use --verbose to list them)"]

    L += ["", BAR]
    L.append("inputs verified unmodified" if result.get("inputs_intact")
             else "WARNING: an input file changed during the run")
    L.append(BAR)
    return "\n".join(L)


def _wrap(s: str, width: int) -> list[str]:
    out, line = [], ""
    for w in s.split():
        if len(line) + len(w) + 1 > width:
            out.append(line)
            line = w
        else:
            line = f"{line} {w}".strip()
    if line:
        out.append(line)
    return out


def as_json(result: dict) -> str:
    """The result, with the same verdict the text report states.

    A structured consumer that had to parse the sentence, or infer
    readiness from the counts, would be reimplementing the rule and
    could reach a different answer from the one a reader sees.
    """
    out = dict(result)
    out["verdict"] = verdict(result)
    return json.dumps(out, indent=2)
