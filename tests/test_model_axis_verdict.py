# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""The file verdict and the model verdict are two answers to two questions.

A structure can be depositable and unfinished, which is why there is a
second axis. In one example a model has zero blockers while its reflection
file is cut where the outermost shell has a mean I/sigma below 1: its R-free
is above 0.3 and nearly a quarter of its residues read as real-space
outliers, because that statistic is normalised against entries at
the claimed resolution. Each of those is a property of the model and the
data, and none is a property of the file. OneDep would accept it.

`UPSTREAM` says the finding is about the model or the data rather than the
file, so the remedy, if there is one, lies upstream of deposition. The test
for the severity: would the depositor fix it by editing the file, or by
going back to the data? It does not assert that the model is unfinished, and
`test_no_rendering_claims_the_model_is_unfinished` holds the wording to that.

The default model state is UNASSESSED. With no UPSTREAM finding the state
reads UNASSESSED and never good, because most checks say nothing about the
model. A check that ran and could not measure has not assessed the model
either, and it is not counted among the checks that did.
"""
import pytest

from depverdict import report
from depverdict.checks.registry import (BLOCKER, REQUIRED, WARNING, UNCHECKED,
                                      INFO, UPSTREAM, FILE_SEVERITIES,
                                      MODEL_SEVERITIES, _ORDER)


def _result(findings, counts=None, intact=True):
    c = {}
    for f in findings:
        c[f["severity"]] = c.get(f["severity"], 0) + 1
    return {"findings": findings, "counts": counts if counts is not None
            else c, "inputs_intact": intact}


def _f(check, severity, summary="s", **kw):
    return {"check": check, "severity": severity, "summary": summary, **kw}


MODEL_CHECK = sorted(report.MODEL_AWARE_CHECKS)[0]


# ------------------------------------------------- the two axes are two

def test_an_upstream_finding_does_not_change_the_file_verdict():
    """The file is depositable whatever the model needs: the file verdict
    does not depend on UPSTREAM findings."""
    clean = _result([_f("format.parses", INFO)])
    withup = _result([_f("format.parses", INFO),
                      _f(MODEL_CHECK, UPSTREAM)])
    assert report.verdict(clean)["state"] == "READY"
    assert report.verdict(withup)["state"] == "READY", (
        "an UPSTREAM finding moved the FILE verdict")


def test_an_upstream_finding_does_change_the_model_verdict():
    """The other direction. A severity that changed nothing would pass the
    test above."""
    v = report.verdict(_result([_f("format.parses", INFO),
                                _f(MODEL_CHECK, UPSTREAM)]))
    assert v["model_state"] == "POINTS_UPSTREAM", v
    assert v["model_findings"] == 1


def test_a_file_blocker_does_not_change_the_model_verdict():
    v = report.verdict(_result([_f("format.duplicate_category", BLOCKER)]))
    assert v["state"] == "NOT_READY"
    assert v["model_state"] == "UNASSESSED", v


# -------------------------------------- the default, and what earns better

def test_with_no_model_check_the_model_state_is_unassessed():
    """UNASSESSED is not a clean bill: most checks say nothing about the
    model."""
    v = report.verdict(_result([_f("format.parses", INFO),
                                _f("metadata.required_fields", WARNING)]))
    assert v["model_state"] == "UNASSESSED", v
    assert v["model_checks_that_ran"] == []
    assert "not a clean bill" in v["what_the_model_state_means"]


def test_a_model_check_that_measured_and_objected_to_nothing_is_no_objection():
    v = report.verdict(_result([_f(MODEL_CHECK, INFO, measured=True)]))
    assert v["model_state"] == "NO_OBJECTION", v
    assert v["model_checks_that_ran"] == [MODEL_CHECK]


def test_a_model_check_that_declined_has_NOT_looked():
    """A check that declined is not counted as having assessed the model.

    A check reporting `the trend was NOT measured` ran without measuring, so
    it is left out of `model_checks_that_ran` and the state stays
    UNASSESSED."""
    v = report.verdict(_result([
        _f(MODEL_CHECK, INFO, summary="the trend was NOT measured",
           measured=False)]))
    assert v["model_state"] == "UNASSESSED", v
    assert v["model_checks_that_ran"] == [], v["model_checks_that_ran"]


def test_a_declining_check_cannot_mask_an_objecting_one():
    v = report.verdict(_result([
        _f(MODEL_CHECK, INFO, measured=False),
        _f(MODEL_CHECK, UPSTREAM)]))
    assert v["model_state"] == "POINTS_UPSTREAM", v


# ------------------------------------------------- the schema itself

def test_upstream_is_not_a_file_severity():
    assert UPSTREAM in MODEL_SEVERITIES
    assert UPSTREAM not in FILE_SEVERITIES


def test_the_two_orderings_agree_on_the_severity_set():
    """One is the sort order and one is the print order. A severity in one
    and not the other is a finding that is sorted and never printed, or
    printed under no heading."""
    assert set(report.SEV_ORDER) == set(_ORDER), (
        set(report.SEV_ORDER) ^ set(_ORDER))
    for sev in report.SEV_ORDER:
        assert sev in report.SEV_HEAD, f"{sev} has no printed heading"


def test_every_model_aware_check_is_a_real_check():
    """A name in the set that no check emits would let the model verdict
    wait forever for a check that cannot report."""
    import depverdict.run                                     # noqa: F401
    from depverdict.checks.registry import _REGISTRY
    names = {c[0] for c in _REGISTRY}
    missing = sorted(report.MODEL_AWARE_CHECKS - names)
    assert not missing, f"not registered: {missing}"


# ------------------------------------- the model state reaches a reader

def _renderable(findings):
    """A result shaped for the text renderer.

    `_result` carries only what verdict() reads. The renderer also prints
    the inputs, so the keys it reads are supplied here rather than widened
    into `_result`, where every other control would then be asserting
    against a shape it does not use.
    """
    res = _result(findings)
    res["model"] = "model.cif"
    return res


def _rendered(findings):
    return report.text(_renderable(findings))


def test_every_model_state_is_printed_in_the_text_report():
    """A state that exists in the rule, has words in MODEL_STATES, and is
    never printed is invisible to everyone who does not read the JSON.

    The three states are driven here through the findings that produce
    them rather than by writing the state in, so a change to the rule
    moves this control with it.
    """
    cases = {
        "POINTS_UPSTREAM": [_f(MODEL_CHECK, UPSTREAM)],
        "NO_OBJECTION": [_f(MODEL_CHECK, INFO, summary="measured")],
        "UNASSESSED": [],
    }
    seen = {}
    for want, findings in cases.items():
        res = _renderable(findings)
        assert report.verdict(res)["model_state"] == want, want
        out = report.text(res)
        words = report.MODEL_STATES[want]
        assert words in out, (
            f"the {want} model state is never printed. Its words are "
            f"{words!r} and the report reads:\n{out[:600]}")
        line = next(ln for ln in out.splitlines() if words in ln)
        seen[want] = line
    # The three lines must differ. Three states rendering identically
    # would satisfy every assertion above and tell a reader nothing.
    assert len(set(seen.values())) == 3, seen


def test_the_model_line_is_not_the_file_verdict_line():
    """One line carrying both would make the file's readiness and the
    model's state indistinguishable to anything that parses the report,
    and `^VERDICT:` is parsed by a shell pipeline and by two gates."""
    out = _rendered([_f(MODEL_CHECK, UPSTREAM)])
    verdict_lines = [ln for ln in out.splitlines()
                     if ln.startswith("VERDICT:")]
    assert len(verdict_lines) == 1, verdict_lines
    assert report.MODEL_STATES["POINTS_UPSTREAM"] not in verdict_lines[0]


def test_the_model_line_is_absent_when_the_renderer_is_reverted():
    """Negative control for the rendering.

    The UNASSESSED wording appears only on the `MODEL:` line: with that
    line removed it is absent from the report. A renderer that stops
    printing the line therefore fails
    `test_every_model_state_is_printed_in_the_text_report`.
    """
    import re
    out = _rendered([])
    stripped = re.sub(r"^\s*MODEL:.*$", "", out, flags=re.M)
    assert report.MODEL_STATES["UNASSESSED"] not in stripped, (
        "the model state is printed somewhere other than the MODEL: line, "
        "so removing that line would not remove it and this control "
        "cannot fail")


def test_no_rendering_claims_the_model_is_unfinished():
    """The words a reader sees must not assert more than the findings do.

    The checks that raise UPSTREAM report on the data and on a reference:
    the signal-to-noise trend, the completeness, and conflicts with a
    reference sequence. None of them establishes that the model is not
    finished. A dataset cut where the signal-to-noise trend is well below
    the floor, for instance, is ordinary when the limit was decided on
    CC-half, which a merged reflection file does not carry. Every surface
    a depositor reads is held to that here: the severity heading, the
    model state's words, and the structured explanation.
    """
    surfaces = {
        "SEV_HEAD[UPSTREAM]": report.SEV_HEAD[UPSTREAM],
        "MODEL_STATES": " ".join(report.MODEL_STATES.values()),
        "what_the_model_state_means": report.verdict(
            _result([_f(MODEL_CHECK, UPSTREAM)]))[
                "what_the_model_state_means"],
        "text report": _rendered([_f(MODEL_CHECK, UPSTREAM)]),
    }
    banned = ("model is not finished", "MODEL is not finished",
              "not finished;", "NOT_FINISHED")
    for where, words in surfaces.items():
        for phrase in banned:
            assert phrase not in words, (
                f"{where} says {phrase!r}, which asserts more than the "
                f"findings that reach this state establish")
